"""Lower the graph of module definitions to a private graph for flat consumers."""
from __future__ import annotations

from copy import copy, deepcopy
from graphlib import TopologicalSorter

from spire.expr import Const, Signal
from spire.ir import SpireIR
from spire.visitor import expr_children


def instance_order(ir):
    """Order whole child calls. A module dependency cycle may be legal at signal level."""
    graph = TopologicalSorter()
    for inst in ir._instances:
        graph.add(inst)
        seen, stack = set(), list(inst.inputs)
        while stack:
            e = stack.pop()
            if id(e) in seen:
                continue
            seen.add(id(e))
            if isinstance(e, Signal) and e._source_instance is not None:
                graph.add(inst, e._source_instance)
            else:
                stack.extend(expr_children(e))
    return list(graph.static_order())


def localize_ports(ir: SpireIR) -> None:
    """Snapshot an inline graph before renaming its internal IO. Keep handles for simulation."""
    memo = {id(i.target): i.target for i in ir._instances}
    # A standalone view of an already wired component stops at its own inputs.
    for p in ir._ports_of("input"):
        memo[id(p)] = copy(p)
        memo[id(p)]._driver = None
    original = ir._signals
    ir._signals, ir._instances = deepcopy((original, ir._instances), memo)
    ir._ports = [memo[id(p)] for p in ir._ports]
    ir.clk, ir.rst = memo.get(id(ir.clk)), memo.get(id(ir.rst))
    ir._probes = [(None, s, memo[id(s)]) for s in original]
    for s in ir._internals_of(("input", "output")):
        if s._driver is None and s._source_instance is None:
            raise ValueError(f"Inline {s.kind} '{s.name}' has no driver in {ir.name}")
        s.kind = "wire"


def local_copy(ir: SpireIR) -> SpireIR:
    """Copy one body, keeping definition references intact and avoiding probe metadata."""
    if ir._custom_verilog is not None:
        return copy(ir)
    memo = {id(i.target): i.target for i in ir._instances}
    if ir._probes:
        memo[id(ir._probes)] = ()
    return deepcopy(ir, memo)


def expand(ir: SpireIR, *, blackboxes="reject", keep_custom=False, probes=False) -> SpireIR:
    """Bind each formal to a parent wire, using a new copy memo per instance path.

    Allocate the signals first so feedback, memory port records and symbolic references
    all resolve to the same objects as their ordinary expression uses. Capture
    source aliases only for simulation and explicit flattening.
    """
    if blackboxes not in ("reject", "zero", "unknown"):
        raise ValueError("blackboxes must be 'reject', 'zero' or 'unknown'")
    for definition in ir.definitions(rtl=keep_custom):
        definition.validate_drivers()
    flat = SpireIR(ir.name)
    flat.variant = getattr(ir, "variant", "impl")
    aliases = [] if probes else None
    active = set()

    def visit(body, path, pins):
        if body in active:
            raise ValueError(f"Recursive definition at {path}")
        active.add(body)
        if body.is_blackbox and blackboxes == "reject":
            raise NotImplementedError(f"{path or body.name} is a blackbox without an elaborate() model")
        memo = {id(formal): pin for formal, pin in pins}
        if path:
            if body.clk is not None:
                memo[id(body.clk)] = flat.clk
            if body.rst is not None:
                memo[id(body.rst)] = flat.rst
        local = []
        for s in body._signals:
            if id(s) not in memo:
                memo[id(s)] = copy(s)
                local.append(s)
            dest = memo[id(s)]
            if aliases is not None and dest is not None:
                aliases.append((path + s.name, s, dest))
        if not path:
            if aliases is not None:
                aliases.extend((name, ref, memo[id(s)]) for name, ref, s in ir._probes if id(s) in memo)
            flat._ports = [memo[id(s)] for s in ir._ports]
            flat.clk, flat.rst = memo.get(id(ir.clk)), memo.get(id(ir.rst))
        for s in local:
            dest = memo[id(s)]
            dest._source_instance = None
            for key, value in vars(s).items():
                if key != "_source_instance":
                    setattr(dest, key, deepcopy(value, memo))
        for p in body._ports_of("output"):
            dest = memo[id(p)]
            if body.is_blackbox:
                if blackboxes == "zero":
                    dest._driver = Const(0, p.typ)
                else:
                    dest._unknown_source = True
            else:
                dest._driver = deepcopy(p._driver, memo)
        for inst in body._instances:
            bound = [(formal, memo[id(pin)]) for formal, pin in inst.bindings()]
            for _, pin in bound:
                pin.kind = "wire"
            if keep_custom and inst.target._custom_verilog is not None:
                child = copy(inst)
                child.name = ""
                child.inputs = [memo[id(s)] for s in inst.inputs]
                child.outputs = [memo[id(s)] for s in inst.outputs]
                for pin in child.outputs:
                    pin._source_instance = child
            else:
                visit(inst.target, path + inst.name + ".", bound)
        active.remove(body)

    visit(ir, "", ())
    if aliases:
        flat._probes = aliases
    flat._collect_signals(probes=probes)
    return flat
