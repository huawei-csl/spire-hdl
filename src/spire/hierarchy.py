"""Lower the graph of module definitions to a private graph for flat consumers."""
from __future__ import annotations

from copy import copy, deepcopy
from graphlib import TopologicalSorter

from spire.expr import Const, Signal
from spire.ir import SpireIR
from spire.visitor import expr_children


def module_symbols(definitions):
    """Assign a unique module name to each definition, preserving the top's name."""
    symbols, used = {}, set()
    for body in definitions:
        symbol = body.name
        n = 0
        while symbol in used:
            n += 1
            symbol = f"{body.name}_{n}"
        symbols[body] = symbol
        used.add(symbol)
    return symbols


def instance_sources(inst, observed=()):
    """Child outputs needed in the current cycle, stopping at parent registers."""
    seen, stack = set(), list(inst.inputs)
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, Signal) and e._source_instance is not None:
            if e._source_instance.target not in observed:
                yield e._source_instance
        else:
            stack.extend(expr_children(e))


def instance_order(ir, observed=()):
    """Order whole child calls. A module dependency cycle may be legal at signal level."""
    graph = TopologicalSorter()
    for inst in ir._instances:
        graph.add(inst, *instance_sources(inst, observed))
    return list(graph.static_order())


def local_copy(ir: SpireIR, memo=None) -> SpireIR:
    """Copy one body, preserving references to child definitions and excluding probe handles."""
    if memo is None:
        memo = {}
    memo.update((id(i.target), i.target) for i in ir._instances)
    if ir._probes:
        memo[id(ir._probes)] = ()
    return deepcopy(ir, memo)


def localize_ports(ir: SpireIR) -> None:
    """Detach a wired component from its parent before giving inline IO local wire names."""
    memo = {}
    for p in ir._ports_of("input"):
        if p._driver is not None:
            memo[id(p)] = copy(p)
            memo[id(p)]._driver = None
    local = local_copy(ir, memo)
    ir._probes = [(None, s, memo[id(s)]) for s in ir._signals]
    ir._ports, ir._signals, ir._instances = local._ports, local._signals, local._instances
    ir.clk, ir.rst = local.clk, local.rst
    for s in ir._internals_of(("input", "output")):
        if s._driver is None and s._source_instance is None:
            raise ValueError(f"Inline {s.kind} '{s.name}' has no driver in {ir.name}")
        s.kind = "wire"


def expand(ir: SpireIR, *, blackboxes="reject", keep_custom=False, probes=False) -> SpireIR:
    """Copy each occurrence with its formal ports bound to the parent's local wires."""
    if blackboxes not in ("reject", "zero", "unknown"):
        raise ValueError("blackboxes must be 'reject', 'zero' or 'unknown'")
    for definition in ir.definitions(rtl=keep_custom):
        definition.validate_drivers()

    aliases = []

    def visit(body, path="", bindings=()):
        if body.is_blackbox and blackboxes == "reject":
            raise NotImplementedError(f"{path or body.name} is a blackbox without an elaborate() model")
        memo = {id(formal): pin for formal, pin in bindings}
        local = local_copy(body, memo)
        if probes:
            aliases.extend((path + s.name, s, memo[id(s)]) for s in body._signals)
            if not path:
                aliases.extend((name, ref, memo[id(s)]) for name, ref, s in body._probes if id(s) in memo)

        # Bound outputs already exist in the parent. Copy their drivers into
        # those wires using the same mapping as the rest of this occurrence.
        for p in body._ports_of("output"):
            dest = memo[id(p)]
            dest._source_instance = None
            if body.is_blackbox:
                if blackboxes == "zero":
                    dest._driver = Const(0, p.typ)
                else:
                    dest._unknown_source = True
            elif path:
                dest._driver = deepcopy(p._driver, memo)

        for inst in local._instances:
            if keep_custom and inst.target._custom_verilog is not None:
                inst.name = ""  # allocate a unique name in the flat namespace
                continue
            pins = list(inst.bindings())
            if inst.target.clk is not None:
                pins.append((inst.target.clk, local.clk))
            if inst.target.rst is not None:
                pins.append((inst.target.rst, local.rst))
            visit(inst.target, path + inst.name + ".", pins)
        return local

    flat = visit(ir)
    flat._custom_verilog = None
    flat._probes = aliases
    flat._collect_signals(probes=probes)
    return flat
