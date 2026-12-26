"""Data boundary between an isolated Python build and the Lean gate.

The worker sends a graph, never Python objects, Verilog, Lean source or a verdict.
Only named constructors below can be rebuilt. For folds and slices the receiver
recomputes the hardware from the same structured operations the Lean emitter reads.
"""
from __future__ import annotations

import json
from math import prod
import re
import sys
from pathlib import Path

from spire.backends.lean import validate_supported
from spire.backends.lean.structured import validate_slice
from spire.structured.generate import Family, complete_families
from spire.structured.ir import Fold, IRComposite, Iter, NDSlice, Scan
from spire.structured.symbolic import SymLeaf, Term
from spire.design_db.store import DesignDBError
from spire.expr import Concat, Const, Expr, HDLType, Op1, Op2, Resize, Signal, Slice, Ternary, flat_emit
from spire.ir import Instance, SpireIR
from spire.sharing import expression_scope


def encode(ir: SpireIR, constants: dict) -> str:
    """Index shared nodes once. Reserve the index before following feedback edges."""
    ir.collect_signals()
    validate_supported(ir)
    if not ir._instances:
        return json.dumps(_body(ir, constants, {}), separators=(",", ":"))
    ids = {body: ix for ix, body in enumerate(ir.definitions())}
    bodies = [_body(body, constants if body is ir else {}, ids) for body in ids]
    return json.dumps(dict(version=2, root=0, definitions=bodies), separators=(",", ":"))


def _body(ir, constants, ids):
    nodes, indices, names = [], {}, []

    def ref(e):
        if e is None:
            return None
        if id(e) not in indices:
            indices[id(e)] = len(nodes)
            nodes.append(None)
            # Emission names shared wires from these hints. They affect the synthesized AAG and design ID.
            if isinstance(e, Expr) and (name := getattr(e, "_suggested_name", None)):
                names.append((indices[id(e)], name))
            nodes[indices[id(e)]] = record(e)
        return indices[id(e)]

    def arg(x):
        if isinstance(x, (Expr, Term)):
            return {"ref": ref(x)}
        if isinstance(x, list):
            return [arg(i) for i in x]
        return x

    def record(e):
        if isinstance(e, Term):
            return ["term", e.op, *map(arg, e.args)]
        typ = [e.typ.width, e.typ.signed, e.typ.is_bool]
        if isinstance(e, Signal):
            return ["signal", typ, e.kind, e.name, e._no_reset, e._auto_generated,
                    getattr(e, "_anonymous_name", False), ref(e._driver), ref(e._init)]
        if isinstance(e, Const):
            return ["const", typ, e.value]
        if isinstance(e, Op1):
            return ["unary", typ, e.op, ref(e.a)]
        if isinstance(e, Op2):
            return ["binary", typ, e.op, ref(e.a), ref(e.b)]
        if isinstance(e, Ternary):
            return ["mux", ref(e.sel), ref(e.a), ref(e.b)]
        if isinstance(e, Resize):
            return ["resize", ref(e.a), e.to_width]
        if isinstance(e, Slice):
            return ["slice", ref(e.a), e.lsb, e.msb + 1]
        if isinstance(e, SymLeaf):
            return ["leaf", typ, ref(e.term)]
        if isinstance(e, Iter):
            return [e.kind, e.uid, ref(e.init), arg(e.over), ref(e.term)]
        if isinstance(e, NDSlice):
            validate_slice(e.spec)
            return ["ndslice", ref(e.base), [[s.start, s.stop] if isinstance(s, slice) else s for s in e.spec]]
        if isinstance(e, Concat):
            return ["array" if isinstance(e, IRComposite) else "concat", *map(ref, e.parts)]
        raise DesignDBError(f"unsupported Lean IR node: {type(e).__name__}")

    data = dict(name=ir.name, clk=ref(ir.clk), rst=ref(ir.rst), ports=list(map(ref, ir._ports)),
                signals=list(map(ref, ir._signals)), nodes=nodes, names=names, constants=constants)
    if ir._instances:
        data["instances"] = [[i.name, ids[i.target], list(map(ref, i.inputs)), list(map(ref, i.outputs))]
                             for i in ir._instances]
        if groups := complete_families(ir._instances):
            pos = {inst: k for k, inst in enumerate(ir._instances)}
            data["families"] = [[f.shape, [pos[i] for i in group]] for f, group in groups.items()]
            routes = [[k, port, list(map(ref, terms))] for k, family in enumerate(groups)
                      for port, terms in family.routes.items()]
            if routes:
                data["routes"] = routes
    return data


def _nat(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a natural number")
    return x


def _type(t):
    w, signed, bit = t
    if type(signed) is not bool or type(bit) is not bool or (bit and w != 1):
        raise ValueError("invalid HDL type")
    return HDLType(_nat(w), signed, bit)


def _decode(data: dict, resolve=None) -> tuple[SpireIR, dict]:
    nodes = data["nodes"]
    built = {}

    def get(i):
        if i is None:
            return None
        if _nat(i) not in built:
            # Register feedback can finish this expression while constructing its children.
            # Keep the first instance so both paths share the same node.
            built.setdefault(i, construct(i, nodes[i]))
        return built[i]

    def arg(x):
        if isinstance(x, dict):
            return get(x["ref"])
        if isinstance(x, list):
            return list(map(arg, x))
        if type(x) is bool or isinstance(x, str) and re.fullmatch(r"H|k|[rxy][0-9]+", x):
            return x
        return _nat(x)

    def index(x):
        if isinstance(x, list):
            a, b = x
            return slice(None if a is None else _nat(a), None if b is None else _nat(b))
        return _nat(x)

    def construct(i, record):
        match record:
            case ["signal", t, kind, name, no_reset, auto, anon, driver, init]:
                if kind not in ("input", "output", "reg", "wire") or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9$]*", name):
                    raise ValueError("invalid signal")
                if any(type(x) is not bool for x in (no_reset, auto, anon)) or no_reset and kind != "reg":
                    raise ValueError("invalid signal flags")
                s = built[i] = Signal(_type(t), kind, name)
                s._no_reset, s._auto_generated, s._anonymous_name = no_reset, auto, anon
                if init is not None:
                    s.set_init(get(init))
                s._driver = get(driver)
                if driver is not None and (not isinstance(s._driver, Expr) or s._driver.typ.width != s.typ.width):
                    raise ValueError("invalid signal driver")
                return s
            case ["const", t, int(value)] if type(value) is int:
                return Const(value, _type(t))
            case ["unary", t, "~", a]:
                return Op1(get(a), "~", _type(t))
            case ["binary", t, op, a, b] if op in (
                    "+", "-", "*", "&", "|", "^", "nand", "<<", ">>", "==", "!=", "<", "<=", ">", ">="):
                return Op2(get(a), get(b), op, _type(t))
            case ["mux", sel, a, b]:
                return Ternary(get(sel), get(a), get(b))
            case ["resize", a, width]:
                return Resize(get(a), _nat(width))
            case ["slice", a, lo, hi]:
                return Slice(get(a), _nat(lo), _nat(hi))
            case ["concat", *parts]:
                return Concat(list(map(get, parts)))
            case ["array", *parts]:
                return IRComposite(list(map(get, parts)))
            case ["ndslice", base, spec]:
                return NDSlice(get(base), list(map(index, spec)))
            case ["term", op, *args] if op in (
                    "var", "lit", "list", "expr", "headD", "tail", "applyAt", "zipWith",
                    "add", "mul", "div", "mod", "cons", "take", "drop", "append"):
                return Term(op, *map(arg, args))
            case ["leaf", t, term]:
                return SymLeaf(_type(t), get(term))
            case ["fold" | "scan" as kind, uid, init, over, term]:
                body, start, schedule = get(term), get(init), arg(over)
                # Rebuild unrolled hardware from the trace. Do not accept an independent list of parts.
                if not isinstance(body, Term) or not isinstance(schedule, (IRComposite, list)):
                    raise ValueError("invalid iteration")
                if isinstance(schedule, list):
                    schedule = list(map(_nat, schedule))
                with flat_emit(False):
                    it = (Fold if kind == "fold" else Scan)(lambda h, k: body, start, schedule)
                it.uid = _nat(uid)
                return it
        raise ValueError("unknown or malformed node")

    ir = SpireIR(data["name"])
    # The graph already contains its shared wires. Only iteration unrolling needs fresh ones.
    with expression_scope(module=True), flat_emit():
        ir._ports = list(map(get, data["ports"]))
        ir._signals = list(map(get, data["signals"]))
        ir.clk, ir.rst = get(data["clk"]), get(data["rst"])
    for index, name in data.get("names", []):
        expr = built[_nat(index)]
        if not isinstance(expr, Expr) or not isinstance(name, str):
            raise ValueError("invalid expression name")
        expr._suggested_name = name
    if any(not isinstance(s, Signal) for s in ir._signals + ir._ports):
        raise ValueError("invalid signal list")
    if len({p.name for p in ir._ports}) != len(ir._ports):
        raise ValueError("duplicate port")
    for p in ir._ports:
        if p.kind not in ("input", "output") or (p.kind == "input" and p._driver is not None):
            raise ValueError("invalid port")
    for name, port in (("clk", ir.clk), ("rst", ir.rst)):
        if port is not None and not (ir.is_global_io(port, "input") and port.name == name and port.typ.width == 1):
            raise ValueError("invalid framework port")
    local = {id(s) for s in ir._signals}
    if len(local) != len(ir._signals) or any(id(p) not in local for p in ir._ports):
        raise ValueError("invalid local signal list")
    pins = set()
    for name, target, inputs, outputs in data.get("instances", []):
        if resolve is None or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9$]*", name):
            raise ValueError("invalid instance")
        child = resolve(_nat(target))
        inst = Instance(name, child, list(map(get, inputs)), list(map(get, outputs)))
        for pin in inst.inputs + inst.outputs:
            if id(pin) not in local or id(pin) in pins or pin.kind != "wire":
                raise ValueError("invalid instance pin")
            pins.add(id(pin))
        for pin in inst.outputs:
            pin._source_instance = inst
        ir._instances.append(inst)
    groups = data.get("families", [])
    routes = [{} for _ in groups]
    for k, port, terms in data.get("routes", []):
        mapping = routes[_nat(k)]
        if _nat(port) in mapping:
            raise ValueError("duplicate family route")
        mapping[port] = tuple(map(get, terms))
    for (shape, members), mapping in zip(groups, routes):
        family = Family(tuple(shape), mapping)
        if len(members) != prod(family.shape):
            raise ValueError("invalid family size")
        for offset, k in enumerate(members):
            inst = ir._instances[_nat(k)]
            if inst.generated or inst.target is not ir._instances[members[0]].target:
                raise ValueError("invalid family member")
            inst.generated = family, offset
        if any(k >= len(inst.inputs) for k in mapping):
            raise ValueError("invalid family port")
    instances, clk, rst = ir._instances, ir.clk, ir.rst
    ir.collect_signals()
    if instances != ir._instances:
        raise ValueError("unreachable or unordered instance")
    if ir.clk is not clk or ir.rst is not rst:
        raise ValueError("inconsistent clock or reset port")
    constants = data["constants"]
    if any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", k) for k in constants):
        raise ValueError("invalid constant name")
    return ir, {k: _nat(v) for k, v in constants.items()}


def decode(text: str) -> tuple[SpireIR, dict]:
    """Accept only the expression vocabulary supported by the Lean backend."""
    try:
        data = json.loads(text)
        if "version" not in data:
            return _decode(data)
        if _nat(data["version"]) != 2:
            raise ValueError("unsupported IR version")
        bodies, active = {}, set()

        def resolve(index):
            if index in active:
                raise ValueError("recursive instance graph")
            if index not in bodies:
                active.add(index)
                ir, constants = _decode(data["definitions"][index], resolve)
                for s in ir._signals:
                    if s.kind == "input":
                        if not ir.is_global_io(s):
                            raise ValueError("nonlocal input")
                    elif s._driver is None and s._source_instance is None:
                        raise ValueError(f"undriven signal {s.name}")
                if not ir._instances:
                    ir.analyze()
                bodies[index] = (ir, constants)
                active.remove(index)
            return bodies[index][0]

        root = _nat(data["root"])
        resolve(root)
        if len(bodies) != len(data["definitions"]):
            raise ValueError("unreachable definition")
        return bodies[root]
    except (TypeError, ValueError, AttributeError, IndexError, KeyError, RuntimeError) as exc:
        raise DesignDBError(f"invalid elaborated IR: {exc}") from None


if __name__ == "__main__":
    # Run only in the isolated worker. Keep any diagnostics off the JSON stream.
    from contextlib import redirect_stdout
    from spire.design_db.insert import _build_python
    with redirect_stdout(sys.stderr):
        ir, declared = _build_python(Path(sys.argv[1]))
        payload = encode(ir, declared)
    print(payload)
