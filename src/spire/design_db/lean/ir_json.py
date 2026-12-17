"""Data boundary between an isolated Python build and the Lean gate.

The worker sends a graph, never Python objects, Verilog, Lean source or a verdict.
Only named constructors below can be rebuilt. For folds and slices the receiver
recomputes the hardware from the same structured operations the Lean emitter reads.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from spire.design_db.lean.bridge import _reject_custom_verilog
from spire.design_db.lean.structured.ir import Fold, IRComposite, Iter, NDSlice, Scan
from spire.design_db.lean.structured.symbolic import SymLeaf, Term
from spire.design_db.store import DesignDBError
from spire.expr import Concat, Const, Expr, HDLType, Op1, Op2, Resize, Signal, Slice, Ternary, flat_emit
from spire.ir import Netlist


def encode(net: Netlist, constants: dict) -> str:
    """Index shared nodes once. Reserve the index before following feedback edges."""
    net.collect_signals()
    _reject_custom_verilog(net)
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
            return ["ndslice", ref(e.base), [[s.start, s.stop] if isinstance(s, slice) else s for s in e.spec]]
        if isinstance(e, Concat):
            return ["array" if isinstance(e, IRComposite) else "concat", *map(ref, e.parts)]
        raise DesignDBError(f"unsupported Lean netlist node: {type(e).__name__}")

    return json.dumps(dict(name=net.name, clk=ref(net.clk), rst=ref(net.rst), ports=list(map(ref, net._ports)),
                           signals=list(map(ref, net._signals)), nodes=nodes, names=names, constants=constants), separators=(",", ":"))


def _nat(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a natural number")
    return x


def _type(t):
    w, signed, bit = t
    if type(signed) is not bool or type(bit) is not bool or (bit and w != 1):
        raise ValueError("invalid HDL type")
    return HDLType(_nat(w), signed, bit)


def _decode(data: dict) -> tuple[Netlist, dict]:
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
                    "add", "div", "mod", "cons", "take", "drop", "append"):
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

    net = Netlist(data["name"], False, False)
    # The graph already contains its shared wires. Only iteration unrolling needs fresh ones.
    with flat_emit():
        net._ports = list(map(get, data["ports"]))
        net._signals = list(map(get, data["signals"]))
        net.clk, net.rst = get(data["clk"]), get(data["rst"])
    for index, name in data.get("names", []):
        expr = built[_nat(index)]
        if not isinstance(expr, Expr) or not isinstance(name, str):
            raise ValueError("invalid expression name")
        expr._suggested_name = name
    net.with_clock, net.with_reset = net.clk is not None, net.rst is not None
    if any(not isinstance(s, Signal) for s in net._signals + net._ports):
        raise ValueError("invalid signal list")
    if len({p.name for p in net._ports}) != len(net._ports):
        raise ValueError("duplicate port")
    for p in net._ports:
        if p.kind not in ("input", "output") or (p.kind == "input" and p._driver is not None):
            raise ValueError("invalid port")
    for name, port in (("clk", net.clk), ("rst", net.rst)):
        if port is not None and not (net.is_global_io(port, "input") and port.name == name and port.typ.width == 1):
            raise ValueError("invalid framework port")
    constants = data["constants"]
    if any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", k) for k in constants):
        raise ValueError("invalid constant name")
    return net, {k: _nat(v) for k, v in constants.items()}


def decode(text: str) -> tuple[Netlist, dict]:
    """Accept only the expression vocabulary supported by the Lean bridge."""
    try:
        return _decode(json.loads(text))
    except (TypeError, ValueError, AttributeError, IndexError, KeyError, RecursionError) as exc:
        raise DesignDBError(f"invalid elaborated netlist: {exc}") from None


if __name__ == "__main__":
    # Run only in the isolated worker. Keep any diagnostics off the JSON stream.
    from contextlib import redirect_stdout
    from spire.design_db.insert import _build_python
    with redirect_stdout(sys.stderr):
        netlist, declared = _build_python(Path(sys.argv[1]))
        payload = encode(netlist, declared)
    print(payload)
