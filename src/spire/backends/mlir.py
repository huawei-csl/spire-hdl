"""SpireIR -> MLIR text in CIRCT's hw / comb / seq dialects.

Each definition becomes one ``hw.module`` for ``circt-opt`` and ``firtool``. Emission is plain text, so Spire needs
no MLIR or CIRCT installation. comb operands must already have the size of the result, which is Spire's own rule that
every node evaluates at its own width (docs/README_semantics.md §2): each operand is resized explicitly, and no width
isolation, CSE or other rewriting of the design is needed. See docs/README_mlir_export.md.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from spire.expr import Concat, Const, Expr, Op1, Op2, Resize, Signal, Slice, Ternary
from spire.hierarchy import module_symbols
from spire.memory import _ArrayIndex, _MemoryArray
from spire.signal_name_inference import is_legal_verilog_identifier
from spire.visitor import ExprVisitor

_ARITH = {"+": "add", "-": "sub", "*": "mul"}
_BITWISE = {"&": "and", "|": "or", "^": "xor", "nand": "and"}
_SHIFT = {"<<": "shl", ">>": "shru"}   # `>>` is logical for signed operands too (README_semantics.md §4)
_COMPARE = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}


def _literal(value: int, width: int) -> str:
    """The width-bit pattern of `value`; hex when wide, as Python limits the digits of a decimal conversion."""
    pattern = value & ((1 << width) - 1)
    return str(pattern) if width <= 64 else hex(pattern)


class _MlirEmitter(ExprVisitor[str]):
    """Emits one op per visited node and returns the SSA name of its value, `typ.width` bits wide."""

    def __init__(self, ir) -> None:
        super().__init__()
        self.ir = ir
        self.lines: List[str] = []
        self._next = 0
        self._constants: Dict[Tuple[int, int], str] = {}
        self._clock: Optional[str] = None
        self._firmem: Dict[int, str] = {}   # id(memory) -> type, for the memories emitted as seq.firmem

    # ------------------------------------------------------------- module

    def run(self, symbols) -> str:
        ir = self.ir
        if ir.is_blackbox:
            raise NotImplementedError(f"{ir.name} is a blackbox without an elaborate() model")
        for s in [*ir._ports, *ir._internals_of(("reg", "mem")), *(p for i in ir._instances for p in i.outputs)]:
            if not is_legal_verilog_identifier(s.name):
                raise ValueError(f"Signal name {s.name!r} ({s.kind}) is not a legal Verilog identifier — rename it")
        if ir._clocked_internals():
            self._clock = self._op(f"seq.to_clock %{ir.clk.name}")
        for m in ir._internals_of(("mem",)):
            self._declare_memory(m)
        for inst in ir._instances:
            self._instance(inst, symbols[inst.target])
        for r in ir._internals_of(("reg",)):
            self._register(r)
        for m in ir._internals_of(("mem",)):
            self._write_memory(m)
        outputs = ir._ports_of("output")
        values = ", ".join(self.visit(p) for p in outputs)
        types = ", ".join(f"i{p.typ.width}" for p in outputs)
        self.lines.append(f"hw.output {values} : {types}" if outputs else "hw.output")
        ports = ", ".join(f"in %{p.name}: i{p.typ.width}" if p.kind == "input" else f"out {p.name}: i{p.typ.width}"
                          for p in ir._ports)
        return "\n".join([f"hw.module @{symbols[ir]}({ports}) {{", *(f"  {line}" for line in self.lines), "}", ""])

    def _instance(self, inst, symbol):
        # hw.module is a graph region. Named results can be used before their
        # instance appears, including on feedback paths through child registers.
        target = inst.target
        inputs = [f"{p.name}: %{p.name}: i1" for p in (target.clk, target.rst) if p is not None]
        outputs = []
        for port, pin in inst.bindings():
            if port.kind == "input":
                inputs.append(f"{port.name}: {self.visit(pin)}: i{port.typ.width}")
            else:
                outputs.append(f"{port.name}: i{port.typ.width}")
        results = ", ".join(self.visit(pin) for pin in inst.outputs)
        self.lines.append(f'{results} = hw.instance "{inst.name}" @{symbol}({", ".join(inputs)}) '
                          f'-> ({", ".join(outputs)})')

    def visit(self, e: Expr) -> str:
        value = super().visit(e)
        if value is None:   # the visitor's in-progress marker: `e` depends on itself without a register in between
            raise RuntimeError(f"Combinational loop detected involving '{getattr(e, 'name', type(e).__name__)}'.")
        return value

    # ------------------------------------------------------------- op helpers

    def _op(self, text: str) -> str:
        name = f"%{self._next}"
        self._next += 1
        self.lines.append(f"{name} = {text}")
        return name

    def _constant(self, value: int, width: int) -> str:
        key = (value & ((1 << width) - 1), width)
        if key not in self._constants:
            self._constants[key] = self._op(f"hw.constant {_literal(value, width)} : i{width}")
        return self._constants[key]

    def _concat(self, parts: Sequence[Tuple[str, int]]) -> str:
        """Concatenate (value, width) pairs, most significant first."""
        if len(parts) == 1:
            return parts[0][0]
        return self._op(f"comb.concat {', '.join(v for v, _ in parts)} : {', '.join(f'i{w}' for _, w in parts)}")

    def _extract(self, value: str, width: int, lsb: int, to_width: int) -> str:
        return value if to_width == width else self._op(f"comb.extract {value} from {lsb} : (i{width}) -> i{to_width}")

    def _resize(self, value: str, width: int, to_width: int, signed: bool) -> str:
        if to_width <= width:
            return self._extract(value, width, 0, to_width)
        ext = to_width - width
        if signed:
            sign = self._extract(value, width, width - 1, 1)
            high = sign if ext == 1 else self._op(f"comb.replicate {sign} : (i1) -> i{ext}")
        else:
            high = self._constant(0, ext)
        return self._concat([(high, ext), (value, width)])

    def _fit(self, e: Expr, width: int) -> str:
        """The value of `e` at `width` bits: truncated, or extended per its own signedness."""
        if isinstance(e, Const):
            return self._constant(e.value, width)
        return self._resize(self.visit(e), e.typ.width, width, e.typ.signed)

    def _mux(self, sel: str, a: str, b: str, width: int) -> str:
        return self._op(f"comb.mux {sel}, {a}, {b} : i{width}")

    # ------------------------------------------------------------- expressions

    def visit_const(self, e: Const) -> str:
        return self._constant(e.value, e.typ.width)

    def visit_signal(self, e: Signal) -> str:
        if e.kind in ("input", "reg") or e._source_instance is not None:
            return f"%{e.name}"
        if e._driver is None:
            raise ValueError(f"Signal '{e.name}' ({e.kind}) has no driver.")
        return self._fit(e._driver, e.typ.width)

    def visit_op1(self, e: Op1) -> str:
        if e.op != "~":
            raise NotImplementedError(f"Unary op '{e.op}' not implemented.")
        return self._not(self._fit(e.a, e.typ.width), e.typ.width)

    def _not(self, value: str, width: int) -> str:
        return self._op(f"comb.xor {value}, {self._constant(-1, width)} : i{width}")

    def visit_op2(self, e: Op2) -> str:
        w = e.typ.width
        if e.op in _ARITH or e.op in _BITWISE:
            a, b = self._fit(e.a, w), self._fit(e.b, w)
            value = self._op(f"comb.{_ARITH.get(e.op) or _BITWISE[e.op]} {a}, {b} : i{w}")
            return self._not(value, w) if e.op == "nand" else value
        if e.op in _SHIFT:
            # Shift the pattern at a width that holds the operand, the result and the (unsigned) amount.
            wide = max(w, e.a.typ.width, e.b.typ.width)
            a, b = (self._resize(self.visit(x), x.typ.width, wide, signed=False) for x in (e.a, e.b))
            return self._extract(self._op(f"comb.{_SHIFT[e.op]} {a}, {b} : i{wide}"), wide, 0, w)
        if e.op in _COMPARE:
            # Exact integer compare: operands of mixed signedness need one more bit to both fit a signed type.
            signed = e.a.typ.signed or e.b.typ.signed
            wide = max(e.a.typ.width, e.b.typ.width) + (e.a.typ.signed != e.b.typ.signed)
            a, b = self._fit(e.a, wide), self._fit(e.b, wide)
            predicate = _COMPARE[e.op] if e.op in ("==", "!=") else ("s" if signed else "u") + _COMPARE[e.op]
            return self._resize(self._op(f"comb.icmp {predicate} {a}, {b} : i{wide}"), 1, w, signed=False)
        raise NotImplementedError(f"Binary op '{e.op}' not implemented.")

    def visit_ternary(self, e: Ternary) -> str:
        sel, sel_w, w = self.visit(e.sel), e.sel.typ.width, e.typ.width
        if sel_w > 1:   # true iff nonzero
            sel = self._op(f"comb.icmp ne {sel}, {self._constant(0, sel_w)} : i{sel_w}")
        return self._mux(sel, self._fit(e.a, w), self._fit(e.b, w), w)

    def visit_concat(self, e: Concat) -> str:
        parts = [(self.visit(p), p.typ.width) for p in e.parts if p.typ.width > 0]
        if not parts:
            raise ValueError("Cannot emit a zero-width concatenation.")
        return self._concat(parts[::-1])

    def visit_slice(self, e: Slice) -> str:
        return self._extract(self.visit(e.a), e.a.typ.width, e.lsb, e.typ.width)

    def visit_resize(self, e: Resize) -> str:
        return self._fit(e.a, e.to_width)

    # ------------------------------------------------------------- state

    def _register(self, r: Signal) -> None:
        if r._driver is None:
            raise ValueError(f"Register '{r.name}' has no next-state assignment.")
        w = r.typ.width
        reset = ""
        if not r._no_reset:
            init = r._init.value if r._init is not None else 0
            reset = f" reset async %{self.ir.rst.name}, {self._constant(init, w)}"
        self.lines.append(f"%{r.name} = seq.firreg {self._fit(r._driver, w)} clock {self._clock}{reset} : i{w}")

    # Memories come from the ports of the simulation store, not from the primitive's custom Verilog:
    #   never written                  -> constant array
    #   written, no init or reset arm  -> seq.firmem
    #   otherwise                      -> one register per word, as seq.firmem can only be initialized from a file and
    #                                     cannot be cleared in one cycle
    # Arrays are padded with zeros to the full address range: an out-of-range read gives 0, as in the simulator.

    def _declare_memory(self, m: _MemoryArray) -> None:
        w, size = m.typ.width, 1 << m._addr_t.width
        masks = {wp.mask.typ.width if wp.mask is not None else 0 for wp in m.write_ports}
        if not m.needs_clock():
            values = ", ".join(f"{_literal(v, w)} : i{w}" for v in [*[0] * (size - m.depth), *m.init_sim_state()[::-1]])
            self.lines.append(f"%{m.name} = hw.aggregate_constant [{values}] : !hw.array<{size}xi{w}>")
        elif m.init is None and m.reset is None and len(masks) == 1:
            self._firmem[id(m)] = f"<{m.depth} x {w}{''.join(f', mask {n}' for n in masks if n)}>"
            self.lines.append(f"%{m.name} = seq.firmem 0, 1, undefined, undefined : {self._firmem[id(m)]}")
        else:
            padding = [self._constant(0, w) for _ in range(size - m.depth)]
            words = [*padding, *(self._word(m, i) for i in reversed(range(m.depth)))]
            self.lines.append(f"%{m.name} = hw.array_create {', '.join(words)} : i{w}")

    @staticmethod
    def _word(m: _MemoryArray, i: int) -> str:
        return f"%{m.name}.{i}"   # `.` occurs in no Verilog identifier, so this cannot clash with a signal

    def visit_array_index(self, e: _ArrayIndex) -> str:
        m, addr, addr_w = e.mem, self.visit(e.addr_wire), e.mem._addr_t.width
        if id(m) in self._firmem:
            return self._op(f"seq.firmem.read_port %{m.name}[{addr}], clock {self._clock} : {self._firmem[id(m)]}")
        return self._op(f"hw.array_get %{m.name}[{addr}] : !hw.array<{1 << addr_w}xi{m.typ.width}>, i{addr_w}")

    def _write_memory(self, m: _MemoryArray) -> None:
        if not m.needs_clock():
            return
        if id(m) not in self._firmem:
            self._word_registers(m)
            return
        for i, wp in enumerate(m.write_ports):
            addr, data, enable = self.visit(wp.addr), self.visit(wp.data), self.visit(wp.enable)
            # The last write to an address wins. CIRCT 1.166.1 disagrees with itself on the order that `port_order`
            # stands for (firtool: first write wins, arcilator: last), so earlier ports yield to later ones here.
            mask = None if wp.mask is None else self.visit(wp.mask)
            for later in m.write_ports[i + 1:]:
                same = self._op(f"comb.icmp eq {addr}, {self.visit(later.addr)} : i{m._addr_t.width}")
                collision = self._op(f"comb.and {self.visit(later.enable)}, {same} : i1")
                if mask is None:
                    enable = self._op(f"comb.and {enable}, {self._not(collision, 1)} : i1")
                else:
                    n = wp.mask.typ.width
                    kept = self._op(f"comb.and {mask}, {self._not(self.visit(later.mask), n)} : i{n}")
                    mask = self._mux(collision, kept, mask, n)
            operand, typ = ("", "") if mask is None else (f" mask {mask}", f", i{wp.mask.typ.width}")
            self.lines.append(f"seq.firmem.write_port %{m.name}[{addr}] = {data}, clock {self._clock} "
                              f"enable {enable}{operand} : {self._firmem[id(m)]}{typ}")

    def _word_registers(self, m: _MemoryArray) -> None:
        w, addr_w, init = m.typ.width, m._addr_t.width, m.init_sim_state()
        for i in range(m.depth):
            word = self._word(m, i)
            value = word
            for wp in m.write_ports:   # in port order: the last write to an address wins
                selected = self._op(f"comb.icmp eq {self.visit(wp.addr)}, {self._constant(i, addr_w)} : i{addr_w}")
                enable = self._op(f"comb.and {self.visit(wp.enable)}, {selected} : i1")
                data = self.visit(wp.data)
                if wp.mask is not None:
                    data = self._merge_masked(value, data, self.visit(wp.mask), w, wp.chunk_w)
                value = self._mux(enable, data, value, w)
            if m.reset is not None:   # the reset arm has priority over the writes
                value = self._mux(self.visit(m.reset.enable), self.visit(m.reset.value), value, w)
            preset = "" if m.init is None else f" preset {_literal(init[i], w)}"
            self.lines.append(f"{word} = seq.firreg {value} clock {self._clock}{preset} : i{w}")

    def _merge_masked(self, old: str, new: str, mask: str, width: int, chunk_w: int) -> str:
        chunks = width // chunk_w
        merged = [(self._mux(self._extract(mask, chunks, c, 1), self._extract(new, width, c * chunk_w, chunk_w),
                             self._extract(old, width, c * chunk_w, chunk_w), chunk_w), chunk_w)
                  for c in range(chunks)]
        return self._concat(merged[::-1])


def ir_to_mlir(ir, *, inline: bool = False) -> str:
    """Translate a :class:`~spire.ir.SpireIR` to MLIR text (``SpireIR.to_mlir()`` is the public entry point)."""
    if inline:
        ir = ir.for_backend()
    else:
        ir.collect_signals()
    symbols = module_symbols(ir.definitions())
    return "\n".join(_MlirEmitter(body).run(symbols) for body in symbols)
