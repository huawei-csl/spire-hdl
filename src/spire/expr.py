# expr.py
# A tiny, SpinalHDL-inspired EDSL for Python → Verilog
from __future__ import annotations
import itertools
from typing import Optional, Union, Sequence
from spire.signal_name_inference import (
    infer_signal_name_from_assignment,
    mark_expr_name,
    sanitize_signal_name,
)
from spire.hdl_traits import HDLValue, Assignable, HDLValueLike
from spire import construction
from spire.shape import Bool, HDLType, SInt, UInt


# -----------------------------
# Shared sub-expression (CSE) support
# -----------------------------

class _SharedCache:
    """
    Tracks how many times an Expr *instance* is wrapped via as_expr(...).
    On the 2nd time, we create a Verilog wire (sig_{index}) with a driver = original expr.
    Further uses return that wire to shrink emitted Verilog.
    """
    counts: dict[int, int] = {}              # node_id -> count
    expr2sig: dict[int, "Signal"] = {}       # node_id -> created Signal
    wires: list["Signal"] = []               # all created wires in encounter order
    index: int = 0                           # for naming sig_{index}
    uid = itertools.count(1)                 # unique id for each expression
    used_names: set[str] = set()             # legacy, no longer consulted (kept for optimize-state snapshots)
    opportunistic: bool = True               # wrap every subexpr into a wire (see flat_emit)

    @classmethod
    def reset(cls):
        cls.counts.clear()
        cls.expr2sig.clear()
        cls.wires.clear()
        cls.index = 0
        cls.used_names.clear()
        # note: `opportunistic` is intentionally NOT reset — it's a caller policy (see flat_emit), not per-module state.


def reset_shared_cache():
    """Call this before emitting each Verilog module to avoid cross-module bleed."""
    _SharedCache.reset()


import contextlib as _contextlib


@_contextlib.contextmanager
def flat_emit(enabled: bool = True):
    """Build without opportunistic subexpression sharing — keeps value-safe (1-bit boolean) logic inline,
    which can map better on PPA. Emission stays value-conformant: see ``spire.passes.width_isolation``."""
    old = _SharedCache.opportunistic
    _SharedCache.opportunistic = not enabled
    try:
        yield
    finally:
        _SharedCache.opportunistic = old


def get_shared_wires() -> list["Signal"]:
    """Access the created wires (for inclusion in module's declarations/assigns)."""
    return list(_SharedCache.wires)

def _create_new_shared_wire(typ: HDLType, suggested_name: Optional[str] = None) -> "Signal":
    # Construction names are provisional (possibly duplicated across builds); the collector assigns canonical
    # per-design names at emission — suggested names are uniquified there, anonymous ones renumbered.
    base = sanitize_signal_name(suggested_name) if suggested_name else None
    if base:
        name = base
    else:
        name = f"sig_{_SharedCache.index}"
        _SharedCache.index += 1
    sig = Signal(typ=typ, kind="wire", name=name)
    sig._auto_generated = True
    sig._anonymous_name = base is None
    _SharedCache.wires.append(sig)
    return sig


def _maybe_share(e: "Expr", force_share=False) -> "Expr":
    """
    If this exact Expr instance is seen the 2nd time via as_expr(...),
    create a 'wire sig_{index}' that drives from the original expression.
    On 3rd+ times, reuse the same wire.
    Leaf Signals/Consts are skipped (they're already "named"/literal).

    Each Expr is keyed by a monotonically increasing UID (assigned lazily)
    rather than ``id(e)``, so that Python's address recycling after GC
    cannot cause false cache hits.
    """
    if isinstance(e, (Signal, Const)):
        return e

    uid = getattr(e, '_cse_uid', None)
    if uid is None:
        uid = next(_SharedCache.uid)
        e._cse_uid = uid
    cnt = _SharedCache.counts.get(uid, 0) + 1
    _SharedCache.counts[uid] = cnt

    # Reuse an already-created wire for this exact instance.
    if uid in _SharedCache.expr2sig:
        return _SharedCache.expr2sig[uid]

    cnt_share = 1  # at what count start sharing
    opportunistic = _SharedCache.opportunistic and cnt == cnt_share
    if force_share or opportunistic:
        sig = _create_new_shared_wire(e.typ, getattr(e, "_suggested_name", None))
        sig._driver = e  # continuous assignment: assign sig = <original expr>;
        _SharedCache.expr2sig[uid] = sig
        return sig
    return e


# -----------------------------
# Expressions
# -----------------------------


class Expr(HDLValue[HDLType]):
    # HDLValue: a bare Expr is a single leaf.
    def to_list(self) -> list["Expr"]:
        return [self]

    # Prevent accidental use in Python control flow.
    def __bool__(self):
        raise TypeError("HDL expressions cannot be used as Python booleans. Use mux()/comparators/etc.")

    # Arithmetic
    def __add__(self, other: ExprLike) -> "Expr":
        return op_add(self, as_expr(other))

    def __radd__(self, other: ExprLike) -> "Expr":
        return op_add(as_expr(other), self)

    def __sub__(self, other: ExprLike) -> "Expr":
        return op_sub(self, as_expr(other))

    def __rsub__(self, other: ExprLike) -> "Expr":
        return op_sub(as_expr(other), self)

    def __neg__(self) -> "Expr":
        return op_sub(as_expr(0), self)

    def __mul__(self, other: ExprLike) -> "Expr":
        return op_mul(self, as_expr(other))

    def __rmul__(self, other: ExprLike) -> "Expr":
        return op_mul(as_expr(other), self)

    # Bitwise and logic
    def __and__(self, other: ExprLike) -> "Expr":
        return op_bit(self, as_expr(other), "&")

    def __rand__(self, other: ExprLike) -> "Expr":
        return op_bit(as_expr(other), self, "&")

    def __or__(self, other: ExprLike) -> "Expr":
        return op_bit(self, as_expr(other), "|")

    def __ror__(self, other: ExprLike) -> "Expr":
        return op_bit(as_expr(other), self, "|")

    def __xor__(self, other: ExprLike) -> "Expr":
        return op_bit(self, as_expr(other), "^")

    def __rxor__(self, other: ExprLike) -> "Expr":
        return op_bit(as_expr(other), self, "^")

    def __invert__(self) -> "Expr":
        return op_not(self)

    # Shifts (logical). For variable shifts, result width is source width.
    def __lshift__(self, other: ExprLike) -> "Expr":
        return op_shift(self, as_expr(other), "<<")

    def __rshift__(self, other: ExprLike) -> "Expr":
        return op_shift(self, as_expr(other), ">>")

    # Comparators → Bool(1)
    def __eq__(self, other: ExprLike) -> "Expr":
        return op_cmp(self, as_expr(other), "==")

    def __ne__(self, other: ExprLike) -> "Expr":
        return op_cmp(self, as_expr(other), "!=")

    def __lt__(self, other: ExprLike) -> "Expr":
        return op_cmp(self, as_expr(other), "<")

    def __le__(self, other: ExprLike) -> "Expr":
        return op_cmp(self, as_expr(other), "<=")

    def __gt__(self, other: ExprLike) -> "Expr":
        return op_cmp(self, as_expr(other), ">")

    def __ge__(self, other: ExprLike) -> "Expr":
        return op_cmp(self, as_expr(other), ">=")

    # Indexing / slicing
    def __getitem__(self, sl: Union[int, slice]) -> "Expr":
        width = self.typ.width

        def _norm_idx(i: int, *, for_stop: bool = False) -> int:
            """
            Convert possibly-negative index to [0, width] (for_stop=True) or [0, width-1].
            Negative indices are interpreted Python-style: -1 == width-1, etc.
            """
            if i < 0:
                i += width
            # start index: 0 <= i < width
            # stop index:  0 <= i <= width  (for_stop=True allows i == width)
            if i < 0 or i > width or (not for_stop and i == width):
                raise ValueError(f"Index {i} out of range for width {width}")
            return i

        # -------------------------
        # Single-bit indexing
        # -------------------------
        if isinstance(sl, int):
            idx = _norm_idx(sl, for_stop=False)
            base = self if isinstance(self, (Const, Signal)) else _maybe_share(self, force_share=True)
            return Slice(base, idx, idx + 1)

        # -------------------------
        # Slicing
        # -------------------------
        if isinstance(sl, slice):
            if sl.step not in (None, 1):
                raise ValueError("Slice step must be 1")

            # Python-style defaults
            start = 0 if sl.start is None else sl.start
            stop = width if sl.stop is None else sl.stop

            # Normalize negatives
            start = _norm_idx(start, for_stop=False)
            stop = _norm_idx(stop, for_stop=True)

            if stop <= start:
                raise ValueError("Slice stop must be > start")

            base = self if isinstance(self, (Const, Signal)) else _maybe_share(self, force_share=True)
            return Slice(base, start, stop)

        raise TypeError("Unsupported index type")

    def to_verilog(self) -> str:
        raise NotImplementedError

    def as_expr(self) -> "Expr":
        """
        Returns self, but may replace it by a shared wire once this
        exact Expr instance has been seen multiple times.
        """
        return _maybe_share(self)


ExprLike = Union[Expr, int, bool]
WIRE_LIKE_KINDS = ("wire", "input", "output")

# -----------------------------
# Leaf nodes
# -----------------------------


class Const(Expr):
    def __init__(self, value: int, typ: HDLType):
        super().__init__(typ)
        self.value = int(value)
        w = typ.width
        if w == 0:
            lo = hi = 0  # zero-width placeholders (Concat) may only hold 0
        elif typ.signed:
            lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
        else:
            lo, hi = 0, (1 << w) - 1
        if not lo <= self.value <= hi:
            kind = f"SInt({w})" if typ.signed else f"UInt({w})"
            raise ValueError(f"Const value {self.value} is not representable in {kind}")

    def to_verilog(self) -> str:
        if self.typ.is_bool and not self.typ.signed:  # 1'b1 is unsigned, a signed 1-bit "1" is -1
            return "1'b1" if self.value != 0 else "1'b0"
        if self.typ.width == 0:
            raise ValueError("Cannot emit zero-width constants directly; use them only as placeholders in Concat.")

        val = int(self.value)

        if val < 0:
            w = self.typ.width
            if val == -(1 << (w - 1)):
                # `-w'sd<2^(w-1)>` would read back as +2^(w-1) in a wider context; emit the pattern reinterpreted.
                return f"$signed({w}'d{val & ((1 << w) - 1)})"
            return f"-{w}'sd{abs(val)}"

        # Non-negative: choose signedness from the declared type
        base = "sd" if self.typ.signed else "d"
        return f"{self.typ.width}'{base}{val}"


class Signal(Expr, Assignable):
    def __init__(self, typ: Optional[HDLType] = None, kind: Optional[str] = None, name: Optional[str] = None):
        if isinstance(typ, str):
            # Guard against the old argument order Signal(name, typ, kind) — `name` is now last.
            raise TypeError("Signal(typ, kind, name=None): argument order changed — 'name' is now last (pass name= or reorder).")
        if not isinstance(typ, HDLType) or kind is None:
            raise TypeError("Signal requires an HDLType and a kind, e.g. Signal(UInt(8), 'input')")
        super().__init__(typ)
        self._given_name = name  # or None ⇒ record machinery may (re)name this leaf from its field path
        if name is None:
            # Infer from the assignment target, e.g. ``clk = Signal(UInt(8), "input")`` → ``"clk"``.
            name = infer_signal_name_from_assignment(kind, "signal", __file__, construction.__file__)
        self.name = name
        self.kind = kind  # 'input' | 'output' | 'wire' | 'reg'
        self._driver: Optional[Expr] = None  # for wire/output
        self._init: Optional[Expr] = None  # for reg
        self._no_reset: bool = False  # for reg: the framework reset does not touch it (Register(..., reset=False))
        self._auto_generated: bool = False  # for internal use
        # Custom-verilog tagging — when a Component opts to emit a hand-written Verilog block in place of its
        # auto-generated logic, the framework tags the elaborate()-created signals so the emitter knows to skip
        # them. Sim still uses `_driver` normally (these flags are emission-time only).
        self._no_emit_decl: bool = False   # skip `wire …;` / `reg …;` declaration
        self._no_emit_drive: bool = False  # skip the `assign` or always-block driver line

    def _copy_name_from(self, source: Signal) -> None:
        """Keep the resolved path and the explicit name used when nesting again."""
        self.name = source.name
        self._given_name = source._given_name

    def assign(self, rhs: HDLValueLike) -> None:
        self._drive(rhs.to_bits() if isinstance(rhs, HDLValue) else rhs)

    def _drive(self, driver: ExprLike) -> None:
        self._driver = fit_width(as_expr(driver), self.typ)

    def set_init(self, init: ExprLike):
        if self.kind != "reg":
            raise TypeError("init can only be set on registers")
        e = as_expr(init)
        if self._no_reset:
            raise ValueError(f"register '{self.name}' has reset=False: it has no reset value, so no init")
        if not isinstance(e, Const):
            raise ValueError("Register init must be a constant; build an explicit mux for dynamic reset values")
        self._init = Const(e.value, self.typ)  # re-typed to the register; representability-checked by Const

    def to_verilog(self) -> str:
        return self.name

    def __repr__(self):
        return f"Signal(name={self.name!r}, kind={self.kind}, typ=<{self.typ.width}{'s' if self.typ.signed else 'u'}>)"


def fit_type(expr: ExprLike, to_type: HDLType) -> Signal:
    """Cast an expression to a specific type including sign extension (if source type is signed) or truncation as needed."""
    s = _create_new_shared_wire(to_type)
    s <<= fit_width(as_expr(expr), to_type)
    return s

def reinterpret(expr: ExprLike, to_type: HDLType) -> Signal:
    """Reinterpret an expression as a different type without changing bits. Widths must match."""
    e = as_expr(expr)
    if e.typ.width != to_type.width:
        raise ValueError("reinterpret requires same width")
    s = _create_new_shared_wire(to_type)
    s._driver = e
    return s

def with_type(e: Expr, t: HDLType) -> Expr:
    """`e` fitted to the width and signedness of `t`; like `fit_type`, but adds a wire only to change the signedness."""
    e = fit_width(e, t)
    return e if e.typ.signed == t.signed else reinterpret(e, t)

def is_transparent_wire(e: Expr) -> bool:
    """Whether `e` is an auto-generated wire that only names its driver. A `reinterpret` wire is not transparent: it has
    the driver's bits but gives them another type."""
    if not (isinstance(e, Signal) and getattr(e, "_auto_generated", False) and e._driver is not None):
        return False
    d = e._driver.typ
    return e.typ.width == d.width and e.typ.signed == d.signed

# explicit register
class Register(Signal, metaclass=construction.RegisterMeta):
    """A clocked register. Reset loads `init` (default 0). With `reset=False` the reset does not touch it: a
    cheaper flop whose value after reset is unknown, so the design must write it before using it (no `init`)."""

    def __init__(self, typ: HDLType, init: Optional[ExprLike] = None, name: Optional[str]=None, *,
                 reset: bool = True):
        super().__init__(typ, kind="reg", name=name)   # name inferred by Signal when None
        self._no_reset = not reset
        if init is not None:
            self.set_init(init)

# explicit wire
class Wire(Signal, metaclass=construction.PortMeta):
    def __init__(self, typ: HDLType, name: Optional[str]=None):
        super().__init__(typ, kind="wire", name=name)   # name inferred by Signal when None

# explicit IO ports — Signal with a preset direction (siblings of Wire/Register).
# Used as IORecord fields; standalone `x = Input(UInt(8))` self-names via the same inference
# as Wire/Register. Inside a record, a leaf without an explicit name (`_given_name is None`) is
# named from its field path (the robust source inside an `IORecord(a=Input(...))` call); an
# explicit name= survives record wraps as the last path segment.
class Input(Signal, metaclass=construction.PortMeta):
    def __init__(self, typ: HDLType, name: Optional[str]=None):
        super().__init__(typ, kind="input", name=name)   # name inferred by Signal when None

class Output(Signal, metaclass=construction.PortMeta):
    def __init__(self, typ: HDLType, name: Optional[str]=None):
        super().__init__(typ, kind="output", name=name)  # name inferred by Signal when None


# -----------------------------
# Compound nodes
# -----------------------------


class Op2(Expr):
    def __init__(self, a: Expr, b: Expr, op: str, typ: HDLType):
        super().__init__(typ)
        self.a = a
        self.b = b
        self.op = op

    def to_verilog(self) -> str:
        if self.op != "nand":
            return f"({self.a.to_verilog()} {self.op} {self.b.to_verilog()})"
        else:
            return f"~({self.a.to_verilog()} & {self.b.to_verilog()})"  # nand # experimental feature


class Op1(Expr):
    def __init__(self, a: Expr, op: str, typ: HDLType):
        super().__init__(typ)
        self.a = a
        self.op = op

    def to_verilog(self) -> str:
        return f"({self.op}{self.a.to_verilog()})"


class Ternary(Expr):
    def __init__(self, sel: Expr, a: Expr, b: Expr):
        self.sel = sel
        self.a = a
        self.b = b
        # wide enough for either branch's value, signed if either is
        super().__init__(common_type(self.a, self.b))

    def to_verilog(self) -> str:
        a = fit_width(self.a, self.typ).to_verilog()
        b = fit_width(self.b, self.typ).to_verilog()
        return f"({self.sel.to_verilog()} ? {a} : {b})"


class Concat(Expr):
    def __init__(self, parts: Sequence[Expr]):
        self.parts = [p for p in (as_expr(x) for x in list(parts)) if p.typ.width > 0]
        if not self.parts:
            raise ValueError("Concat must include at least one non-zero-width part.")
        w = sum(p.typ.width for p in self.parts)
        super().__init__(HDLType(w, signed=False, is_bool=False))

    def to_verilog(self) -> str:
        inner = ", ".join(p.to_verilog() for p in reversed(self.parts))
        return f"{{{inner}}}"


class Slice(Expr):
    def __init__(self, a: Expr, start: int, stop: int):
        if start < 0 or stop < 0:
            raise ValueError("Slice bounds must be >= 0")
        if stop <= start:
            raise ValueError("Slice stop must be > start")
        self.a = as_expr(a)
        if stop > self.a.typ.width:
            raise ValueError("Slice stop exceeds signal width")
        self.start = start
        self.lsb = start
        self.msb = stop - 1
        width = stop - start
        super().__init__(HDLType(width, signed=False, is_bool=(width == 1)))

    def to_verilog(self) -> str:
        # Full-width slice is a no-op — avoids illegal bit-select on 1-bit signals
        if self.start == 0 and self.msb + 1 == self.a.typ.width:
            return self.a.to_verilog()
        # Constant folding: evaluate bit-select at codegen time to avoid
        # illegal Verilog like 5'd31[4] (bit-select on a constant literal)
        if isinstance(self.a, Const):
            extracted = (self.a.value >> self.lsb) & ((1 << self.typ.width) - 1)
            return Const(extracted, self.typ).to_verilog()
        if self.typ.width == 1:
            return f"{self.a.to_verilog()}[{self.lsb}]"
        return f"{self.a.to_verilog()}[{self.msb}:{self.lsb}]"


class Resize(Expr):
    def __init__(self, a: Expr, to_width: int):
        self.a = a
        self.to_width = to_width
        super().__init__(HDLType(to_width, signed=a.typ.signed, is_bool=(to_width == 1)))

    def to_verilog(self) -> str:
        aw = self.a.typ.width
        tw = self.to_width
        if aw == tw:
            return self.a.to_verilog()
        
        # If operand is a constant, re-emit its resized value directly (avoids patterns like (8'sd0)[7]).
        # Truncation keeps low bits, extension follows the source sign — Python's `&` on negatives does both.
        if isinstance(self.a, Const):
            pattern = self.a.value & ((1 << tw) - 1)
            v = pattern - (1 << tw) if self.typ.signed and (pattern >> (tw - 1)) & 1 else pattern
            return Const(v, HDLType(tw, signed=self.typ.signed, is_bool=(tw == 1))).to_verilog()
        
        if aw > tw:
            # truncate LSBs kept (common hardware pattern)
            return f"{self.a.to_verilog()}[{tw-1}:0]"
        # extend
        ext_bits = tw - aw
        if self.a.typ.signed:
            # Sign-extend: { ext_bits copies of MSB, src }
            if aw == 1:
                signbit = self.a.to_verilog()
            else:
                signbit = f"{self.a.to_verilog()}[{aw-1}]"
            return f"{{{{{ext_bits}{{{signbit}}}}}, {self.a.to_verilog()}}}"
        else:
            return f"{{{{{ext_bits}{{1'b0}}}}, {self.a.to_verilog()}}}"


# -----------------------------
# Operator helpers
# -----------------------------

def bits_required(v: int) -> int:
    if v == 0:
        return 1
    if v > 0:
        return v.bit_length()
    return (-v).bit_length() + 1  # include sign


def as_expr(x: ExprLike) -> Expr:
    if isinstance(x, Expr):
        # Route through the instance method so sharing can occur
        return x.as_expr()
    if isinstance(x, bool):
        return Const(1 if x else 0, Bool())
    if isinstance(x, int):
        signed = x < 0
        w = bits_required(x)
        return Const(x, HDLType(w, signed=signed))
    raise TypeError(f"Cannot convert {type(x)} to Expr")


def bitwise_result_type(a: Expr, b: Expr) -> HDLType:
    """Signed only if both operands are: `signed & mask` with an unsigned mask reads as the masked bits."""
    return HDLType(max(a.typ.width, b.typ.width), signed=a.typ.signed and b.typ.signed)


def common_type(*exprs: Expr) -> HDLType:
    """The narrowest type holding every value of all operands: signed if any is, and an unsigned operand then needs one
    more bit to stay non-negative."""
    signed = any(e.typ.signed for e in exprs)
    return HDLType(max(e.typ.width + (signed and not e.typ.signed) for e in exprs), signed=signed)


def add_result_type(a: Expr, b: Expr) -> HDLType:
    t = common_type(a, b)
    return HDLType(t.width + 1, signed=t.signed)


def sub_result_type(a: Expr, b: Expr) -> HDLType:
    """Always signed: the difference of two unsigned values can be negative."""
    return HDLType(common_type(a, b).width + 1, signed=True)


def mul_result_type(a: Expr, b: Expr) -> HDLType:
    return HDLType(a.typ.width + b.typ.width, signed=a.typ.signed or b.typ.signed)


def fit_width(e: Expr, t: HDLType) -> Expr:
    """Fits wdith including sign-extension or truncation as needed."""
    if e.typ.width == t.width:
        return e
    if e.typ.width > t.width:
        e = _maybe_share(e, force_share=True)  # for verilog emission
    return Resize(e, t.width)

# helper functions for sign/zero extension
def s_ext(expr: Expr, width: int) -> Expr:
    if expr.typ.width >= width:
        raise ValueError("s_ext: target width must be greater than expr width")
    return fit_width(fit_type(expr, SInt(expr.typ.width)), SInt(width))

def z_ext(expr: Expr, width: int) -> Expr:
    if expr.typ.width >= width:
        raise ValueError("z_ext: target width must be greater than expr width")
    return fit_width(fit_type(expr, UInt(expr.typ.width)), UInt(width))

# -----------------------------

def _align_mixed_arith(a: Expr, b: Expr, t: HDLType) -> tuple:
    """Materialize mixed-signedness operands at the result width, each extended per its own signedness."""
    if a.typ.signed == b.typ.signed:
        return a, b
    return fit_width(a, t), fit_width(b, t)


def op_add(a: Expr, b: Expr) -> Expr:
    t = add_result_type(a, b)
    a, b = _align_mixed_arith(a, b, t)
    return mark_expr_name(Op2(a, b, "+", t), __file__)


def op_sub(a: Expr, b: Expr) -> Expr:
    t = sub_result_type(a, b)
    a, b = _align_mixed_arith(a, b, t)
    return mark_expr_name(Op2(a, b, "-", t), __file__)


def op_mul(a: Expr, b: Expr) -> Expr:
    t = mul_result_type(a, b)
    a, b = _align_mixed_arith(a, b, t)
    return mark_expr_name(Op2(a, b, "*", t), __file__)


def op_bit(a: Expr, b: Expr, sym: str) -> Expr:
    t = bitwise_result_type(a, b)
    return mark_expr_name(Op2(fit_width(a, t), fit_width(b, t), sym, t), __file__)


def op_not(a: Expr) -> Expr:
    return mark_expr_name(Op1(a, "~", HDLType(a.typ.width, signed=a.typ.signed, is_bool=a.typ.is_bool)), __file__)


def op_shift(a: Expr, b: Expr, sym: str) -> Expr:
    if isinstance(b, Const) and b.value < 0:
        raise ValueError(f"Shift amount must be >= 0, got {b.value}")
    # if b is const, widen on left shift; otherwise keep width
    if isinstance(b, Const) and sym == "<<":
        t = HDLType(a.typ.width + b.value, signed=a.typ.signed)
    else:
        t = HDLType(a.typ.width, signed=a.typ.signed)
    return mark_expr_name(Op2(a, b, sym, t), __file__)


def op_cmp(a: Expr, b: Expr, sym: str) -> Expr:
    if a.typ.signed != b.typ.signed:
        # Mixed signedness: promote both operands to a signed type one bit wider than the widest operand, so both
        # values are represented exactly and the comparison is an exact integer compare (signed via declarations).
        t_p = HDLType(max(a.typ.width, b.typ.width) + 1, signed=True)

        def _promote(e: Expr) -> Expr:
            if isinstance(e, Const):
                return Const(e.value, t_p)
            if e.typ.signed:
                return fit_width(e, t_p)
            return fit_type(e, t_p)  # zero-extend, then a declared-signed wire

        return mark_expr_name(Op2(_promote(a), _promote(b), sym, Bool()), __file__)

    # Uniform signedness: align widths; each operand extends per the common signedness.
    w = max(a.typ.width, b.typ.width)
    t_target = HDLType(w, signed=a.typ.signed)
    a_al = a if isinstance(a, Const) else fit_width(a, t_target)
    b_al = b if isinstance(b, Const) else fit_width(b, t_target)
    return mark_expr_name(Op2(a_al, b_al, sym, Bool()), __file__)


def mux(sel: ExprLike, a: ExprLike, b: ExprLike) -> Expr:
    return Ternary(as_expr(sel), as_expr(a), as_expr(b))

# alias
def mux_if(if_cond: ExprLike, then_expr: ExprLike, else_expr: ExprLike) -> Expr:
    return mux(if_cond, then_expr, else_expr)


def cat(*parts: ExprLike) -> Expr:
    return Concat([as_expr(p) for p in parts])
