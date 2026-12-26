"""``build_context`` + ``Component.build()``: one graph per instance, chosen while the component is constructed.

``build()`` runs ``elaborate()`` by default and ``model()`` under ``build_context(variant="model")`` when the class
defines one. ``to_ir()`` and ``Simulator`` lower and run whatever was built — no mode switch anywhere else.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from spire import (Component, IORecord, ImportedComponent, Input, Output, Register, Signal, Simulator, UInt,
                   VerifiedComponent, Wire, build_context)
from spire.control_structures import else_, if_
from spire.expr import mux, reset_shared_cache


@dataclass
class _PlainPorts:
    x: Signal


@pytest.mark.parametrize("container", [dict, _PlainPorts, namedtuple("Ports", "x"), SimpleNamespace])
def test_component_rejects_implicit_port_containers(container):
    with pytest.raises(TypeError, match="io must be an IORecord or CompositeRecord"):
        ImportedComponent(container(x=Input(UInt(4))))


class ShiftAdd(Component):
    """4x4 -> 8 multiplier as a shift-and-add array; no model()."""

    def __init__(self):
        self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), p=Output(UInt(8)))
        self.build()

    def elaborate(self):
        acc = Wire(UInt(8), name="impl_acc0")
        acc <<= 0
        for i in range(4):
            pp = Wire(UInt(8), name=f"impl_pp{i}")
            pp <<= mux(self.io.b[i], self.io.a << i, 0)
            nxt = Wire(UInt(8), name=f"impl_acc{i + 1}")
            nxt <<= acc + pp
            acc = nxt
        self.io.p <<= acc


class ShiftAddMul(ShiftAdd, VerifiedComponent):
    """The same implementation graph plus a model(): one ``*`` node — VerifiedComponent mixed into an existing component."""

    def model(self):
        prod = Wire(UInt(8), name="model_prod")
        prod <<= self.io.a * self.io.b
        self.io.p <<= prod


VECTORS = [(a, b) for a in (0, 1, 3, 7, 15) for b in (0, 2, 5, 9, 15)]


def _products(comp):
    sim = Simulator(comp)
    out = []
    for a, b in VECTORS:
        sim.set("a", a).set("b", b)
        sim.eval()
        out.append(sim.get("p"))
    return out, sim.list_signals()


def test_default_build_is_impl_and_rtl_is_identical_with_and_without_model():
    reset_shared_cache()
    plain = ShiftAdd().to_verilog("mul")
    reset_shared_cache()
    modelled = ShiftAddMul().to_verilog("mul")
    assert plain == modelled
    assert "impl_acc4" in modelled and "model_prod" not in modelled and " * " not in modelled


def test_component_forwards_constructor_arguments_and_finalizes_once():
    events = []

    class Tagged(ShiftAdd):
        def __new__(cls, *, tag):
            events.append(("new", tag))
            return super().__new__(cls)

        def __init__(self, *, tag):
            super().__init__()
            events.append(("init", tag))

        def _finalize(self):
            events.append(("finalize", self.io.p.name))
            super()._finalize()

    comp = Tagged(tag="mul")
    assert events == [("new", "mul"), ("init", "mul"), ("finalize", "p")]
    assert comp.to_ir()._ports_of("output") == [comp.io.p]
    assert not hasattr(comp, "_ctor_args")


def test_clone_replays_positional_and_keyword_arguments_in_active_context():
    class Offset(VerifiedComponent):
        def __init__(self, width, *, offset):
            self.io = IORecord(a=Input(UInt(width)), y=Output(UInt(width)))
            self.offset = offset
            self.build()

        def elaborate(self):
            self.io.y <<= self.io.a + self.offset

        def model(self):
            self.io.y <<= self.offset + self.io.a

    original = Offset(8, offset=3)
    with build_context("model"):
        twin = original.clone()
    assert original.to_ir().variant == "impl" and twin.to_ir().variant == "model"
    assert twin.io.a is not original.io.a and twin.io.y is not original.io.y
    assert Simulator(twin).set("a", 100).eval().get("y") == 103


def test_model_variant_builds_only_the_model_graph():
    reset_shared_cache()
    impl = ShiftAddMul()
    with build_context(variant="model"):
        model = ShiftAddMul()
    assert impl.to_ir().variant == "impl" and model.to_ir().variant == "model"
    ex_vals, ex_sigs = _products(impl)
    mo_vals, mo_sigs = _products(model)
    assert ex_vals == mo_vals == [a * b for a, b in VECTORS]
    assert "impl_acc4" in ex_sigs and "model_prod" not in ex_sigs
    assert "model_prod" in mo_sigs and "impl_acc4" not in mo_sigs
    assert " * " in model.to_verilog("mul")      # a model-variant IR object emits: the design DB stores it as golden.v


class Accum(VerifiedComponent):
    """Sequential model with an ``if_`` on the register: single graph, so the conditional needs no special casing."""

    def __init__(self):
        self.io = IORecord(inc=Input(UInt(4)), clr=Input(UInt(1)), total=Output(UInt(8)))
        self.build()

    def elaborate(self):
        r = Register(UInt(8), init=0, name="impl_r")
        r <<= mux(self.io.clr, 0, r + self.io.inc)
        self.io.total <<= r

    def model(self):
        r = Register(UInt(8), init=0, name="model_r")
        r <<= r + self.io.inc
        self.io.total <<= r
        with if_(self.io.clr):
            r <<= 0
        with else_():
            pass


def test_sequential_model_with_conditional():
    for variant in ("impl", "model"):
        reset_shared_cache()
        with build_context(variant):
            comp = Accum()
        sim = Simulator(comp)
        sim.deassert_reset()
        sim.set("inc", 3).set("clr", 0).step().step()
        assert sim.get("total") == 6
        sim.set("clr", 1).step()
        assert sim.get("total") == 0
        names = sim.list_signals()
        assert ("model_r" in names) == (variant == "model") and ("impl_r" in names) == (variant == "impl")


class Top(Component):
    """A plain parent that still calls elaborate() directly; its modelled child follows the context."""

    def __init__(self):
        self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), c=Input(UInt(4)), y=Output(UInt(8)))
        self.elaborate()

    def elaborate(self):
        self.mul = ShiftAddMul()
        self.mul.io.a <<= self.io.a
        self.mul.io.b <<= self.io.b
        self.io.y <<= self.mul.io.p + self.io.c


def test_nested_model_follows_the_context_of_the_parent_construction():
    reset_shared_cache()
    impl = Top()
    with build_context(variant="model"):
        model = Top()
    ex, mo = Simulator(impl), Simulator(model)
    for a, b in VECTORS:
        ex.set("a", a).set("b", b).set("c", 1)
        mo.set("a", a).set("b", b).set("c", 1)
        ex.eval()
        mo.eval()
        assert ex.get("y") == mo.get("y") == a * b + 1
    assert "model_prod" in mo.list_signals() and "model_prod" not in ex.list_signals()
    assert "model_prod" not in impl.to_verilog("top")


def test_context_is_scoped_and_nests():
    with build_context(variant="model"):
        with build_context(variant="impl"):
            inner = ShiftAddMul()
        outer = ShiftAddMul()
    after = ShiftAddMul()
    assert (inner._variant, outer._variant, after._variant) == ("impl", "model", "impl")
    with pytest.raises(ValueError, match="variant"):
        with build_context("fast"):
            pass


def test_model_without_build_call_is_an_error():
    class Forgot(ShiftAdd, VerifiedComponent):
        def __init__(self):
            self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), p=Output(UInt(8)))
            self.elaborate()

        def model(self):
            self.io.p <<= self.io.a * self.io.b

    with pytest.raises(TypeError, match="self.build\\(\\)"):
        Forgot()


def test_components_without_model_are_their_own_model():
    """A plain Component (build() == elaborate()) and a VerifiedComponent without model() both elaborate under
    variant="model"; nothing of the feature exists on plain Component."""
    class Bare(VerifiedComponent):
        def __init__(self):
            self.io = IORecord(a=Input(UInt(1)), y=Output(UInt(1)))
            self.build()

        def elaborate(self):
            self.io.y <<= self.io.a

    assert not hasattr(ShiftAdd, "has_model") and not Bare.has_model() and ShiftAddMul.has_model()
    with build_context(variant="model"):
        plain, bare = ShiftAdd(), Bare()
    assert "impl_acc4" in Simulator(plain).list_signals() and not hasattr(plain, "_variant")
    assert bare._variant == "impl" and bare.to_ir().variant == "impl"
