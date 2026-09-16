"""``build_context`` + ``Component.build()``: one graph per instance, chosen while the component is constructed.

``build()`` runs ``elaborate()`` by default and ``model()`` under ``build_context(variant="model")`` when the class
defines one. ``to_netlist()`` and ``Simulator`` lower and run whatever was built — no mode switch anywhere else.
"""
from __future__ import annotations

import pytest

from spire import (Component, IORecord, Input, Output, Register, Simulator, UInt, VerifiedComponent, Wire,
                   build_context)
from spire.control_structures import else_, if_
from spire.expr import mux, reset_shared_cache


class ShiftAdd(Component):
    """4x4 -> 8 multiplier as a shift-and-add array; no model()."""

    def __init__(self):
        self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), p=Output(UInt(8)))
        self.build()

    def elaborate(self):
        acc = Wire(UInt(8), name="exact_acc0")
        acc <<= 0
        for i in range(4):
            pp = Wire(UInt(8), name=f"exact_pp{i}")
            pp <<= mux(self.io.b[i], self.io.a << i, 0)
            nxt = Wire(UInt(8), name=f"exact_acc{i + 1}")
            nxt <<= acc + pp
            acc = nxt
        self.io.p <<= acc


class ShiftAddMul(ShiftAdd, VerifiedComponent):
    """The same exact graph plus a model(): one ``*`` node — VerifiedComponent mixed into an existing component."""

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


def test_default_build_is_exact_and_rtl_is_identical_with_and_without_model():
    reset_shared_cache()
    plain = ShiftAdd().to_verilog("mul")
    reset_shared_cache()
    modelled = ShiftAddMul().to_verilog("mul")
    assert plain == modelled
    assert "exact_acc4" in modelled and "model_prod" not in modelled and " * " not in modelled


def test_model_variant_builds_only_the_model_graph():
    reset_shared_cache()
    exact = ShiftAddMul()
    with build_context(variant="model"):
        model = ShiftAddMul()
    assert exact.to_netlist().variant == "exact" and model.to_netlist().variant == "model"
    ex_vals, ex_sigs = _products(exact)
    mo_vals, mo_sigs = _products(model)
    assert ex_vals == mo_vals == [a * b for a, b in VECTORS]
    assert "exact_acc4" in ex_sigs and "model_prod" not in ex_sigs
    assert "model_prod" in mo_sigs and "exact_acc4" not in mo_sigs
    assert " * " in model.to_verilog("mul")      # a model-variant netlist emits: the design DB stores it as golden.v


class Accum(VerifiedComponent):
    """Sequential model with an ``if_`` on the register: single graph, so the conditional needs no special casing."""

    def __init__(self):
        self.io = IORecord(inc=Input(UInt(4)), clr=Input(UInt(1)), total=Output(UInt(8)))
        self.build()

    def elaborate(self):
        r = Register(UInt(8), init=0, name="exact_r")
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
    for variant in ("exact", "model"):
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
        assert ("model_r" in names) == (variant == "model") and ("exact_r" in names) == (variant == "exact")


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
    exact = Top()
    with build_context(variant="model"):
        model = Top()
    ex, mo = Simulator(exact), Simulator(model)
    for a, b in VECTORS:
        ex.set("a", a).set("b", b).set("c", 1)
        mo.set("a", a).set("b", b).set("c", 1)
        ex.eval()
        mo.eval()
        assert ex.get("y") == mo.get("y") == a * b + 1
    assert "model_prod" in mo.list_signals() and "model_prod" not in ex.list_signals()
    assert "model_prod" not in exact.to_verilog("top")


def test_context_is_scoped_and_nests():
    with build_context(variant="model"):
        with build_context(variant="exact"):
            inner = ShiftAddMul()
        outer = ShiftAddMul()
    after = ShiftAddMul()
    assert (inner._variant, outer._variant, after._variant) == ("exact", "model", "exact")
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
    assert "exact_acc4" in Simulator(plain).list_signals() and not hasattr(plain, "_variant")
    assert bare._variant == "exact" and bare.to_netlist().variant == "exact"
