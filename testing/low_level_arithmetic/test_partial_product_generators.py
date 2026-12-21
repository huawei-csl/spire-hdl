"""Check every supported operand polarity against the packed product."""
from itertools import product

import pytest

from spire import Simulator
from spire.arithmetic.int_multipliers.eval.multiplier_stage_options_demo_lib import PPGOption
from spire.arithmetic.int_multipliers.multipliers.multiplier_stage_core import StageBasedMultiplierBasic
from spire.expr import reset_shared_cache


@pytest.mark.parametrize("generator,signed_a,signed_b", [
    pytest.param(option.value, sa, sb, id=f"{option.name}-{sa}-{sb}")
    for option in PPGOption if option is not PPGOption.NONE
    for sa, sb in option.value.supported_signatures
])
def test_four_bit_product(generator, signed_a, signed_b):
    reset_shared_cache()
    dut = StageBasedMultiplierBasic(4, 4, signed_a=signed_a, signed_b=signed_b, ppg_cls=generator)
    sim = Simulator(dut.to_netlist("multiply"))
    for a, b in product(range(16), repeat=2):
        sim.set("a", a).set("b", b).eval()
        x = a - 16 if signed_a and a >= 8 else a
        y = b - 16 if signed_b and b >= 8 else b
        assert sim.get("y", signed=False) == (x * y) & 0xff
