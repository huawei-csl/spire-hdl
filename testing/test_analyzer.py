from spire import Component, IORecord, Input, Output, SpireIR, UInt


class _Increment(Component):
    def __init__(self):
        self.io = IORecord(a=Input(UInt(4)), y=Output(UInt(4)))
        self.elaborate()

    def elaborate(self):
        self.io.y <<= self.io.a + 1


def test_analysis_follows_child_inputs_but_stops_at_own_inputs():
    top = SpireIR("top", with_clock=False, with_reset=False)
    x = top.input(UInt(4), "x")
    result = top.output(UInt(4), "result")
    first, second = _Increment(), _Increment()
    first.io.a <<= x
    second.io.a <<= first.io.y
    result <<= second.io.y

    report = top.analyze()
    assert report.op_nodes == 2
    assert report.output_depth == {"result": 2}
    # The second child's input still has an external driver when analyzed alone.
    child = second.analyze()
    assert child.op_nodes == 1
    assert child.max_depth == 1


def test_child_input_feedback_stops_at_register():
    top = SpireIR("counter")
    value = top.output(UInt(4), "value")
    state = top.reg(UInt(4), "state")
    inc = _Increment()
    inc.io.a <<= state ^ 3
    state <<= inc.io.y
    value <<= state

    report = top.analyze()
    assert report.reg_next_depth == {"state": 2}
    assert report.output_depth == {"value": 0}
    assert report.op_nodes == 2
    assert top.analyze(include_reg_cones=False).op_nodes == 0
