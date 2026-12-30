import pytest

from qibolab._core.instruments.qblox.sequence.sweepers import Param, ParamRole
from qibolab._core.pulses import Pulse, Rectangular
from qibolab._core.sweeper import Parameter


def test_param_from_range_frequency():
    param = Param.from_range(
        (-100e6, 100e6, 10e6), Parameter.frequency, ParamRole.FREQUENCY, None, "drive"
    )
    assert param.start == int(-400e6) % (2**32)
    assert param.step == 40e6


@pytest.mark.parametrize(
    ("kind", "role"),
    [(Parameter.offset, ParamRole.OFFSET), (Parameter.amplitude, ParamRole.AMPLITUDE)],
)
def test_param_from_range_converts_once(kind, role):
    param = Param.from_range((0.1, 0.3, 0.1), kind, role, None, "drive")
    assert param.start == 3276
    assert param.step == 3276


@pytest.mark.parametrize("irange", [(500e6, 400e6, -10e6), (400e6, 500e6, 10e6)])
def test_param_from_range_invalid_frequency(irange):
    with pytest.raises(ValueError, match="IF frequency must be a float between"):
        Param.from_range(
            irange, Parameter.frequency, ParamRole.FREQUENCY, None, "drive"
        )


@pytest.mark.parametrize("irange", [(0, 20, 4), (4, 10, 1)])
def test_param_from_range_wait(irange):
    Param.from_range(irange, Parameter.duration, ParamRole.DURATION, None, None)


@pytest.mark.parametrize("irange", [(1, 10, 1), (0, 10, 2)])
def test_param_from_range_short_wait(irange):
    with pytest.raises(ValueError, match="at least 4 ns for delays"):
        Param.from_range(irange, Parameter.duration, ParamRole.DURATION, None, None)


def test_param_from_range_short_pulse_duration():
    pulse = Pulse(duration=4, amplitude=0.1, envelope=Rectangular())
    # here the progression is (4, 8, 12, ...), all accepted values
    # since they all imply either no wait instruction at all or
    # with waiting times >= 4 ns
    Param.from_range((4, 20, 4), Parameter.duration, ParamRole.DURATION, pulse, None)
    # here the progression is (4, 6, 8, ...) and 6 is not allowed because it
    # will imply a wait 2 ns long, which is not possible
    with pytest.raises(ValueError, match="at least 8 ns for pulses"):
        Param.from_range(
            (4, 20, 2), Parameter.duration, ParamRole.DURATION, pulse, None
        )
