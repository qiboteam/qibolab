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
    with pytest.raises(ValueError, match="cannot be realized"):
        Param.from_range(irange, Parameter.duration, ParamRole.DURATION, None, None)


def test_param_from_range_short_pulse_duration():
    pulse = Pulse(duration=40, amplitude=0.1, envelope=Rectangular())
    with pytest.raises(ValueError, match="between 4 and 8 ns") as exc:
        Param.from_range(
            (6, 100, 1), Parameter.duration, ParamRole.DURATION, pulse, None
        )
    assert "Offending durations (ns): 6, 7." in str(exc.value)
