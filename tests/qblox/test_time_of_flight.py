"""The time of flight postpones the acquisition, without taking time in the sequence."""

import numpy as np
import pytest

from qibolab._core.components import AcquisitionConfig
from qibolab._core.execution_parameters import AcquisitionType, ExecutionParameters
from qibolab._core.instruments.qblox.cluster import _batch_sequences
from qibolab._core.instruments.qblox.q1asm.ast_ import (
    Acquire,
    AcquireWeighed,
    Play,
    ResetPh,
)
from qibolab._core.instruments.qblox.sequence.readout import QbloxReadout
from qibolab._core.instruments.qblox.sequence.sequence import compile
from qibolab._core.pulses import Acquisition, Delay, Gaussian, Pulse, Readout
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

OPTIONS = ExecutionParameters(
    nshots=1, relaxation_time=100, acquisition_type=AcquisitionType.INTEGRATION
)


def _pulse(duration):
    return Pulse(duration=duration, amplitude=0.1, envelope=Gaussian(rel_sigma=0.2))


def _readout(probe=900, acquisition=1000):
    return QbloxReadout(
        probe=_pulse(probe),
        acquisition=Acquisition(duration=acquisition),
        time_of_flight=300,
    )


def _compile(sequence, sweepers=(), **kwargs):
    return compile(sequence, sweepers, OPTIONS, 1.0, True, **kwargs)


def _times(q1seq, *kinds):
    """Start times of the given instructions, since the beginning of the experiment."""
    time = -8  # `upd_param` and `wait_sync`, before the experiment
    times = []
    for line in q1seq.program.lines:
        if isinstance(line.instruction, kinds):
            times.append(time)
        time += getattr(line.instruction, "duration", 0)
    return times


@pytest.mark.parametrize("kernels", [{}, {"0/acquisition": np.full(1000, 1 - 1j)}])
def test_time_of_flight_only_delays_the_acquisition(kernels):
    """Measure, play a pulse as soon as the readout ends, and measure again after it."""
    sequence = PulseSequence(
        [
            ("0/acquisition", _readout()),
            ("0/drive", Delay(duration=1000)),
            ("0/drive", _pulse(duration=300)),
            ("0/acquisition", Delay(duration=300)),
            ("0/acquisition", _readout()),
        ]
    )
    compiled = _compile(sequence, kernels=kernels)
    readout, drive = compiled["0/acquisition"], compiled["0/drive"]

    # each one starts when the previous ends
    probes = _times(readout, Play)
    assert probes == [0, 1300]
    assert _times(drive, Play) == [1000]
    # but the signal of each probe is acquired one time of flight later
    assert _times(readout, Acquire, AcquireWeighed) == [300, 1600]
    # and with the same phase, reset at each probe
    assert _times(readout, ResetPh)[:2] == probes


def test_acquisition_can_be_shorter_than_its_probe():
    """E.g. to skip the ring up, through the delay, without including the ring down."""
    sequence = PulseSequence(
        [
            ("0/acquisition", _readout(probe=1000, acquisition=800)),
            # the acquisition lasts from 300 to 1100 ns
            ("0/acquisition", Delay(duration=100)),
            ("0/acquisition", _readout(probe=1000, acquisition=800)),
        ]
    )
    readout = _compile(sequence)["0/acquisition"]

    assert readout.integration_length == 800
    # the first probe is played until its end
    assert _times(readout, Play) == [0, 1100]
    assert _times(readout, Acquire) == [300, 1400]


def test_shot_waits_for_the_end_of_the_acquisition():
    sequence = PulseSequence([("0/acquisition", _readout())])
    readout = _compile(sequence)["0/acquisition"]
    # the phase is also reset at the end of the shot
    shot_end = _times(readout, ResetPh)[-1]
    assert shot_end == 300 + 1000 + OPTIONS.relaxation_time


def test_sequences_played_together_wait_for_the_end_of_the_acquisition():
    """The relaxation time in between starts when the last acquisition ends."""
    [sequence] = _batch_sequences(
        [
            PulseSequence([("0/acquisition", Readout.from_probe(_pulse(1000)))]),
            PulseSequence([("0/acquisition", Readout.from_probe(_pulse(1000)))]),
        ],
        sweepers=[],
        options=OPTIONS,
        qcm_channels=set(),
        qrm_channels={"0/acquisition"},
        configs={"0/acquisition": AcquisitionConfig(delay=300, smearing=0)},
        latencies={"0/acquisition": 40},
    )
    readout = _compile(sequence)["0/acquisition"]
    time_of_flight = 300 + 40
    assert _times(readout, Play) == [
        0,
        time_of_flight + 1000 + OPTIONS.relaxation_time,
    ]


@pytest.mark.parametrize(
    "sequence, error",
    [
        (
            PulseSequence([("0/acquisition", _readout(probe=100, acquisition=300))]),
            "time of flight",
        ),
        (
            PulseSequence(
                [
                    ("0/acquisition", _readout()),
                    ("0/acquisition", Delay(duration=299)),
                    ("0/acquisition", _readout()),
                ]
            ),
            "previous acquisition",
        ),
        (
            PulseSequence(
                [
                    ("0/acquisition", _readout()),
                    ("0/acquisition", Delay(duration=299)),
                    ("0/acquisition", Acquisition(duration=1000)),
                ]
            ),
            "previous acquisition",
        ),
    ],
)
def test_measurements_which_do_not_fit_are_rejected(sequence, error):
    with pytest.raises(ValueError, match=error):
        _compile(sequence)


def test_shortest_swept_delay_has_to_separate_readouts():
    delay = Delay(duration=0)
    sequence = PulseSequence(
        [
            ("0/acquisition", _readout()),
            ("0/acquisition", delay),
            ("0/acquisition", _readout()),
        ]
    )

    def sweep(*values):
        return [[Sweeper(parameter=Parameter.duration, range=values, pulses=[delay])]]

    _compile(sequence, sweep(300, 1000, 100))
    with pytest.raises(ValueError, match="previous acquisition"):
        _compile(sequence, sweep(296, 1000, 100))
