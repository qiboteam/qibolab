"""Rectangular readout probes are synthesized with `set_awg_offs`, as rectangular
pulses, instead of being played from waveform memory."""

import numpy as np
import pytest

from qibolab._core.execution_parameters import AcquisitionType, ExecutionParameters
from qibolab._core.instruments.qblox.limits import MAX_WAIT, WAVEFORM_MEMORY
from qibolab._core.instruments.qblox.q1asm.ast_ import (
    Acquire,
    Instr,
    Play,
    Register,
    ResetPh,
    SetAwgGain,
    SetAwgOffs,
    UpdParam,
    Wait,
)
from qibolab._core.instruments.qblox.sequence.readout import QbloxReadout
from qibolab._core.instruments.qblox.sequence.sequence import Q1Sequence, compile
from qibolab._core.instruments.qblox.validate import validate_sequence
from qibolab._core.pulses import Acquisition, Gaussian, Pulse, Rectangular
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

AMPLITUDE = 16383
"""`set_awg_offs` immediate of a 0.5 amplitude."""


def _compile(readout: QbloxReadout, sweepers=None, channel="ch1") -> Q1Sequence:
    options = ExecutionParameters(nshots=1, relaxation_time=100)
    return compile(
        PulseSequence([(channel, readout)]),
        sweepers or [],
        options,
        sampling_rate=1.0,
        merged_vzs=True,
    )[channel]


def _instructions(q1seq: Q1Sequence) -> list[Instr]:
    return [line.instruction for line in q1seq.program.lines]


def _readout(probe=1000, acquisition=1000, tof=200, envelope=None) -> QbloxReadout:
    return QbloxReadout(
        probe=Pulse(duration=probe, amplitude=0.5, envelope=envelope or Rectangular()),
        acquisition=Acquisition(duration=acquisition),
        time_of_flight=tof,
    )


def _block(q1seq: Q1Sequence) -> list[Instr]:
    """Readout block, from the phase reset to the probe-off `upd_param`."""
    instrs = _instructions(q1seq)
    start = next(i for i, instr in enumerate(instrs) if isinstance(instr, ResetPh))
    end = max(
        i for i, instr in enumerate(instrs) if instr == SetAwgOffs(value_0=0, value_1=0)
    )
    return instrs[start : end + 2]


@pytest.mark.parametrize(
    ("probe", "acquire", "off"),
    # a probe lasting until the readout end is switched off right before it
    [(800, 600, 200), (1000, 796, 4), (1200, 996, 4)],
)
def test_readout_probe_is_synthesized_through_offsets(probe, acquire, off):
    q1seq = _compile(_readout(probe=probe))
    assert len(q1seq.waveforms) == 0
    assert not any(isinstance(i, Play) for i in _instructions(q1seq))
    # probe on, acquisition after the time of flight, probe off during the acquisition
    block = _block(q1seq)
    assert block[1:3] == [
        SetAwgOffs(value_0=AMPLITUDE, value_1=0),
        UpdParam(duration=200),
    ]
    assert isinstance(block[3], Acquire) and block[3].duration == acquire
    assert block[4:] == [SetAwgOffs(value_0=0, value_1=0), UpdParam(duration=off)]
    # the split `acquire` does not shorten the integration
    assert q1seq.integration_length == 1000


@pytest.mark.parametrize("probe", [200_000, 2 * MAX_WAIT + 2])
def test_long_readout_probe(probe):
    """A probe longer than the waveform memory, and than a single real-time
    instruction, keeps the exact timing, with only 16-bit immediates once finalized."""
    assert probe > WAVEFORM_MEMORY
    q1seq = _compile(_readout(probe=probe, acquisition=probe))
    assert len(q1seq.waveforms) == 0
    timed = [i for i in _block(q1seq) if isinstance(i, (UpdParam, Acquire, Wait))]
    assert all(
        isinstance(i.duration, int) and 4 <= i.duration <= MAX_WAIT for i in timed
    )
    assert q1seq.integration_length == probe
    validate_sequence(q1seq, is_qrm=True, acquisition_type=AcquisitionType.INTEGRATION)


@pytest.mark.parametrize(
    "readout",
    [
        _readout(envelope=Gaussian(rel_sigma=0.2)),
        # the probe ends before the acquisition starts
        _readout(probe=100),
        # events too close to be resolved by real-time instructions
        _readout(tof=0),
        _readout(tof=2),
    ],
)
def test_readout_probe_played_from_waveform_memory(readout):
    q1seq = _compile(readout)
    assert len(q1seq.waveforms) == 2
    assert any(isinstance(i, Play) for i in _instructions(q1seq))
    assert q1seq.integration_length == 1000


def test_readout_amplitude_sweeper():
    readout = _readout()
    sweeper = Sweeper(
        parameter=Parameter.amplitude, values=np.array([0.1, 0.2]), pulses=[readout]
    )
    instrs = _instructions(_compile(readout, [[sweeper]]))
    assert not any(isinstance(i, (Play, SetAwgGain)) for i in instrs)
    assert any(
        isinstance(i, SetAwgOffs) and isinstance(i.value_0, Register) for i in instrs
    )


def test_offset_sweep_on_probe_alias_is_rejected():
    """The probe of a readout plays on the probe alias of its acquisition channel."""
    sweeper = Sweeper(
        parameter=Parameter.offset, values=np.array([0.1, 0.2]), channels=["q0/probe"]
    )
    with pytest.raises(ValueError, match="Cannot sweep the offset"):
        _compile(_readout(), [[sweeper]], channel="q0/acquisition")


_READOUT = _readout()
_ACQUISITION = Acquisition(duration=1000)


@pytest.mark.parametrize(
    "event,swept",
    [
        (_READOUT, _READOUT),
        (_READOUT, _READOUT.probe),
        (_ACQUISITION, _ACQUISITION),
    ],
    ids=["readout", "probe", "acquisition"],
)
def test_acquisition_duration_sweep_is_rejected(event, swept):
    sweeper = Sweeper(
        parameter=Parameter.duration, values=np.array([400.0, 800.0]), pulses=[swept]
    )
    with pytest.raises(NotImplementedError, match="durations can not be swept"):
        _compile(event, [[sweeper]])
