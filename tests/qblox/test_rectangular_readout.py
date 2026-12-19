"""Rectangular readout probes are synthesized with `set_awg_offs`, as rectangular
pulses, instead of being played from waveform memory."""

import numpy as np
import pytest

from qibolab._core.execution_parameters import AcquisitionType, ExecutionParameters
from qibolab._core.instruments.qblox.config.sequencer import _integration_length
from qibolab._core.instruments.qblox.limits import WAVEFORM_MEMORY
from qibolab._core.instruments.qblox.q1asm.ast_ import (
    Acquire,
    Instr,
    Line,
    Play,
    Register,
    ResetPh,
    SetAwgGain,
    SetAwgOffs,
    UpdParam,
    Wait,
)
from qibolab._core.instruments.qblox.sequence.acquisition import (
    Acquisition as AcquisitionMemory,
)
from qibolab._core.instruments.qblox.sequence.acquisition import AcquisitionSpec
from qibolab._core.instruments.qblox.sequence.experiment import _process_offset_readout
from qibolab._core.instruments.qblox.sequence.finalize.rules.wait import MAX_WAIT
from qibolab._core.instruments.qblox.sequence.sequence import Q1Sequence, compile
from qibolab._core.instruments.qblox.sequence.sweepers import offset_readout_schedule
from qibolab._core.instruments.qblox.validate import validate_sequence
from qibolab._core.pulses import Acquisition, Gaussian, Pulse, Readout, Rectangular
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

AMPLITUDE = 16383
"""`set_awg_offs` immediate of a 0.5 amplitude."""


def _compile(sequence, sweepers=None):
    options = ExecutionParameters(nshots=1, relaxation_time=100)
    return compile(
        PulseSequence(sequence),
        sweepers or [],
        options,
        sampling_rate=1.0,
        merged_vzs=True,
    )


def _instructions(q1seq: Q1Sequence) -> list[Instr]:
    return [line.instruction for line in q1seq.program.lines]


def _readout(probe=1000, acquisition=1000, tof=200, envelope=None) -> Readout:
    readout = Readout(
        probe=Pulse(duration=probe, amplitude=0.5, envelope=envelope or Rectangular()),
        acquisition=Acquisition(duration=acquisition),
    )
    return readout.model_copy(update={"time_of_flight": tof})


def _block(readout: Readout) -> list[Instr]:
    """Readout block, as emitted before the finalization of the program."""
    acquisitions = {
        readout.id: AcquisitionSpec(
            acquisition=AcquisitionMemory(num_bins=1, index=0),
            duration=int(readout.duration),
        )
    }
    return [
        line.instruction if isinstance(line, Line) else line
        for line in _process_offset_readout(readout, set(), acquisitions)
    ]


def _timeline(block: list[Instr]) -> int:
    """Real-time duration of a block."""
    return sum(i.duration for i in block if isinstance(i, (UpdParam, Acquire, Wait)))


def test_readout_probe_is_synthesized_through_offsets():
    q1seq = _compile([("ch1", _readout())])["ch1"]
    assert len(q1seq.waveforms) == 0
    assert not any(isinstance(i, Play) for i in _instructions(q1seq))
    block = _block(_readout())
    # probe on, acquisition after the time of flight, probe off during the acquisition
    assert [type(i) for i in block] == [
        ResetPh,
        SetAwgOffs,
        UpdParam,
        Acquire,
        SetAwgOffs,
        UpdParam,
    ]
    assert block[1] == SetAwgOffs(value_0=AMPLITUDE, value_1=0)
    assert block[2] == UpdParam(duration=200)
    assert block[3].duration == 800
    assert block[4] == SetAwgOffs(value_0=0, value_1=0)
    assert block[5] == UpdParam(duration=200)
    # the block lasts as the readout
    assert _timeline(block) == 200 + 1000


def test_integration_length_from_acquisition_window():
    """The split `acquire` does not shorten the integration."""
    q1seq = _compile([("ch1", _readout())])["ch1"]
    assert q1seq.integration_length == 1000
    assert _integration_length(q1seq) == 1000


def test_probe_starting_with_acquisition():
    block = _block(_readout(tof=0))
    assert [type(i) for i in block] == [
        ResetPh,
        SetAwgOffs,
        Acquire,
        SetAwgOffs,
        UpdParam,
    ]
    assert block[2].duration == 1000
    # the probe ends with the acquisition: the final `upd_param` adds 4 ns
    assert block[4] == UpdParam(duration=4)
    assert _timeline(block) == 1004


@pytest.mark.parametrize("probe", [200_000, 2 * MAX_WAIT + 2])
def test_long_readout_probe(probe):
    """A probe longer than the waveform memory, and than a single real-time
    instruction, keeps the exact timing, with only 16-bit immediates once finalized."""
    assert probe > WAVEFORM_MEMORY
    readout = _readout(probe=probe, acquisition=probe)
    block = _block(readout)
    assert all(
        4 <= i.duration <= MAX_WAIT for i in block if isinstance(i, (UpdParam, Acquire))
    )
    assert _timeline(block) == 200 + probe
    q1seq = _compile([("ch1", readout)])["ch1"]
    assert len(q1seq.waveforms) == 0
    assert all(
        not isinstance(i.duration, int) or 4 <= i.duration <= MAX_WAIT
        for i in _instructions(q1seq)
        if isinstance(i, (UpdParam, Acquire, Wait))
    )
    assert q1seq.integration_length == probe
    validate_sequence(q1seq, is_qrm=True, acquisition_type=AcquisitionType.INTEGRATION)


@pytest.mark.parametrize(
    "readout",
    [
        _readout(envelope=Gaussian(rel_sigma=0.2)),
        _readout(probe=4, acquisition=1000),
        # the probe would outlast the readout
        _readout(probe=2000, acquisition=1000),
        # events too close to be resolved by real-time instructions
        _readout(tof=2),
        _readout(probe=1198, acquisition=1000),
    ],
)
def test_readout_probe_played_from_waveform_memory(readout):
    assert offset_readout_schedule(readout) is None
    q1seq = _compile([("ch1", readout)])["ch1"]
    assert len(q1seq.waveforms) == 2
    assert any(isinstance(i, Play) for i in _instructions(q1seq))
    assert q1seq.integration_length is None


def test_readout_amplitude_sweeper():
    readout = _readout()
    sweeper = Sweeper(
        parameter=Parameter.amplitude, values=np.array([0.1, 0.2]), pulses=[readout]
    )
    q1seq = _compile([("ch1", readout)], [[sweeper]])["ch1"]
    instrs = _instructions(q1seq)
    assert len(q1seq.waveforms) == 0
    assert not any(isinstance(i, SetAwgGain) for i in instrs)
    assert any(
        isinstance(i, SetAwgOffs) and isinstance(i.value_0, Register) for i in instrs
    )


def test_offset_sweep_on_probe_alias_is_rejected():
    """The probe of a readout plays on the probe alias of its acquisition channel."""
    sweeper = Sweeper(
        parameter=Parameter.offset, values=np.array([0.1, 0.2]), channels=["q0/probe"]
    )
    with pytest.raises(ValueError, match="Cannot sweep the offset"):
        _compile([("q0/acquisition", _readout())], [[sweeper]])
