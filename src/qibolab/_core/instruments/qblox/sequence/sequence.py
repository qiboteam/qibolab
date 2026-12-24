from collections.abc import Collection, Iterable, Mapping
from typing import Annotated

import numpy as np
import numpy.typing as npt
from pydantic import PlainSerializer, PlainValidator

from qibolab._core.execution_parameters import ExecutionParameters
from qibolab._core.identifier import ChannelId
from qibolab._core.pulses import Acquisition, Align, Pulse, PulseLike, Readout
from qibolab._core.sequence import PulseSequence
from qibolab._core.serialize import Model
from qibolab._core.sweeper import (
    ParallelSweepers,
    Parameter,
    swept_channels,
    swept_pulses,
)

from ..q1asm import Program, parse
from ..q1asm.ast_ import Line, Stop
from .acquisition import (
    Acquisitions,
    MeasureId,
    Weights,
    acquisitions,
    check_kernel,
    kernel_weights,
)
from .program import program, twpa_program
from .sweepers import is_offset_rectangular
from .waveforms import Waveform, WaveformIndex, waveforms

__all__ = ["CW_PROGRAM", "CW_WAVEFORM_INDEX", "Q1Sequence"]

CW_WAVEFORM_INDEX: WaveformIndex = 0
"""Memory index of the waveform played in continuous waveform mode."""
CW_PROGRAM = Program(elements=[Line.instr(Stop())])
"""Program of continuous waveform sequences.

In continuous waveform mode, the Q1 sequence processor is not involved, and the program
is reduced to a single ``stop`` instruction.
"""


def _apply_sampling_rate(
    sequence: Iterable[PulseLike],
    sweepers: list[ParallelSweepers],
    sampling_rate: float,
) -> tuple[list[PulseLike], list[ParallelSweepers]]:
    sequence_ = [
        p.model_copy(
            update={"duration": p.duration * sampling_rate}
            if not isinstance(p, Align)
            # TODO: replace with `hasattr(p, "duration")`
            # but it's not passing the type checker
            # https://github.com/microsoft/pylance-release/issues/2237
            else {}
        )
        for p in sequence
    ]
    sweepers_ = [
        [
            (s * sampling_rate) if s.parameter is Parameter.duration else s
            for s in parsweep
        ]
        for parsweep in sweepers
    ]
    return (sequence_, sweepers_)


class Q1Sequence(Model):
    waveforms: dict[WaveformIndex, Waveform]
    weights: Weights
    acquisitions: Acquisitions
    program: Annotated[
        Program,
        PlainSerializer(lambda p: p.asm()),
        PlainValidator(lambda p: p if isinstance(p, Program) else parse(p)),
    ]
    integration_length: int | None = None
    """Integration length [samples], from the acquisition windows."""

    @classmethod
    def from_pulses(
        cls,
        sequence: list[PulseLike],
        sweepers: list[ParallelSweepers],
        options: ExecutionParameters,
        sampling_rate: float,
        channel: set[ChannelId],
        duration: float,
        merged_vzs: bool,
        kernel: npt.NDArray | None = None,
    ) -> "Q1Sequence":
        padding = (
            duration
            - sum(p.duration if not isinstance(p, Align) else 0 for p in sequence)
        ) * sampling_rate
        pulse_and_readout_ids = {
            pulse.id for pulse in sequence if isinstance(pulse, (Pulse, Readout))
        }
        waveform_specs, pulse_realization = waveforms(
            sequence,
            sampling_rate,
            amplitude_swept=set(swept_pulses(sweepers, {Parameter.amplitude})),
            duration_swept={
                pulse_id: sweeper
                for pulse_id, sweeper in swept_pulses(
                    sweepers, {Parameter.duration}
                ).items()
                if pulse_id in pulse_and_readout_ids
            },
        )
        sequence, sweepers = _apply_sampling_rate(sequence, sweepers, sampling_rate)
        if kernel is not None:
            check_kernel(kernel, sequence, sweepers)
        acquisitions_ = acquisitions(
            sequence,
            np.prod(options.bins(sweepers), dtype=int),
            weighted=kernel is not None,
        )
        return cls(
            integration_length=_integration_length(sequence),
            waveforms={k: w.waveform for k, w in waveform_specs.items()},
            weights=kernel_weights(kernel) if kernel is not None else {},
            acquisitions={k: a.acquisition for k, a in acquisitions_.items()},
            program=program(
                sequence,
                pulse_realization,
                acquisitions_,
                options,
                sweepers,
                channel,
                int(padding),
                merged_vzs,
            ),
        )

    @classmethod
    def from_twpa(
        cls,
        options: ExecutionParameters,
        sweepers: list[ParallelSweepers],
        sampling_rate: float,
        channel: ChannelId,
        duration: float,
        offset: float = 1.0,
    ) -> "Q1Sequence":
        """Sweep a TWPA pump, synchronized with the other sequencers.

        The swept offsets are scaled by ``offset``, applying the remainder of the pump
        power beyond its port attenuation (cf.
        :func:`~qibolab._core.instruments.qblox.twpa.twpa_attenuation_and_offset`).
        """
        duration_samples = int(duration * sampling_rate)
        _, sweepers_ = _apply_sampling_rate([], sweepers, sampling_rate)
        if offset != 1.0:
            sweepers_ = [
                [
                    (s * offset)
                    if s.parameter is Parameter.offset
                    and s.channels is not None
                    and channel in s.channels
                    else s
                    for s in parsweep
                ]
                for parsweep in sweepers_
            ]
        return cls(
            waveforms={},
            weights={},
            acquisitions={},
            program=twpa_program(
                options,
                sweepers_,
                {channel},
                duration_samples,
            ),
        )

    @classmethod
    def cw(cls) -> "Q1Sequence":
        return cls(
            waveforms={
                CW_WAVEFORM_INDEX: Waveform(data=np.zeros(4), index=CW_WAVEFORM_INDEX)
            },
            weights={},
            acquisitions={},
            program=CW_PROGRAM,
        )

    @classmethod
    def empty(cls) -> "Q1Sequence":
        return cls(
            waveforms={}, weights={}, acquisitions={}, program=Program(elements=[])
        )

    @property
    def is_continuous_wave(self) -> bool:
        """Whether the sequence is meant for continuous waveform mode.

        In continuous waveform mode the output is generated by the AWG, repeating a
        waveform from memory indefinitely, without involving the Q1 sequence
        processor. Thus, the program is reduced to :data:`CW_PROGRAM`, as generated by
        :meth:`cw`.
        """
        return self.program == CW_PROGRAM

    @property
    def is_empty(self) -> bool:
        return len(self.program.elements) == 0

    @property
    def integration_lengths(self) -> dict[MeasureId, int | None]:
        """Determine the integration lengths fixed by weights.

        Returns ``None`` for those acquisitions which are non-weighted, since the length
        is determined by a runtime configuration.

        For those, cf.
        https://docs.qblox.com/en/main/api_reference/sequencer.html#Sequencer.integration_length_acq
        """

        # all weights share the same length
        length = next((len(w.data) for w in self.weights.values()), None)
        return {acq: length for acq in self.acquisitions}


def _effective_channels(ch: ChannelId, seq: Iterable[PulseLike]) -> set[ChannelId]:
    """Identify effective channels related to a subsequence.

    The channel is the declared one, unless in presence of :class:`Readout` operations.
    In which case the assumed *acquisition* channel is supplemented with a *probe* one.
    """
    return (
        {ch}
        if not any(isinstance(e, Readout) for e in seq)
        else {ch, f"{'/'.join(ch.split('/')[:-1])}/probe"}
    )


def _check_no_offset_sweep_on_awg_offset_pulse_channel(
    sequence: PulseSequence, sweepers: list[ParallelSweepers]
) -> None:
    """Reject offset sweeps on channels carrying rectangular pulses realized as offsets.

    The implementation of offset-based rectangular pulses assumes a zero baseline, and
    sweeping the offset would violate this assumption.
    """
    duration_swept = swept_pulses(sweepers, {Parameter.duration})
    swept_offset_channels = {
        ch
        for parsweep in sweepers
        for sweeper in parsweep
        if sweeper.parameter is Parameter.offset and sweeper.channels
        for ch in sweeper.channels
    }
    if swept_offset_channels and any(
        is_offset_rectangular(pulse, duration_swept.get(pulse.id))
        for ch, pulse in sequence
        if _effective_channels(ch, [pulse]) & swept_offset_channels
    ):
        raise ValueError(
            "Cannot sweep the offset of channel(s) "
            f"{', '.join(sorted(swept_offset_channels))!r} while playing a rectangular pulse on "
            "it."
        )


def _check_no_pulses_on_twpas(
    sequence: PulseSequence, twpas: Collection[ChannelId]
) -> None:
    """Reject sequences playing on TWPA channels.

    TWPA pumps only generate a continuous tone, possibly swept, thus any pulse on their
    channels would be ignored.
    """
    played = sorted(str(ch) for ch in set(sequence.channels) & set(twpas))
    if len(played) > 0:
        raise ValueError(
            f"Pulses can not be played on TWPA channels, but found on {', '.join(played)}."
        )


def _check_no_acquisition_duration_sweep(
    sequence: PulseSequence, sweepers: list[ParallelSweepers]
) -> None:
    """Reject duration sweeps of acquisitions, which would be silently ignored.

    These include readouts, and the probes nested in them.
    """
    swept = swept_pulses(sweepers, {Parameter.duration}).keys()
    if any(
        (isinstance(p, Acquisition) and p.id in swept)
        or (isinstance(p, Readout) and {p.id, p.probe.id} & swept)
        for _, p in sequence
    ):
        raise NotImplementedError("Acquisition and readout durations can not be swept.")


def _check_no_readout_during_acquisition(
    sequence: PulseSequence, sweepers: list[ParallelSweepers]
) -> None:
    """Reject measurements starting during the previous acquisition on the same channel.

    An acquisition lasts up to one time of flight after its readout, and the phase reset
    of a following readout would rotate the signal still being acquired.

    Swept delays always count at their shortest value, even if swept together.
    """
    swept = swept_pulses(sweepers, {Parameter.duration})
    for ch, pulses in sequence.by_channel.items():
        remaining = 0
        for p in pulses:
            if isinstance(p, (Readout, Acquisition)):
                if remaining > 0:
                    raise ValueError(
                        f"On {ch}, a new {p.kind} starts {remaining:g} ns before the end of "
                        "the previous acquisition. Add a delay in between."
                    )
                remaining = (
                    p.time_of_flight + p.acquisition.duration - p.duration
                    if isinstance(p, Readout)
                    else 0
                )
            elif p.id in swept:
                remaining -= min(np.arange(*swept[p.id].irange))
            elif not isinstance(p, Align):
                remaining -= p.duration


def max_time_of_flight(sequence: PulseSequence) -> float:
    return max(
        (p.time_of_flight for _, p in sequence if isinstance(p, Readout)), default=0
    )


def compile(
    sequence: PulseSequence,
    sweepers: list[ParallelSweepers],
    options: ExecutionParameters,
    sampling_rate: float,
    merged_vzs: bool,
    twpas: Mapping[ChannelId, float] = {},
    kernels: Mapping[ChannelId, npt.NDArray] = {},
) -> dict[ChannelId, Q1Sequence]:
    """Compile the sequence for each channel.

    ``twpas`` maps the channels pumping TWPAs to the AWG offset applying the remainder
    of their power (cf.
    :func:`~qibolab._core.instruments.qblox.twpa.twpa_attenuation_and_offset`), which
    scales their swept offsets.

    ``kernels`` maps acquisition channels to their integration kernels, used to weight
    their acquisitions.
    """
    _check_no_acquisition_duration_sweep(sequence, sweepers)
    _check_no_readout_during_acquisition(sequence, sweepers)
    _check_no_offset_sweep_on_awg_offset_pulse_channel(sequence, sweepers)
    _check_no_pulses_on_twpas(sequence, twpas)
    # include the acquisitions, lasting up to one time of flight after their readouts
    duration = sequence.duration + max_time_of_flight(sequence)
    sweeper_channels = {ch: [] for ch in swept_channels(sweepers)}
    return {
        ch: Q1Sequence.from_pulses(
            seq,
            sweepers,
            options,
            sampling_rate,
            _effective_channels(ch, seq),
            duration,
            merged_vzs,
            kernels.get(ch),
        )
        for ch, seq in (sweeper_channels | sequence.by_channel).items()
        if ch not in twpas
    } | {
        ch: (
            Q1Sequence.cw()
            if ch not in sweeper_channels
            else Q1Sequence.from_twpa(
                options,
                sweepers,
                sampling_rate,
                ch,
                duration,
                offset=twpas[ch],
            )
        )
        for ch in twpas
    }


def _integration_length(sequence: Iterable[PulseLike]) -> int | None:
    lengths = {
        int(p.acquisition.duration if isinstance(p, Readout) else p.duration)
        for p in sequence
        if isinstance(p, (Readout, Acquisition))
    }
    if len(lengths) > 1:
        raise NotImplementedError(
            "Cannot acquire different lengths using the same sequencer."
        )
    return next(iter(lengths), None)
