from collections.abc import Callable, Container, Iterable
from enum import Enum, auto
from itertools import groupby, pairwise

import numpy as np

from qibolab._core.identifier import ChannelId
from qibolab._core.instruments.qblox.q1asm.ast_ import (
    Add,
    Instruction,
    Register,
    SetAwgGain,
    SetAwgOffs,
    SetFreq,
    Value,
)
from qibolab._core.instruments.qblox.sequence.asm import Registers
from qibolab._core.pulses import Pulse, PulseId, PulseLike, Readout, Rectangular
from qibolab._core.serialize import Model
from qibolab._core.sweeper import ParallelSweepers, Parameter, Range, Sweeper

from ..limits import MIN_WAIT
from .asm import MAX_PARAM, _validate_sweeper_value, convert

__all__ = ["is_offset_rectangular", "offset_readout_schedule"]

MIN_GAP = 4
"""Minimum separation [ns] between consecutive real-time instructions."""


def offset_readout_schedule(readout: Readout) -> tuple[int, int, int] | None:
    """Timing of a readout whose rectangular probe is synthesized through offsets.

    Times are in ns from the probe start, and they are returned as ``(probe_end,
    acquisition_start, end)``, where the acquisition starts after the time of flight,
    and the readout ends with the acquisition.

    ``None`` is returned if the probe has to be played from waveform memory instead:
    when it is not rectangular, it is shorter than 8 ns, it lasts longer than the whole
    readout (it would keep playing past the end of the event), or two distinct events
    are closer than :data:`MIN_GAP`, which the real-time instructions cannot resolve.

    .. note::

        A probe is allowed to last longer than its readout, i.e. than the time of flight
        plus the acquisition. The readout is scheduled on the acquisition channel, while
        the probe plays on its own channel, so the probe keeps playing past the end of
        the event, overlapping with whatever follows, which is not blocked. This is
        deliberate, though possibly unexpected.

        Such a probe is not synthesized through offsets. An offset persists until it is
        reset, and the reset requires its own real-time instructions, which would fall
        after the end of the readout block: they should be interleaved with whatever
        follows on the same sequencer, possibly clashing with its instructions, while
        extending the block would delay the following operations. A waveform instead
        stops on its own, so the probe is played from waveform memory, and its duration
        is subject to the waveform memory limit.
    """
    probe = readout.probe
    if not isinstance(probe.envelope, Rectangular) or probe.duration < 8:
        return None
    probe_end = round(probe.duration)
    start = round(readout.time_of_flight)
    end = start + round(readout.acquisition.duration)
    if start < 0 or probe_end > end:
        return None
    times = sorted({0, start, probe_end, end})
    if any(b - a < MIN_GAP for a, b in pairwise(times)):
        return None
    return probe_end, start, end


def is_offset_rectangular(
    pulse: PulseLike, duration_sweep: Sweeper | None = None
) -> bool:
    """Decides whether the pulse is compiled through AWG offsets instead of waveforms.

    To conserve waveform memory, rectangular pulses of at least 8 ns use
    ``set_awg_offs`` instead of a waveform expressed as an array of floats. Shorter
    pulses cannot use this optimization because the ``upd_param`` instruction takes 4 ns
    and the ``wait`` at least 4 ns in the Q1 core.

    A duration sweep is the only parameter that can change the offset-vs-waveform
    decision, since it affects the 8 ns threshold.
    """
    if isinstance(pulse, Readout):
        # the probe duration is not swept independently of the readout, and the
        # timing of the offsets relative to the acquisition is fixed at compile time
        return duration_sweep is None and offset_readout_schedule(pulse) is not None
    if not (isinstance(pulse, Pulse) and isinstance(pulse.envelope, Rectangular)):
        return False
    if duration_sweep is not None:
        assert (
            duration_sweep.parameter is Parameter.duration
            and duration_sweep.values is not None
        )
        return bool(np.all(duration_sweep.values >= 8))
    return pulse.duration >= 8


class ParamRole(Enum):
    """Parameter role in sweep.

    Discriminate the various register roles. Particularly, in the pulse
    duration sweeps.
    """

    FREQUENCY = auto(), Parameter.frequency
    "Channel frequency."
    OFFSET = auto(), Parameter.offset
    "Channel offset."
    AMPLITUDE = auto(), Parameter.amplitude
    "Pulse amplitude."
    RELATIVE_PHASE = auto(), Parameter.relative_phase
    "Pulse relative phase."
    PHASE = auto(), Parameter.phase
    "Virtual Z phase."
    DURATION = auto(), Parameter.duration
    "Pulse duration."
    PULSE_I = auto(), Parameter.duration
    "Pulse I component."
    PULSE_Q = auto(), Parameter.duration
    "Pulse Q component."

    @classmethod
    def from_sweeper(cls, sweep: Sweeper) -> "ParamRole":
        for var in cls:
            if sweep.parameter is var.kind:
                return var
        raise ValueError("Sweeper parameter kind does not correspond to any role.")

    @classmethod
    def single_register(cls, sweep: Sweeper) -> bool:
        """Whether the sweeper can be served by a single value register.

        Most sweepers require only one register. The primary exception is a duration
        sweep over pulses played from waveform memory. These compile into ``play <I>,
        <Q>, 4`` followed by ``wait <duration - 4>``, requiring three registers (the wait
        duration and the `<I>` and `<Q>` waveform indices).

        Duration sweeps remain single-register if they do not play waveforms, such as
        standalone wait instructions or square pulses executed via offsets
        (``set_awg_offs``).
        """
        # non-duration parameters always map to a single register
        return sweep.parameter is not Parameter.duration or (
            sweep.pulses is not None
            # non-unique as soon as at least one target is a *played* pulse, i.e. a
            # Pulse that is not realized through offsets
            and not any(
                isinstance(p, Pulse) and not is_offset_rectangular(p, sweep)
                for p in sweep.pulses
            )
        )

    @property
    def kind(self):
        return self.value[1]


class Param(Model):
    reg: Register
    """Register used for the parameter value."""
    start: int
    """Initial value."""
    step: int
    """Increment."""
    role: ParamRole
    """The parameter type."""
    pulse: PulseId | None
    """The target pulse (if the sweeper targets pulses)."""
    channel: ChannelId | None
    """The target channel (if the sweeper targets channels)."""
    loop: int | None = None
    """The loop which is associated to."""

    @property
    def description(self) -> str:
        """Textual description, used in some accompanying comments."""
        return (
            "sweeper ("
            + (f"loop: {self.loop}, " if self.loop is not None else "")
            + (f"pulse: 0x{self.pulse.hex[:5]}, " if self.pulse is not None else "")
            + f"role: {self.role.kind.name}.{self.role.name}"
            + ")"
        )

    @classmethod
    def from_range(
        cls,
        irange: Range,
        kind: Parameter,
        role: ParamRole,
        pulse: PulseLike | None,
        channel: ChannelId | None,
    ) -> "Param":
        """Create a Param from a sweep range with validation.

        Validates the entire range (start, stop, step) before converting.
        """
        start_, stop, step = irange
        shift = _duration_shift(role, pulse)
        start = start_ - shift
        # Validate all points in the range
        for value in (start, stop, step):
            _validate_sweeper_value(value, kind)
        if role is ParamRole.DURATION:
            waits = np.arange(start_, stop, step) - shift
            if np.any((0 < waits) & (waits < MIN_WAIT)):
                raise ValueError(
                    f"Swept waits between 0 and {MIN_WAIT} ns cannot be realized."
                )
        return cls(
            reg=Register(number=0),
            start=int(convert(start, kind)),
            step=int(convert(step, kind)),
            pulse=pulse.id if pulse is not None else None,
            channel=channel,
            role=role,
        )


class LoopParams(Model):
    """Parameters involved in a single loop level."""

    channel: list[Param]
    pulse: list[Param]

    @property
    def all(self):
        return self.channel + self.pulse


IndexedParams = dict[int, LoopParams]
"""Sweep parameters, organized by loop.

Keys are going to be loop counters.
"""


def _channels_pulses(
    pars: Iterable[Param],
) -> LoopParams:
    channels = []
    pulses = []
    for p in pars:
        (channels if p.channel is not None else pulses).append(p)
    return LoopParams(channel=channels, pulse=pulses)


def params_reshape(params: list[Param]) -> IndexedParams:
    """Split parameters related to channels and pulses.

    Moreover, it reorganize them by loop, to group the updates.
    """
    return {
        key: _channels_pulses(pars)
        for key, pars in groupby(params, key=lambda p: p.loop)
        if key is not None
    }


def _pulse_duration(sweep: Sweeper) -> list[tuple[Range, "ParamRole"]]:
    """Reserve 3 registers for a pulse duration sweeper."""
    return [
        ((0, 2 * len(sweep), 2), ParamRole.PULSE_I),
        ((1, 2 * len(sweep) + 1, 2), ParamRole.PULSE_Q),
        (sweep.irange, ParamRole.DURATION),
    ]


def _registers(sweep: Sweeper) -> list[tuple[Range, ParamRole]]:
    """Reserve registers for sweeping."""
    return (
        [(sweep.irange, ParamRole.from_sweeper(sweep))]
        if ParamRole.single_register(sweep)
        else _pulse_duration(sweep)
    )


def _duration_shift(role: ParamRole, pulse: PulseLike | None) -> int:
    """Shift of the register values for a swept pulse duration.

    Pulses are generated either as a waveform or as an offset (for most rectangular
    pulses). If their duration is swept, both cases consist of a 4 ns latch instruction
    (either ``upd_param`` or ``play``) followed by a wait instruction:

    - Rectangular pulses with duration >= 8 ns (via ``_process_rectangular``):
        upd_param 4
        wait <duration>

    - Any other pulse (via ``_play_duration_swept``):
        play <I>, <Q>, 4
        wait <duration>

    Any other duration sweeper requires no duration shift.
    """
    return 4 if role is ParamRole.DURATION and isinstance(pulse, Pulse) else 0


def _unravel_sweeps(
    sweepers: list[ParallelSweepers],
    pulses: Container[PulseId],
    channels: Container[ChannelId],
) -> Iterable[tuple[int, Param]]:
    """Turn sweepers into ranges, selecting this sequencer's targets once per sweep."""
    return (
        (
            j,
            Param.from_range(
                irange,
                sweep.parameter,
                role,
                pulse,
                channel,
            ),
        )
        # the first sweeper should be the outermost, thus reverse them during the
        # enumeration
        for j, parsweep in enumerate(sweepers[::-1])
        for sweep in parsweep
        for targets in [
            [(p, None) for p in sweep.pulses if p.id in pulses]
            if sweep.pulses is not None
            else [(None, ch) for ch in (sweep.channels or []) if ch in channels]
        ]
        for irange, role in _registers(sweep)
        for pulse, channel in targets
    )


def params(
    sweepers: list[ParallelSweepers],
    allocated: int,
    pulses: Container[PulseId],
    channels: Container[ChannelId],
) -> list[Param]:
    """Initialize parameters' registers.

    `allocated` is the number of already allocated registers for loop counters, as
    initialized by :func:`loops`.

    Targets outside `pulses` and `channels` are excluded before constructing their
    parameters, and registers are allocated just for the retained ones. Since each
    sequencer runs its own program, this spares the registers of parameters belonging
    to other sequencers.
    """
    return [
        p.model_copy(update={"reg": Register(number=i + allocated + 1), "loop": j})
        for i, (j, p) in enumerate(_unravel_sweeps(sweepers, pulses, channels))
    ]


class _Update(Model):
    update: Callable[[Value], Instruction] | None
    reset: Callable[[Value], Instruction] | None


def _set_offset(value: Value) -> SetAwgOffs:
    r"""Set the offset on the first path only.

    As for the static offsets, and the rectangular pulses synthesized through offsets.
    Setting it on both paths would instead result, on IQ channels, in a tone of
    amplitude :math:`\sqrt{2}` times the offset, after modulation.

    The second path is zeroed with an operand of the same kind, as required by
    ``set_awg_offs``.
    """
    zero = Registers.zero.value if isinstance(value, Register) else 0
    return SetAwgOffs(value_0=value, value_1=zero)


_SWEEP_UPDATE: dict[Parameter, _Update] = {
    Parameter.frequency: _Update(update=lambda v: SetFreq(value=v), reset=None),
    Parameter.offset: _Update(update=_set_offset, reset=None),
    Parameter.amplitude: _Update(
        update=lambda v: SetAwgGain(value_0=v, value_1=v),
        reset=lambda _: SetAwgGain(
            value_0=MAX_PARAM[Parameter.amplitude],
            value_1=MAX_PARAM[Parameter.amplitude],
        ),
    ),
    Parameter.relative_phase: _Update(
        update=lambda v: Add(
            a=Registers.phase_delta.value, b=v, destination=Registers.phase_delta.value
        ),
        reset=None,
    ),
    # The phase is handled in _process_virtualz, where the relative phase is added to
    # the accumulated phase delta
    Parameter.phase: _Update(update=None, reset=None),
    Parameter.duration: _Update(update=None, reset=None),
}


def update_instructions(
    role: ParamRole, value: Value, reset: bool = False
) -> list[Instruction]:
    wrapper = _SWEEP_UPDATE[role.kind]
    up = wrapper.update if not reset else wrapper.reset
    instr = [up(value)] if up is not None else []
    return instr


def reset_instructions(role: ParamRole, value: Value) -> list[Instruction]:
    return update_instructions(role, value, reset=True)


ParameterizedPulse = tuple[PulseLike, set[Param]]
SweepSequence = list[ParameterizedPulse]


def sweep_sequence(sequence: Iterable[PulseLike], params: list[Param]) -> SweepSequence:
    """Wrap swept pulses with updates markers."""
    parsbyid = {
        p: {pair[1] for pair in pairs}
        for p, pairs in groupby(
            sorted(
                ((p.pulse, p) for p in params if p.pulse is not None),
                key=lambda pair: pair[0],
            ),
            key=lambda pair: pair[0],
        )
    }
    return [(e, parsbyid.get(e.id, set())) for e in sequence]
