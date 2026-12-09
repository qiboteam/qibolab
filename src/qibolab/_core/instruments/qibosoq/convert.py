"""Convert helper functions for qibosoq driver."""

from dataclasses import asdict
from functools import singledispatch
from typing import Any

import numpy as np
import qibosoq.components.base as rfsoc
import qibosoq.components.pulses as rfsoc_pulses
from scipy.constants import mega, micro, nano

from qibolab._core.components.channels import (
    AcquisitionChannel,
    Channel,
    DcChannel,
    IqChannel,
)
from qibolab._core.components.configs import Config, OscillatorConfig
from qibolab._core.identifier import ChannelId
from qibolab._core.pulses.envelope import (
    Custom,
    Drag,
    Envelope,
    Exponential,
    Gaussian,
    Rectangular,
)
from qibolab._core.pulses.pulse import (
    Acquisition,
    Align,
    Delay,
    Pulse,
    PulseId,
    PulseLike,
    Readout,
    VirtualZ,
)
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper


def replace_pulse_shape(
    rfsoc_pulse: rfsoc_pulses.Pulse, envelope: Envelope, samples: int
) -> rfsoc_pulses.Pulse:
    """Set pulse shape parameters in rfsoc_pulses pulse object."""
    if isinstance(envelope, Rectangular):
        return rfsoc_pulses.Rectangular(**asdict(rfsoc_pulse))
    if isinstance(envelope, Gaussian):
        return rfsoc_pulses.Gaussian(
            **asdict(rfsoc_pulse), rel_sigma=1 / envelope.rel_sigma
        )
    if isinstance(envelope, Drag):
        return rfsoc_pulses.Drag(
            **asdict(rfsoc_pulse), rel_sigma=1 / envelope.rel_sigma, beta=envelope.beta
        )
    if isinstance(envelope, Exponential):
        return rfsoc_pulses.FluxExponential(
            **asdict(rfsoc_pulse),
            tau=envelope.tau,
            upsilon=envelope.upsilon,
            weight=envelope.g,
        )

    if isinstance(envelope, Custom):
        # already sampled, qibosoq resamples it to the DAC rate
        samples = len(envelope.i_)
    return rfsoc_pulses.Arbitrary(
        **asdict(rfsoc_pulse),
        i_values=envelope.i(samples).tolist(),
        q_values=envelope.q(samples).tolist(),
    )


def get_lo_frequency(ch: Channel, configs: dict[str, Config]) -> float:
    """Return LO frequency from channel, if applicable."""
    if isinstance(ch, IqChannel) and ch.lo is not None:
        conf = configs[ch.lo]
        if isinstance(conf, OscillatorConfig):
            return conf.frequency
    return 0


def convert_units_sweeper(
    sweeper: Sweeper,
    channels: dict[ChannelId, Channel],
    configs: dict[str, Config],
) -> Sweeper:
    """Convert units for `qibosoq.abstract.Sweeper` considering also LOs."""

    values = np.asarray(sweeper.values, dtype=float)
    if sweeper.parameter is Parameter.frequency:
        assert sweeper.channels is not None
        lo_frequency = get_lo_frequency(channels[sweeper.channels[0]], configs)
        values = (values - lo_frequency) / mega

    elif sweeper.parameter in (Parameter.phase, Parameter.relative_phase):
        values = np.degrees(values)

    # durations are kept in ns, delay sweeps are converted with the sequence timing
    return Sweeper(
        parameter=sweeper.parameter,
        values=values,
        pulses=sweeper.pulses,
        channels=sweeper.channels,
    )


def order_pulse_sequence(
    sequence: PulseSequence,
) -> tuple[list[tuple[ChannelId, PulseLike, float]], dict[PulseId, list[PulseId]]]:
    """Order pulse sequence by execution time."""

    channel_time: dict[str, float] = {}
    channel_order = {ch: i for i, ch in enumerate(sequence.by_channel.keys())}
    result = []

    delay_equivalence = {}

    for ch, subseq in sequence.by_channel.items():
        channel_time[ch] = 0
        delays_before_pulse = []
        for idx, pulse in enumerate(subseq):
            if isinstance(pulse, Delay):
                start = channel_time[ch]
                channel_time[ch] = stop = start + pulse.duration
                delays_before_pulse.append(pulse.id)

            elif isinstance(pulse, Align):
                start = channel_time[ch]
                stop = max(channel_time.values())
                for c in channel_time:
                    channel_time[c] = stop
                delays_before_pulse.append(pulse.id)

            elif isinstance(pulse, VirtualZ):
                # kept for its phase, but not sent to qibosoq: the delays before it
                # belong to the next played pulse
                start = stop = channel_time[ch]
                result.append((ch, pulse, start, stop, idx))

            else:
                start = channel_time[ch]
                channel_time[ch] = stop = start + pulse.duration
                result.append((ch, pulse, start, stop, idx))
                if len(delays_before_pulse) > 0:
                    delay_equivalence[pulse.id] = delays_before_pulse
                delays_before_pulse = []

    def sort_key(x):
        """Sort pulse first by time and then by type (delays/align later)."""
        ch, _, start, stop, idx = x
        return (start, stop, idx, channel_order[ch])

    result.sort(key=sort_key)

    rt_result = []
    rst = 0  # relative start time
    last_start = 0
    for ch, pulse, start, stop, _ in result:
        rst = start - last_start
        rt_result.append((ch, pulse, rst))
        last_start = start

    return rt_result, delay_equivalence


def sent_sequence(
    sequence: PulseSequence,
) -> list[tuple[ChannelId, PulseLike, float, float]]:
    """Elements sent to qibosoq, with their relative start (ns) and virtual phase.

    VirtualZ are not sent: their phase is added to the following pulses of the
    channel, and their relative start is carried to the next element.
    """
    elements = []
    ch_vz_phases: dict[ChannelId, float] = {}
    # start of a dropped VirtualZ, relative to the previous element
    skipped = 0.0
    for ch, pulse, rst in order_pulse_sequence(sequence)[0]:
        ch_vz_phases.setdefault(ch, 0.0)
        rst += skipped
        if isinstance(pulse, VirtualZ):
            ch_vz_phases[ch] += pulse.phase
            skipped = rst
            continue
        skipped = 0.0
        elements.append((ch, pulse, rst, ch_vz_phases[ch]))
    return elements


def duration_sweep_starts(
    parsweep: list[Sweeper], sequence: PulseSequence
) -> dict[int, tuple[float, float]] | None:
    """Relative starts (ns) of the sent elements moved by a sweep of durations.

    The swept durations are of delays or pulses (not readouts). qibosoq sweeps
    the relative start of an element linearly, so the sweep is convertible only
    if, at every point, the order of the elements is unchanged and the relative
    starts are the linear interpolation of the first and last point. Returns the
    first and last relative start of each moved element (by index in the sent
    sequence), or None if the sweep is not convertible. A sweep of delays must
    move an element, the duration of a pulse may move none.
    """
    delays = [s for s in parsweep if s.parameter is Parameter.duration]
    if not delays or any(
        s.pulses is None or not all(isinstance(p, (Delay, Pulse)) for p in s.pulses)
        for s in delays
    ):
        return None
    only_delays = all(isinstance(p, Delay) for s in delays for p in s.pulses or [])

    def timing(values):
        durations = {p.id: v for s, v in zip(delays, values) for p in s.pulses}
        swept = PulseSequence(
            (ch, p.model_copy(update={"duration": durations[p.id]}))
            if p.id in durations
            else (ch, p)
            for ch, p in sequence
        )
        elements = sent_sequence(swept)
        return [p.id for _, p, _, _ in elements], np.array([e[2] for e in elements])

    points = list(zip(*(s.values for s in delays)))
    ids, first = timing(points[0])
    last_ids, last = timing(points[-1])
    if ids != last_ids:
        return None
    for i, values in enumerate(points[1:-1], start=1):
        point_ids, starts = timing(values)
        expected = first + (last - first) * i / (len(points) - 1)
        if point_ids != ids or not np.allclose(starts, expected):
            return None
    moved = np.flatnonzero(~np.isclose(first, last))
    if len(moved) == 0 and only_delays:
        return None
    return {int(idx): (float(first[idx]), float(last[idx])) for idx in moved}


def simplify_delays(
    timed_sequence: list[tuple[ChannelId, PulseLike, float]],
) -> tuple[list[tuple[ChannelId, PulseLike, float]], dict[PulseId, list[PulseId]]]:
    """Merge consecutive delays at the same start time by subtracting the minimum delay."""
    compressed = []
    delay_equivalence = {}
    last_id = None

    last_delay = 0
    for ch, pulse, t in timed_sequence:
        if not isinstance(pulse, Delay):
            compressed.append((ch, pulse, t))
            last_delay = 0
            last_id = None
        elif pulse.duration <= last_delay:
            if last_id is None:
                delay_equivalence[pulse.id] = [pulse.id]
                last_id = pulse.id
            else:
                delay_equivalence[last_id].append(pulse.id)
        elif pulse.duration > last_delay:
            new_duration = pulse.duration - last_delay
            last_delay = pulse.duration
            pulse = Delay(duration=new_duration, id_=pulse.id)
            compressed.append((ch, pulse, t))

            if last_id is None:
                delay_equivalence[pulse.id] = [pulse.id]
                last_id = pulse.id
            else:
                delay_equivalence[last_id].append(pulse.id)
    return compressed, delay_equivalence


def get_index(sequence: list[PulseLike], pulse: PulseLike) -> int:
    """Get pulse index from a sequence."""
    for idx, p in enumerate(sequence):
        if p.id == pulse.id:
            return idx
    raise RuntimeError("Pulse not in sequence.")


@singledispatch
def convert(*args) -> Any:
    """Convert from qibolab obj to qibosoq obj, overloaded."""
    raise ValueError(f"Convert function received bad parameters ({type(args[0])}).")


@convert.register
def _(
    sequence: PulseSequence,
    sampling_rate: float,
    channels: dict[ChannelId, Channel],
    configs: dict[str, Config],
) -> list[dict]:
    """Convert PulseSequence to list of rfosc pulses with relative time."""

    list_sequence = []
    for ch, pulse, rst, vz_phase in sent_sequence(sequence):
        pulse = convert(
            pulse,
            rst * nano / micro,
            ch,
            channels,
            sampling_rate,
            configs,
            vz_phase,
        )
        pulse_dict = asdict(pulse)
        list_sequence.append(pulse_dict)

    return list_sequence


@convert.register
def _(
    pulse: PulseLike,
    start_delay: float,
    ch_id: ChannelId,
    channels: dict[ChannelId, Channel],
    sampling_rate: float,
    configs: dict[str, Config],
    ch_vz_phase: float,
) -> rfsoc_pulses.Element:
    """Convert `qibolab.pulses.pulse` to `qibosoq.abstract.Pulse`."""

    ch = channels[ch_id]
    lo_frequency = get_lo_frequency(ch, configs)

    adc = 0  # Assign adc 0 to ensure frequency matching
    dac = int(ch.path)
    if isinstance(pulse, Acquisition):
        assert isinstance(ch, AcquisitionChannel)
        probe_id = ch.probe
        assert probe_id is not None
        # the acquisition has no frequency: demodulate at the probe frequency,
        # matched to the DAC that plays the probe
        probe_ch = channels[probe_id]
        lo_frequency = get_lo_frequency(probe_ch, configs)
        freq = (configs[probe_id].frequency - lo_frequency) / mega
        return rfsoc_pulses.Measurement(
            type="readout",
            frequency=freq,
            start_delay=start_delay,
            duration=pulse.duration * nano / micro,
            dac=int(probe_ch.path),
            adc=int(ch.path),
        )
    if isinstance(pulse, Readout):
        assert isinstance(ch, AcquisitionChannel)
        probe_id = ch.probe
        assert probe_id is not None
        adc = int(ch.path)
        # the probe is played on its own DAC, not on the ADC index
        dac = int(channels[probe_id].path)
        ptype = "readout"
        lo_frequency = get_lo_frequency(channels[probe_id], configs)
        freq = (configs[probe_id].frequency - lo_frequency) / mega
        amp = pulse.probe.amplitude
        rel_ph = pulse.probe.relative_phase + ch_vz_phase
        envelope = pulse.probe.envelope
    else:
        assert not isinstance(pulse, VirtualZ), (
            "VirtualZ pulse is not convertible to qibosoq.pulse (should not reach this line)"
        )
        assert not isinstance(pulse, Delay), (
            "Delay pulse is currently not convertible to qibosoq.pulse (should not reach this line)"
        )
        assert not isinstance(pulse, Align), (
            "Align pulse is currently not convertible to qibosoq.pulse (should not reach this line)"
        )

        amp = pulse.amplitude
        rel_ph = pulse.relative_phase + ch_vz_phase
        envelope = pulse.envelope
        freq = getattr(configs[ch_id], "frequency", 0)
        ptype = "drive" if freq != 0 else "flux"
        if freq != 0:
            freq = (freq - lo_frequency) / mega

    rfsoc_pulse = rfsoc_pulses.Pulse(
        frequency=freq,
        amplitude=amp,
        relative_phase=np.degrees(rel_ph),
        start_delay=start_delay,
        duration=pulse.duration * nano / micro,
        dac=dac,  # Add DAC in any case, for frequency matching
        adc=adc,
        name=str(pulse.id),
        type=ptype,
    )
    num_samples = int(sampling_rate * pulse.duration)
    return replace_pulse_shape(rfsoc_pulse, envelope, num_samples)


@convert.register
def _(par: Parameter) -> rfsoc.Parameter:
    """Convert a qibolab sweeper.Parameter into a qibosoq.Parameter."""
    return getattr(rfsoc.Parameter, par.name.upper())


@convert.register
def _(
    sweeperlist: list,  # Should be ParallelSweepers, but functools encounters an error
    sequence: PulseSequence,
    channels: dict[ChannelId, Channel],
) -> rfsoc.Sweeper:
    """Convert `qibolab.sweeper.Sweeper` to `qibosoq.abstract.Sweeper`.

    Note that any unit conversion is not done in this function (to avoid
    to do it multiple times). Conversion will be done in
    `convert_units_sweeper`, except for delays: their swept values are the
    relative starts of the moved elements, computed here from the sequence.
    """

    ordered_sequence = [(ch, pulse) for ch, pulse, _, _ in sent_sequence(sequence)]
    pulse_sequence = [pulse for _, pulse in ordered_sequence]
    # a sweeper can act on several sequences, only this one is converted
    pulse_ids = {pulse.id for pulse in pulse_sequence}

    parameters = []
    starts = []
    stops = []
    indexes = []
    expts = 0
    delay_starts = None
    for sweeper in sweeperlist:
        # qibosoq sweeps linearly, reaching the last value
        start, stop = sweeper.values[0], sweeper.values[-1]
        expts = len(sweeper.values)
        if sweeper.parameter is Parameter.offset:
            assert sweeper.channels is not None
            for ch_id in sweeper.channels:
                parameters.append(rfsoc.Parameter.BIAS)
                qubit_idx = 0
                for channel in channels.values():
                    if isinstance(channel, DcChannel):
                        if channel == channels[ch_id]:
                            indexes.append(qubit_idx)
                        else:
                            qubit_idx += 1
                starts.append(start)
                stops.append(stop)

            if max(np.abs(starts), default=0) > 1 or max(np.abs(stops), default=0) > 1:
                raise ValueError(
                    "Sweeper amplitude is set to reach values higher than 1"
                )

        elif sweeper.parameter is Parameter.frequency:
            assert sweeper.channels is not None
            for ch_id in sweeper.channels:
                # the readouts of a probe are on its acquisition channels
                probed = {
                    acq_id
                    for acq_id, acq in channels.items()
                    if isinstance(acq, AcquisitionChannel) and acq.probe == ch_id
                }
                for idx, (ch, pulse) in enumerate(ordered_sequence):
                    if ch == ch_id or (ch in probed and isinstance(pulse, Readout)):
                        parameters.append(rfsoc.Parameter.FREQUENCY)
                        indexes.append(idx)
                        starts.append(start)
                        stops.append(stop)

        elif sweeper.parameter is Parameter.amplitude:
            assert sweeper.pulses is not None
            for pulse in sweeper.pulses:
                if pulse.id not in pulse_ids:
                    continue
                parameters.append(rfsoc.Parameter.AMPLITUDE)
                indexes.append(get_index(pulse_sequence, pulse))
                starts.append(start)
                stops.append(stop)

            if max(np.abs(starts), default=0) > 1 or max(np.abs(stops), default=0) > 1:
                raise ValueError(
                    "Sweeper amplitude is set to reach values higher than 1"
                )

        elif sweeper.parameter in (Parameter.phase, Parameter.relative_phase):
            assert sweeper.pulses is not None
            for pulse in sweeper.pulses:
                if pulse.id not in pulse_ids:
                    continue
                parameters.append(rfsoc.Parameter.RELATIVE_PHASE)
                indexes.append(get_index(pulse_sequence, pulse))
                starts.append(start)
                stops.append(stop)

        elif sweeper.parameter is Parameter.duration:
            if delay_starts is not None:
                continue  # parallel durations are converted together
            delay_starts = duration_sweep_starts(sweeperlist, sequence)
            if delay_starts is None:
                raise RuntimeError(
                    "Only duration sweepers moving the next elements linearly are "
                    "convertible."
                )
            for duration in sweeperlist:
                if duration.parameter is not Parameter.duration:
                    continue
                for pulse in duration.pulses:
                    if isinstance(pulse, Pulse) and pulse.id in pulse_ids:
                        parameters.append(rfsoc.Parameter.DURATION)
                        indexes.append(get_index(pulse_sequence, pulse))
                        starts.append(duration.values[0] * nano / micro)
                        stops.append(duration.values[-1] * nano / micro)
            # the swept value is the start of the moved element, from the previous one
            for idx, (first, last) in delay_starts.items():
                parameters.append(rfsoc.Parameter.DELAY)
                indexes.append(idx)
                starts.append(first * nano / micro)
                stops.append(last * nano / micro)
        else:
            raise RuntimeError(
                f"In the sweeper conversion function, sweeper of type {type(sweeper)} is not convertible."
            )

    return rfsoc.Sweeper(
        parameters=parameters,
        indexes=indexes,
        starts=np.asarray(starts),
        stops=np.asarray(stops),
        expts=expts,
    )
