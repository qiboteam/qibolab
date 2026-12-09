"""QICK-Qibosoq interface."""

import re
from collections import defaultdict
from dataclasses import asdict
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import qibosoq.components.base as rfsoc
from pydantic import Field, PrivateAttr
from qibo.config import log
from qibosoq import client
from qibosoq.firmware import Firmware
from scipy.constants import giga, mega, micro, nano

from qibolab._core.components.channels import (
    AcquisitionChannel,
    Channel,
    DcChannel,
    IqChannel,
)
from qibolab._core.components.configs import AcquisitionConfig, Config, DcConfig
from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.identifier import ChannelId, Result
from qibolab._core.instruments.abstract import Controller
from qibolab._core.pulses import Pulse, Readout, Rectangular
from qibolab._core.pulses.pulse import Acquisition, PulseId
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import ParallelSweepers, Parameter, Sweeper

from .convert import (
    convert,
    convert_units_sweeper,
    duration_sweep_starts,
    sent_sequence,
)

__all__ = ["RFSoC"]

ENVELOPE_SAMPLING_RATE = 10.0
"""Rate (GSps) of the arbitrary envelopes sent to qibosoq, which resamples them."""
DEFAULT_SAMPLING_RATE = 1.0
"""Raw trace rate (GSps) used if the board firmware cannot be read."""


class RFSoC(Controller):
    """Instrument controlling RFSoC FPGAs."""

    cfg: rfsoc.Config = Field(default_factory=rfsoc.Config)
    """Configuration dictionary required for pulse execution."""
    _soccfg: Any = PrivateAttr(default=None)
    """Firmware configuration, read from the server at the first use.

    It is empty if the server cannot report it.
    """
    _weighted_adcs: set[int] | None = PrivateAttr(default=None)
    """ADCs with a weighted buffer, read from the firmware configuration."""
    _sampling_rate: float | None = PrivateAttr(default=None)
    """Raw trace rate (GSps), read from the firmware configuration."""

    @property
    def sampling_rate(self) -> float:
        """Sampling rate of the raw traces, in GSps.

        It is the output rate of the (decimated) readouts of the acquisition
        channels, read from the board firmware at the first use.
        """
        if self._sampling_rate is None:
            adcs = [
                int(ch.path)
                for ch in self.channels.values()
                if isinstance(ch, AcquisitionChannel)
            ]
            self._sampling_rate = _raw_sampling_rate(self._firmware_config(), adcs)
        return self._sampling_rate

    def connect(self):
        """Empty method to comply with Instrument interface."""

    def disconnect(self):
        """Empty method to comply with Instrument interface."""

    def play(
        self,
        configs: dict[str, Config],
        sequences: list[PulseSequence],
        options: ExecutionParameters,
        sweepers: list[ParallelSweepers],
    ) -> dict[PulseId, Result]:
        """Play a pulse sequence and retrieve feedback."""
        results = {}

        for seq in sequences:
            _validate_input_command(seq, options, sweepers)
            _update_cfg(self.cfg, options)

            soccfg = self._firmware_config() if sweepers else {}
            fw = _firmware_loops(
                seq,
                sweepers,
                configs,
                self.channels,
                Firmware.from_soccfg(soccfg) if soccfg else None,
                soccfg["tprocs"][0].get("f_time") if soccfg else None,
                [gen.get("f_fabric") for gen in soccfg["gens"]] if soccfg else None,
            )
            res = self._sweep(configs, seq, sweepers, len(sweepers) - fw, options, {})
            results |= _reshape_sweep_results(res, sweepers, options)

        return results

    def _sweep(
        self,
        configs: dict[str, Config],
        sequence: PulseSequence,
        sweepers: list[ParallelSweepers],
        software: int,
        options: ExecutionParameters,
        updates: dict,
    ) -> dict[PulseId, Result]:
        """Execute a sweep of an arbitrary number of sweepers via recursion."""
        # If there are no software sweepers send experiment.
        # Last layer for recursion.
        if software == 0:
            if len(dict(updates)) > 0:
                log.info(f"Executing sequence with updates: {dict(updates)}")
            return self._play(configs, sequence, sweepers, options, updates)

        # use a default dictionary, merging existing values
        updates = defaultdict(dict) | ({} if updates is None else updates)

        parsweep = sweepers[0]
        results = {}
        for values in zip(*(s.values for s in parsweep)):
            # update all parallel sweepers with the respective values
            for sweeper, value in zip(parsweep, values):
                if sweeper.pulses is not None:
                    for pulse in sweeper.pulses:
                        updates[pulse.id].update({sweeper.parameter.name: value})
                if sweeper.channels is not None:
                    for channel in sweeper.channels:
                        updates[channel].update({sweeper.parameter.name: value})

            res = self._sweep(
                configs, sequence, sweepers[1:], software - 1, options, updates
            )
            results = _merge_sweep_results(results, res)

        return results

    def _play(
        self,
        configs: dict[str, Config],
        sequence: PulseSequence,
        sweepers: list[ParallelSweepers],
        options: ExecutionParameters,
        updates: dict,
    ) -> dict[PulseId, Result]:
        """Execute pulse sequence or on-hardware sweep."""
        results = {}

        self.cfg.average = (
            options.acquisition_type is not AcquisitionType.DISCRIMINATION
            and options.averaging_mode.average
        )
        opcode = (
            rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_RAW
            if options.acquisition_type is AcquisitionType.RAW
            else rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE
        )
        toti, totq = self._execute(
            _update_configs(configs, updates),
            _update_sequence(sequence, updates),
            sweepers,
            opcode,
        )

        # qibosoq returns the readouts by ascending ADC, in execution order per
        # ADC: several acquisition channels may share one ADC
        acquisitions = [
            (ch, pulse)
            for ch, pulse, _, _ in sent_sequence(sequence)
            if isinstance(pulse, (Acquisition, Readout))
        ]
        adcs = sorted({int(self.channels[ch].path) for ch, _ in acquisitions})

        for idx, adc in enumerate(adcs):
            adc_acq = [
                (ch, acq)
                for ch, acq in acquisitions
                if int(self.channels[ch].path) == adc
            ]
            for i, q, (ch, acq) in zip(toti[idx], totq[idx], adc_acq):
                if options.acquisition_type is AcquisitionType.DISCRIMINATION:
                    config = cast(AcquisitionConfig, configs[ch])
                    angle, threshold = config.iq_angle, config.threshold
                    assert angle is not None and threshold is not None
                    result = _classify_shots(np.array(i), np.array(q), angle, threshold)

                    # shots are the last axis, after the firmware sweeps
                    if options.averaging_mode.average:
                        result = np.mean(result, axis=-1)

                else:
                    result = np.stack([i, q], axis=-1)
                results[acq.id] = result

        return results

    def _execute(
        self,
        configs: dict[str, Config],
        sequence: PulseSequence,
        sweepers: list[ParallelSweepers],
        opcode: rfsoc.OperationCode,
    ) -> tuple[list, list]:
        """Prepare the commands dictionary to send to the qibosoq server.

        Returns lists of I and Q value measured.
        """
        converted_sweepers = [
            [convert_units_sweeper(s, self.channels, configs) for s in parsweep]
            for parsweep in sweepers
        ]
        if len(sweepers) > 0:
            if opcode == rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_RAW:
                raise RuntimeError("Sweep not permitted in RAW mode.")
            opcode = rfsoc.OperationCode.EXECUTE_SWEEPS

        self.cfg.ro_time_of_flight = self._time_of_flight(sequence, configs)

        qubits = []
        for ch in self.channels:
            if isinstance(self.channels[ch], DcChannel):
                qubits.append(
                    rfsoc.Qubit(
                        bias=getattr(configs[ch], "offset", 0.0),
                        dac=int(self.channels[ch].path),
                    )
                )

        server_commands = {
            "operation_code": opcode,
            "cfg": asdict(self.cfg),
            "sequence": convert(
                sequence, ENVELOPE_SAMPLING_RATE, self.channels, configs
            ),
            "qubits": [asdict(q) for q in qubits],
            "sweepers": [
                convert(parsweep, sequence, self.channels).serialized
                for parsweep in converted_sweepers
            ],
        }
        host, port_ = self.address.split(":")
        port = int(port_)

        weights = self._kernel_weights(sequence, configs, opcode)
        if weights:
            server_commands["weights"] = weights

        try:
            return client.connect(server_commands, host, port)
            # next qibosoq version:
            # logs, (i, q) = client.connect(server_commands, host, port)
            # for board_log in logs:
            #     log.info(board_log)
            # return  (i, q)
        except RuntimeError as e:
            if "exception in readout loop" in str(e):
                log.warning(
                    "%s %s",
                    "Exception in readout loop. Attempting again",
                    "You may want to increase the relaxation time.",
                )
                return client.connect(server_commands, host, port)
            buffer_overflow = r"buffer length must be \d+ samples or less"
            if re.search(buffer_overflow, str(e)) is not None:
                log.warning("Buffer full! Use shorter pulses.")
            raise

    def _kernel_weights(
        self,
        sequence: PulseSequence,
        configs: dict[str, Config],
        opcode: rfsoc.OperationCode,
    ) -> dict[int, dict[str, list[float]]]:
        """Integration kernels of the readouts, as qibosoq weights.

        The kernel of an acquisition channel weights its samples on the board
        (the result is the average of ``kernel * x``), in integrated and
        discriminated acquisitions. Raw acquisitions are left unweighted, since
        the kernels are computed from them. A kernel is used only if its ADC has a
        weighted buffer, otherwise it is ignored with a warning.
        """
        if opcode is rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_RAW:
            return {}
        kernels = {}
        for ch in dict.fromkeys(ch for ch, _ in sequence.acquisitions):
            kernel = getattr(configs[ch], "kernel", None)
            if kernel is not None:
                kernels[int(self.channels[ch].path)] = (ch, np.asarray(kernel, complex))
        if not kernels:
            return {}

        if self._weighted_adcs is None:
            self._weighted_adcs = _weighted_adcs(self._firmware_config())
        weights = {}
        for adc, (ch, kernel) in kernels.items():
            if adc in self._weighted_adcs:
                weights[adc] = {"i": kernel.real.tolist(), "q": kernel.imag.tolist()}
            else:
                log.warning(f"Ignoring the kernel of {ch}: ADC {adc} is not weighted.")
        return weights

    def _time_of_flight(
        self, sequence: PulseSequence, configs: dict[str, Config]
    ) -> int:
        """Readout time of flight, in tProc ticks.

        It is the ``delay`` (ns) of the acquisition configs, from the start of the
        probe to the start of the acquisition, converted with the tProc clock of
        the board. Without acquisitions or a known clock, ``cfg.ro_time_of_flight``
        is kept.
        """
        delays = {
            cast(AcquisitionConfig, configs[ch]).delay
            for ch, _ in sequence.acquisitions
        }
        if not delays:
            return self.cfg.ro_time_of_flight
        if len(delays) > 1:
            # qibosoq has a single time of flight for all the readouts
            log.warning(
                f"Acquisitions with different delays {sorted(delays)} ns, "
                "using the largest."
            )
        soccfg = self._firmware_config()
        f_time = soccfg["tprocs"][0].get("f_time") if soccfg else None  # MHz
        if f_time is None:
            log.warning(
                "Unknown tProc clock, the acquisition delay is ignored: "
                f"time of flight {self.cfg.ro_time_of_flight} ticks."
            )
            return self.cfg.ro_time_of_flight
        return round(max(delays) * nano * f_time * mega)

    def _firmware_config(self) -> Any:
        """Ask the qibosoq server the firmware configuration, once."""
        if self._soccfg is None:
            host, port = self.address.split(":")
            try:
                self._soccfg = client.get_firmware_config(host, int(port))
            except RuntimeError as exc:
                log.warning(f"Cannot read the board firmware: {exc}")
                self._soccfg = {}
        return self._soccfg


def _weighted_adcs(soccfg: Any) -> set[int]:
    """Readouts with a weighted buffer.

    Weighted buffers are used only with tProc v2 firmware.
    """
    if not soccfg:
        log.warning("Unknown board firmware, kernels are ignored.")
        return set()
    firmware = Firmware.from_soccfg(soccfg)
    if firmware.tproc_version != 2:
        return set()
    return {adc for adc, ro in enumerate(firmware.readouts) if ro.has_weights}


def _raw_sampling_rate(soccfg: Any, adcs: list[int]) -> float:
    """Output rate (GSps) of the readouts, which is the raw trace rate."""
    rates = (
        list(dict.fromkeys(soccfg["readouts"][adc]["f_output"] for adc in adcs))
        if soccfg
        else []
    )
    if not rates:
        log.warning(
            f"Unknown raw trace rate, using {DEFAULT_SAMPLING_RATE} GSps as sampling rate."
        )
        return DEFAULT_SAMPLING_RATE
    if len(rates) > 1:
        log.warning(f"Readouts with different rates {rates} MHz, using the first.")
    return rates[0] * mega / giga


def _validate_input_command(
    sequence: PulseSequence,
    options: ExecutionParameters,
    sweepers: list[ParallelSweepers],
):
    """Check if sequence and execution_parameters are supported."""
    if options.acquisition_type is AcquisitionType.RAW:
        if len(sweepers) > 0:
            raise NotImplementedError(
                "Raw data acquisition is not compatible with sweepers"
            )
        if len(sequence.acquisitions) != 1:
            raise NotImplementedError(
                "Raw data acquisition is compatible only with a single readout"
            )
        if options.averaging_mode is not AveragingMode.CYCLIC:
            raise NotImplementedError("Raw data acquisition can only be averaged")
    if options.fast_reset:
        raise NotImplementedError("Fast reset is not supported")


def _update_cfg(cfg, options: ExecutionParameters):
    """Update rfsoc.Config object with new parameters."""
    if options.nshots is not None:
        cfg.reps = options.nshots
    if options.relaxation_time is not None:
        cfg.relaxation_time = options.relaxation_time * nano / micro


def _firmware_loops(
    sequence: PulseSequence,
    sweepers: list[ParallelSweepers],
    configs: dict[str, Config],
    channels: dict[ChannelId, Channel],
    firmware: Firmware | None = None,
    time_clock: float | None = None,
    gen_clocks: list[float | None] | None = None,
) -> int:
    """Count the innermost sweepers that can run on hardware (qick loops).

    To be run on qick internal loop a sweep must:
        * change a pulse of the sequence
        * have equally spaced values
        * not be a duration_interpolated sweeper
        * not be a duration sweeper, except on tProc v2 firmware for delays and
          pulses that are not readouts (one sweep per sequence, moving the next
          elements linearly, by steps of whole timing clock cycles, and with
          rectangular pulses changing by whole generator clock cycles)
        * not be on the readout frequency, except on tProc v2 for readouts
          whose probe is played only within readouts, on a single tone generator
        * on tProc v1, have a single pulse per channel and no flux pulses in
          the sequence, and not sweep a bias together with other parameters
        * on tProc v2, not change multiplexed readouts

    qibosoq runs in the tProc what it can, and unrolls the rest on the board
    (e.g. durations of shaped pulses, frequencies of static readouts).

    Args:
        sequence: pulse sequence to play.
        sweepers: sweepers, from the outermost.
        firmware: board firmware, the tProc v1 rules apply if unknown.
        time_clock: tProc timing clock (MHz), delays are swept in its cycles.
        gen_clocks: fabric clock (MHz) of each generator, durations of
            rectangular pulses are swept in its cycles.
    Returns:
        The number of innermost sweepers to run on hardware.
    """
    tproc_v2 = firmware is not None and firmware.tproc_version == 2
    v2_firmware = firmware if tproc_v2 else None
    if not tproc_v2 and any(
        isinstance(p, Pulse) and isinstance(configs[ch], DcConfig) for ch, p in sequence
    ):
        return 0

    probed = {
        ch.probe: ch_id
        for ch_id, ch in channels.items()
        if isinstance(ch, AcquisitionChannel) and ch.probe is not None
    }
    delay_sweeps = 0

    n = 0
    for parsweep in reversed(sweepers):
        # qibosoq loops need a swept parameter, the sweep may act only on other
        # sequences of the same experiment
        if not any(_sweeps_sequence(s, sequence, probed) for s in parsweep):
            return n
        if not all(_linear(s) for s in parsweep):
            return n
        if any(s.parameter is Parameter.duration_interpolated for s in parsweep):
            return n
        offsets = [s.parameter is Parameter.offset for s in parsweep]
        if not tproc_v2 and any(offsets) and not all(offsets):
            return n
        if any(s.parameter is Parameter.duration for s in parsweep):
            # qibosoq sets the start of the moved elements, one sweep at a time
            starts = (
                duration_sweep_starts(parsweep, sequence)
                if all(s.parameter is Parameter.duration for s in parsweep)
                else None
            )
            if not (
                tproc_v2
                and time_clock is not None
                and delay_sweeps == 0
                and starts is not None
                and _exact_delays(starts, len(parsweep[0].values), time_clock)
                and _exact_durations(parsweep, sequence, channels, gen_clocks)
            ):
                return n
            delay_sweeps += 1
            n += 1
            continue

        for s in parsweep:
            if s.parameter is not Parameter.frequency or s.channels is None:
                continue
            for ch in s.channels:
                if isinstance(channels[ch], AcquisitionChannel):
                    return n
                # the tProc v2 programs move the readouts with their probe
                hardware_readout = (
                    v2_firmware is not None
                    and ch in probed
                    and _sweepable_readout(
                        sequence, ch, probed[ch], channels, v2_firmware
                    )
                )
                if (ch in probed or "probe" in ch) and not hardware_readout:
                    return n

        for s in parsweep:
            if s.channels is not None:
                this_channels = s.channels
            else:
                assert s.pulses is not None
                this_channels = [
                    ch for p in s.pulses for ch in sequence.pulse_channels(p.id)
                ]

            if v2_firmware is not None:
                # tProc v2 registers each pulse by name, but the tones of a
                # multiplexed generator are fixed
                if any(_multiplexed(ch, channels, v2_firmware) for ch in this_channels):
                    return n
                continue

            # If more than a pulse is on the sweeped channel this is a soft loop
            # What matters is the DAC number. Not the qibolab channel but the path
            for ch in this_channels:
                path = channels[ch].path
                pulses_in_path = []
                for p_ch, pulse in sequence:
                    # Type check so that ADC and DACs are not compared, delays,
                    # aligns and virtual Z are not played
                    if (
                        isinstance(pulse, (Pulse, Readout, Acquisition))
                        and type(channels[p_ch]) is type(channels[ch])
                        and channels[p_ch].path == path
                    ):
                        pulses_in_path.append(pulse)

                if len(pulses_in_path) > 1:
                    return n

        # if not disallowed, increase the amount of firmware loops
        n += 1

    return n


def _whole_cycles(first: float, last: float, points: int, cycle: float) -> bool:
    """Whether qick sweeps from ``first`` to ``last`` as the software sweep would.

    qick rounds the first value and the span to clock cycles, and truncates the
    step: the sweep is exact only for steps of whole cycles.
    """
    k = np.arange(points)
    span = round((last - first) / cycle)
    step = int(np.trunc(span / (points - 1)))
    requested = first + (last - first) * k / (points - 1)
    return np.array_equal(round(first / cycle) + step * k, np.round(requested / cycle))


def _exact_durations(
    parsweep: ParallelSweepers,
    sequence: PulseSequence,
    channels: dict[ChannelId, Channel],
    gen_clocks: list[float | None] | None,
) -> bool:
    """Whether qick sweeps the durations of rectangular pulses as requested.

    The tProc sweeps them by whole generator clock cycles. qibosoq plays the
    other shapes with one program per point, so any step is exact.
    Otherwise the sweep runs in software, with a warning.
    """
    for sweeper in parsweep:
        assert sweeper.pulses is not None and sweeper.values is not None
        for pulse in sweeper.pulses:
            if not (
                isinstance(pulse, Pulse) and isinstance(pulse.envelope, Rectangular)
            ):
                continue
            for ch in sequence.pulse_channels(pulse.id):
                path = int(channels[ch].path)
                clock = (
                    gen_clocks[path] if gen_clocks and path < len(gen_clocks) else None
                )
                if clock is None:
                    return False
                cycle = 1e3 / clock
                first, last = sweeper.values[0], sweeper.values[-1]
                if not _whole_cycles(first, last, len(sweeper.values), cycle):
                    step_ns = (last - first) / (len(sweeper.values) - 1)
                    log.warning(
                        f"Sweeping a duration by {step_ns:g} ns in software: steps of "
                        f"whole {cycle:.4g} ns generator cycles (e.g. "
                        f"{_cycles(step_ns, cycle)}) run on hardware."
                    )
                    return False
    return True


def _exact_delays(
    starts: dict[int, tuple[float, float]], points: int, time_clock: float
) -> bool:
    """Whether qick sweeps the starts (ns) as the software sweep would.

    qick rounds the first start and the span to clock cycles, and truncates the
    step: the delays are exact only for steps of whole cycles. Otherwise the
    sweep runs in software, with a warning.
    """
    cycle = 1e3 / time_clock
    for first, last in starts.values():
        if not _whole_cycles(first, last, points, cycle):
            step_ns = (last - first) / (points - 1)
            log.warning(
                f"Sweeping a delay by {step_ns:g} ns in software: steps of whole "
                f"{cycle:.4g} ns clock cycles (e.g. {_cycles(step_ns, cycle)}) run "
                "on hardware."
            )
            return False
    return True


def _cycles(step: float, cycle: float) -> str:
    """Steps of whole clock cycles around ``step`` (ns)."""
    cycles = max(abs(step) / cycle, 1)
    near = sorted({max(int(np.floor(cycles)), 1), int(np.ceil(cycles))})
    return " or ".join(f"{np.sign(step) * n * cycle:.4f} ns" for n in near)


def _linear(sweeper: Sweeper) -> bool:
    """Whether the sweeper values are equally spaced, as in qick sweeps."""
    assert sweeper.values is not None
    steps = np.diff(sweeper.values)
    return len(steps) == 0 or bool(np.allclose(steps, steps[0]))


def _sweepable_readout(
    sequence: PulseSequence,
    probe: ChannelId,
    acquisition: ChannelId,
    channels: dict[ChannelId, Channel],
    firmware: Firmware,
) -> bool:
    """Whether qibosoq can sweep the frequency of a probe and its readout.

    Dynamic readouts are swept by the tProc, static ones with one program per
    point. The probe must be played on a single tone generator, only within
    readouts: a probe pulse with a separate acquisition would sweep the
    generator, but not the down-conversion.
    """
    if _multiplexed(probe, channels, firmware):
        return False
    played = [ch for ch, p in sequence if isinstance(p, (Pulse, Acquisition))]
    return probe not in played and acquisition not in played


def _multiplexed(
    ch: ChannelId, channels: dict[ChannelId, Channel], firmware: Firmware
) -> bool:
    """Whether a channel plays on a multiplexed generator, or reads its tones."""
    channel = channels[ch]
    if isinstance(channel, AcquisitionChannel):
        if channel.probe is None:
            return False
        channel = channels[channel.probe]
    if not isinstance(channel, IqChannel):
        return False
    path = int(channel.path)
    return path < len(firmware.gens) and firmware.gens[path].is_mux


def _sweeps_sequence(
    sweeper: Sweeper,
    sequence: PulseSequence,
    probed: dict[ChannelId, ChannelId] | None = None,
) -> bool:
    """Check if the sweeper changes a pulse of the sequence, or a bias.

    A probe channel changes the readouts of its acquisition channel (``probed``).
    """
    if sweeper.pulses is not None:
        ids = {pulse.id for _, pulse in sequence}
        return any(pulse.id in ids for pulse in sweeper.pulses)
    assert sweeper.channels is not None
    if sweeper.parameter is Parameter.offset:
        return True
    probed = probed or {}
    swept = set(sweeper.channels) | {
        probed[ch] for ch in sweeper.channels if ch in probed
    }
    return any(
        ch in swept and isinstance(pulse, (Pulse, Readout)) for ch, pulse in sequence
    )


def _update_pulse(pulse, update: dict):
    """Apply a sweep update to a pulse, or to the probe of a readout."""
    if isinstance(pulse, Readout) and len(update) > 0:
        return pulse.model_copy(update={"probe": pulse.probe.model_copy(update=update)})
    return pulse.model_copy(update=update)


def _update_sequence(sequence: PulseSequence, updates: dict) -> PulseSequence:
    """Apply sweep updates to base sequence."""
    return PulseSequence(
        [(ch, _update_pulse(e, updates.get(e.id, {}))) for ch, e in sequence]
    )


def _update_configs(configs: dict[str, Config], updates: dict) -> dict[str, Config]:
    """Apply sweep updates to base configs."""
    new_dict = {k: c.model_copy(update=updates.get(k, {})) for k, c in configs.items()}
    return new_dict


def _classify_shots(
    i: npt.NDArray, q: npt.NDArray, angle: float, threshold: float
) -> npt.NDArray:
    """Classify shots through linear separation."""
    rotated = np.cos(angle) * i - np.sin(angle) * q
    return np.heaviside(np.array(rotated) - threshold, 0)


def _merge_sweep_results(
    a: dict[PulseId, Result], b: dict[PulseId, Result]
) -> dict[PulseId, Result]:
    """Merge two results dictionaries, appending common keys."""
    return {
        key: np.append(a.get(key, []), b.get(key, [])) for key in a.keys() | b.keys()
    }


def _reshape_sweep_results(
    results: dict[PulseId, Result],
    sweepers: list[ParallelSweepers],
    execution_parameters: ExecutionParameters,
) -> dict[PulseId, Result]:
    """Reshape result to correct Qibolab shape.

    The python loops are the outermost, then the qibosoq loops in the same
    order, then the shots (if not averaged) and the I/Q values (if not
    discriminated). Qibolab wants the shots first.
    """
    if execution_parameters.acquisition_type is AcquisitionType.RAW:
        return results

    shape = execution_parameters.results_shape(sweepers)
    if execution_parameters.averaging_mode is not AveragingMode.SINGLESHOT:
        return {key: np.reshape(value, shape) for key, value in results.items()}

    nsweeps = len(sweepers)
    acquired = shape[1 : nsweeps + 1] + shape[:1] + shape[nsweeps + 1 :]
    return {
        key: np.moveaxis(np.reshape(value, acquired), nsweeps, 0)
        for key, value in results.items()
    }
