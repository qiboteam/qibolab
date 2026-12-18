"""Sweeps, result shapes and sampling rate of the qibosoq driver (tProc v2)."""

from typing import ClassVar

import numpy as np
import pytest

pytest.importorskip("qibosoq")

import qibosoq.components.base as rfsoc
from qibosoq.firmware import Firmware

from qibolab._core.components.channels import (
    AcquisitionChannel,
    DcChannel,
    IqChannel,
)
from qibolab._core.components.configs import (
    AcquisitionConfig,
    DcConfig,
    IqConfig,
    OscillatorConfig,
)
from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.instruments.qibosoq import board as board_module
from qibolab._core.instruments.qibosoq.board import (
    DEFAULT_SAMPLING_RATE,
    ENVELOPE_SAMPLING_RATE,
    RFSoC,
    _firmware_loops,
)
from qibolab._core.instruments.qibosoq.convert import convert, convert_units_sweeper
from qibolab._core.pulses import (
    Align,
    Custom,
    Delay,
    Exponential,
    Gaussian,
    GaussianSquare,
    Pulse,
    Readout,
    Rectangular,
    VirtualZ,
)
from qibolab._core.pulses.pulse import Acquisition
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

NSHOTS = 6
TIME_CLOCK = 250.0
FABRIC_CLOCK = 500.0


def _integrated(call, flat, shot):
    """I value of a shot, encoding the python loop, the qibosoq loop and the shot."""
    return 1e4 * call + 100 * flat + shot


def _discriminated(call, flat, shot):
    """I value of a shot, with a state 1 probability changing along the loops."""
    return np.where(shot % (call + flat + 2) == 0, 1.0, -1.0)


def _firmware_config(f_output=307.2, tproc="qick_processor", dynamic=False, mux=False):
    """Four generators and two readouts, tProc v2 by default.

    Dynamic readouts are configured by the tProc. The timing clock has 4 ns cycles,
    the generators 2 ns ones. With ``mux`` the probe generator (0) is multiplexed.
    """
    readout = {"ro_type": "axis_dyn_readout_v1", "avgbuf_type": "axis_avg_buffer"}
    if dynamic:
        readout["tproc_ctrl"] = 0
    gen = {"type": "axis_signal_gen_v6", "has_mixer": True, "f_fabric": FABRIC_CLOCK}
    probe = gen | {"type": "axis_sg_mux4_v2", "n_tones": 4} if mux else gen
    return {
        "tprocs": [{"type": tproc, "f_time": TIME_CLOCK}],
        "gens": [probe, gen, gen, gen],
        "readouts": [readout, readout | {"f_output": f_output}],
    }


@pytest.fixture
def server(monkeypatch):
    """Fake qibosoq server, answering as the tProc v2 programs.

    Averaged results are ``(readouts, *sweeps)`` per readout channel, single shots
    ``(readouts, shots)``, ``(readouts, sweep, shots)`` or, with more sweeps,
    ``(readouts, sweep_points, shots)``. The I values come from ``server.signal``.
    """

    class Server:
        commands: ClassVar[list] = []
        signal = staticmethod(_integrated)
        firmware = _firmware_config()

    def connect(commands, host, port):
        call = len(Server.commands)
        Server.commands.append(commands)
        expts = [sweeper["expts"] for sweeper in commands["sweepers"]]
        reps = commands["cfg"]["reps"]
        reads = sum(element["type"] == "readout" for element in commands["sequence"])
        _, *idx, shot = np.indices((reads, *expts, reps))
        flat = np.ravel_multi_index(idx, expts) if expts else 0
        i = Server.signal(call, flat, shot)
        if commands["cfg"]["average"]:
            i = i.mean(axis=-1)
        elif len(expts) > 1:
            i = i.reshape(reads, -1, reps)
        return [i.tolist()], [(-i).tolist()]

    monkeypatch.setattr(board_module.client, "connect", connect)
    monkeypatch.setattr(
        board_module.client, "get_firmware_config", lambda host, port: Server.firmware
    )
    return Server


def _controller():
    channels = {
        "drive": IqChannel(device="rfsoc", path="2"),
        "probe": IqChannel(device="rfsoc", path="0"),
        "acq": AcquisitionChannel(device="rfsoc", path="1", probe="probe"),
    }
    return RFSoC(address="host:6000", channels=channels)


def _configs():
    return {
        "drive": IqConfig(frequency=5e9),
        "probe": IqConfig(frequency=6e9),
        "acq": AcquisitionConfig(delay=0, smearing=0, iq_angle=0.0, threshold=0.0),
    }


def _readout():
    probe = Pulse(duration=100, amplitude=0.2, envelope=Rectangular())
    return Readout(acquisition=Acquisition(duration=100), probe=probe)


def _sequence():
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    wait = Delay(duration=40)
    readout = _readout()
    return PulseSequence([("drive", drive), ("acq", wait), ("acq", readout)])


def _sweepers(case, sequence):
    """Sweepers of a test case, and how many of them run in python loops."""
    drive, wait, readout = (pulse for _, pulse in sequence)
    amplitude = Sweeper(
        parameter=Parameter.amplitude, range=(0, 0.6, 0.2), pulses=[drive]
    )
    drive_freq = Sweeper(
        parameter=Parameter.frequency, range=(4.9e9, 5.1e9, 0.1e9), channels=["drive"]
    )
    delay = Sweeper(
        parameter=Parameter.duration, values=np.array([40, 80]), pulses=[wait]
    )
    length = Sweeper(
        parameter=Parameter.duration, values=np.array([40, 80]), pulses=[drive]
    )
    # not whole generator cycles
    inexact_length = Sweeper(
        parameter=Parameter.duration, values=np.array([40, 43, 46]), pulses=[drive]
    )
    probe_amp = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.5, 0.2), pulses=[readout]
    )
    probe_freq = Sweeper(
        parameter=Parameter.frequency, range=(5.9e9, 6.1e9, 0.1e9), channels=["probe"]
    )
    return {
        "none": ([], 0),
        "hardware": ([[amplitude]], 0),
        "hardware_2d": ([[amplitude], [drive_freq]], 0),
        "delay": ([[delay], [amplitude]], 0),
        "length": ([[length], [amplitude]], 0),
        "mixed": ([[inexact_length], [amplitude]], 1),
        # on tProc v1 firmware
        "software": ([[probe_amp], [probe_freq]], 2),
    }[case]


def _options(acquisition, averaging):
    return ExecutionParameters(
        nshots=NSHOTS,
        relaxation_time=1000,
        acquisition_type=acquisition,
        averaging_mode=averaging,
    )


def _expected(signal, sizes, software, options):
    """Result in the qibolab layout: shots first, then the sweeps."""
    shot, *idx = np.indices((NSHOTS, *sizes))
    call = np.ravel_multi_index(idx[:software], sizes[:software]) if software else 0
    hardware = sizes[software:]
    flat = np.ravel_multi_index(idx[software:], hardware) if hardware else 0
    values = signal(call, flat, shot)
    if options.acquisition_type is AcquisitionType.DISCRIMINATION:
        values = (values > 0).astype(float)
    else:
        values = np.stack([values, -values], axis=-1)
    if options.averaging_mode.average:
        values = values.mean(axis=0)
    return values


@pytest.mark.parametrize(
    "case", ["none", "hardware", "hardware_2d", "delay", "length", "mixed", "software"]
)
@pytest.mark.parametrize("averaging", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT])
@pytest.mark.parametrize(
    "acquisition", [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]
)
def test_results_shape(server, case, averaging, acquisition):
    signal = (
        _discriminated if acquisition is AcquisitionType.DISCRIMINATION else _integrated
    )
    server.signal = staticmethod(signal)
    if case == "software":
        server.firmware = V1
    sequence = _sequence()
    sweepers, software = _sweepers(case, sequence)
    options = _options(acquisition, averaging)

    results = _controller().play(_configs(), [sequence], options, sweepers)

    sizes = tuple(len(parsweep[0].values) for parsweep in sweepers)
    assert len(server.commands) == int(np.prod(sizes[:software]))
    assert all(len(c["sweepers"]) == len(sizes) - software for c in server.commands)
    result = results[sequence.acquisitions[0][1].id]
    assert result.shape == options.results_shape(sweepers)
    np.testing.assert_allclose(result, _expected(signal, sizes, software, options))


def test_hardware_sweep_of_readouts_in_several_sequences(server):
    """A sweeper acts on the readouts of both sequences, each converted alone."""
    sequences = [PulseSequence([("acq", _readout())]) for _ in range(2)]
    readouts = [seq[0][1] for seq in sequences]
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.5, 0.2), pulses=readouts
    )
    options = _options(AcquisitionType.INTEGRATION, AveragingMode.SINGLESHOT)

    results = _controller().play(_configs(), sequences, options, [[sweeper]])

    assert len(server.commands) == 2
    for commands in server.commands:
        (swept,) = commands["sweepers"]
        assert swept["parameters"] == [rfsoc.Parameter.AMPLITUDE]
        assert swept["indexes"] == [0]
    for readout in readouts:
        assert results[readout.id].shape == (NSHOTS, 2, 2)


def test_software_sweep_of_readout_amplitude(server):
    """Python loops change the probe of a swept readout."""
    server.firmware = V1
    sequence = _sequence()
    sweepers, _ = _sweepers("software", sequence)
    options = _options(AcquisitionType.INTEGRATION, AveragingMode.CYCLIC)

    _controller().play(_configs(), [sequence], options, sweepers)

    sent = [
        element["amplitude"]
        for commands in server.commands
        for element in commands["sequence"]
        if element["type"] == "readout"
    ]
    np.testing.assert_allclose(sent, np.repeat(sweepers[0][0].values, 2))


def test_sweep_of_another_sequence_runs_in_python():
    """qibosoq loops need a swept parameter in the sequence."""
    sequence = _sequence()
    other = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0, 0.6, 0.2), pulses=[other]
    )
    controller = _controller()

    loops = _firmware_loops(sequence, [[sweeper]], _configs(), controller.channels)

    assert loops == 0


def test_sampling_rate_from_firmware(monkeypatch):
    queries = []

    def get_firmware_config(host, port):
        queries.append((host, port))
        return _firmware_config()

    monkeypatch.setattr(board_module.client, "get_firmware_config", get_firmware_config)
    controller = _controller()

    assert controller.sampling_rate == pytest.approx(0.3072)
    assert controller.sampling_rate == pytest.approx(0.3072)
    assert queries == [("host", 6000)]


def test_sampling_rate_unknown_firmware(monkeypatch):
    def unsupported(host, port):
        raise RuntimeError("Operation code 4 not supported")

    monkeypatch.setattr(board_module.client, "get_firmware_config", unsupported)

    assert _controller().sampling_rate == DEFAULT_SAMPLING_RATE


@pytest.mark.parametrize(
    "envelope, samples",
    [
        (GaussianSquare(risefall=40, sigma=10), ENVELOPE_SAMPLING_RATE * 40),
        (Custom(i_=np.linspace(0, 1, 5), q_=np.zeros(5)), 5),
    ],
)
def test_arbitrary_envelope_samples(server, envelope, samples):
    """Arbitrary envelopes do not depend on the raw trace rate."""
    drive = Pulse(duration=40, amplitude=0.5, envelope=envelope)
    sequence = PulseSequence([("drive", drive), ("acq", _readout())])
    options = _options(AcquisitionType.INTEGRATION, AveragingMode.CYCLIC)
    controller = _controller()

    controller.play(_configs(), [sequence], options, [])

    assert controller._sampling_rate is None  # the raw trace rate is never read

    (element,) = (e for e in server.commands[0]["sequence"] if e["type"] == "drive")
    assert len(element["i_values"]) == samples


def _virtual_z_sequence(wait=None):
    """Drive, VirtualZ, drive and readout.

    With ``wait``, the delay sits between two VirtualZ.
    """
    first = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    second = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    before = [] if wait is None else [("drive", VirtualZ(phase=0.0)), ("drive", wait)]
    elements = [("drive", first), *before, ("drive", VirtualZ(phase=0.3))]
    elements += [("drive", second), ("acq", Delay(duration=80)), ("acq", _readout())]
    return PulseSequence(elements), second


def test_virtual_z_keeps_timing():
    sequence, second = _virtual_z_sequence()
    converted = convert(
        sequence, ENVELOPE_SAMPLING_RATE, _controller().channels, _configs()
    )

    assert [p["name"] for p in converted][1] == str(second.id)
    # start delays from the previous element, in us: the second drive starts after
    # the first one, and the readout after both
    assert [p["start_delay"] for p in converted] == pytest.approx([0, 0.04, 0.04])
    assert converted[1]["relative_phase"] == pytest.approx(np.degrees(0.3))


def test_sweep_index_after_virtual_z():
    sequence, second = _virtual_z_sequence()
    channels = _controller().channels
    amplitude = Sweeper(
        parameter=Parameter.amplitude, values=np.array([0.1, 0.2]), pulses=[second]
    )
    frequency = Sweeper(
        parameter=Parameter.frequency, values=np.array([1.0, 2.0]), channels=["drive"]
    )

    assert convert([amplitude], sequence, channels).indexes == [1]
    # both drive pulses, the channel frequency is swept
    assert convert([frequency], sequence, channels).indexes == [0, 1]


def test_delay_sweep_before_virtual_z():
    wait = Delay(duration=20)
    sequence, _ = _virtual_z_sequence(wait)
    sweeper = Sweeper(
        parameter=Parameter.duration, values=np.array([20.0, 40.0]), pulses=[wait]
    )

    # the delay is between two VirtualZ, so it moves the second drive pulse, and the
    # (fixed) readout starts later from it
    converted = convert([sweeper], sequence, _controller().channels)
    assert converted.indexes == [1, 2]
    np.testing.assert_allclose(converted.starts, [0.06, 0.02])
    np.testing.assert_allclose(converted.stops, [0.08, 0.0])


def test_readout_frequency_relative_to_probe_lo():
    channels = _controller().channels
    channels["probe"] = IqChannel(device="rfsoc", path="0", lo="lo")
    configs = _configs() | {"lo": OscillatorConfig(frequency=5.5e9, power=0)}
    sequence = PulseSequence([("acq", _readout())])

    (readout,) = convert(sequence, ENVELOPE_SAMPLING_RATE, channels, configs)
    assert readout["frequency"] == pytest.approx(500)  # 6 GHz probe - 5.5 GHz LO
    assert readout["dac"] == 0  # the probe DAC, not the acquisition path
    assert readout["adc"] == 1


def _loops(sequence, sweepers, firmware, channels=None, configs=None):
    channels = channels or _controller().channels
    gen_clocks = None if firmware is None else [g["f_fabric"] for g in firmware["gens"]]
    firmware = None if firmware is None else Firmware.from_soccfg(firmware)
    return _firmware_loops(
        sequence,
        sweepers,
        configs or _configs(),
        channels,
        firmware,
        TIME_CLOCK,
        gen_clocks,
    )


def _probe_frequency():
    return Sweeper(
        parameter=Parameter.frequency, range=(5.9e9, 6.1e9, 0.1e9), channels=["probe"]
    )


@pytest.mark.parametrize(
    "firmware, loops",
    [
        (_firmware_config(dynamic=True), 1),
        # qibosoq runs one program per point
        (_firmware_config(dynamic=False), 1),
        (_firmware_config(mux=True), 0),
        (_firmware_config(tproc="axis_tproc64x32_x8", dynamic=True), 0),
        (None, 0),
    ],
)
def test_probe_frequency_on_hardware(firmware, loops):
    """On tProc v2, the readouts follow a swept probe frequency.

    Dynamic readouts in the tProc, static ones in qibosoq, multiplexed ones not.
    """
    sequence = _sequence()
    assert _loops(sequence, [[_probe_frequency()]], firmware) == loops


def test_probe_frequency_with_separate_acquisition():
    """A probe pulse does not move the down-conversion of its acquisition."""
    probe = Pulse(duration=100, amplitude=0.2, envelope=Rectangular())
    sequence = PulseSequence([("probe", probe), ("acq", Acquisition(duration=100))])
    firmware = _firmware_config(dynamic=True)
    assert _loops(sequence, [[_probe_frequency()]], firmware) == 0


def test_separate_acquisition_uses_the_probe():
    """A bare acquisition is demodulated at its probe frequency, on its probe DAC."""
    channels = _controller().channels
    channels["probe"] = IqChannel(device="rfsoc", path="0", lo="lo")
    configs = _configs() | {"lo": OscillatorConfig(frequency=5.5e9, power=0)}
    probe = Pulse(duration=100, amplitude=0.2, envelope=Rectangular())
    sequence = PulseSequence([("probe", probe), ("acq", Acquisition(duration=100))])

    converted = convert(sequence, ENVELOPE_SAMPLING_RATE, channels, configs)

    measurement = converted[-1]
    assert measurement["type"] == "readout"
    assert measurement["frequency"] == pytest.approx(500)  # MHz, probe minus LO
    assert measurement["dac"] == 0  # the probe DAC
    assert measurement["adc"] == 1


@pytest.mark.parametrize("delay, ticks", [(0, 0), (436, 109), (520.8, 130)])
def test_time_of_flight_from_acquisition_delay(server, delay, ticks):
    """The acquisition delay (ns) is sent as time of flight in tProc ticks."""
    controller = _controller()
    configs = _configs()
    configs["acq"] = configs["acq"].model_copy(update={"delay": delay})
    sequence = PulseSequence([("acq", _readout())])

    controller.play(configs, [sequence], ExecutionParameters(nshots=NSHOTS), [])

    assert server.commands[-1]["cfg"]["ro_time_of_flight"] == ticks


def test_time_of_flight_unknown_clock(server, caplog):
    """Without the firmware the configured time of flight is kept."""
    server.firmware = {}
    controller = _controller()
    controller.cfg.ro_time_of_flight = 77
    configs = _configs()
    configs["acq"] = configs["acq"].model_copy(update={"delay": 436})
    sequence = PulseSequence([("acq", _readout())])

    controller.play(configs, [sequence], ExecutionParameters(nshots=NSHOTS), [])

    assert server.commands[-1]["cfg"]["ro_time_of_flight"] == 77
    assert "Unknown tProc clock" in caplog.text


def test_probe_frequency_sweeps_the_readout():
    channels = _controller().channels
    channels["probe"] = IqChannel(device="rfsoc", path="0", lo="lo")
    configs = _configs() | {"lo": OscillatorConfig(frequency=5.5e9, power=0)}
    sequence = _sequence()
    sweeper = convert_units_sweeper(_probe_frequency(), channels, configs)

    converted = convert([sweeper], sequence, channels)

    assert converted.parameters == [rfsoc.Parameter.FREQUENCY]
    assert converted.indexes == [1]  # the readout, after the drive pulse
    # from the LO, up to the last value
    np.testing.assert_allclose(converted.starts, [400])
    np.testing.assert_allclose(converted.stops, [500])
    assert converted.expts == 2


@pytest.mark.parametrize(
    "firmware, loops",
    [
        (_firmware_config(), 1),
        (_firmware_config(tproc="axis_tproc64x32_x8"), 0),
        (None, 0),
    ],
)
def test_delay_on_hardware(firmware, loops):
    sequence = _sequence()
    _, wait, _ = (pulse for _, pulse in sequence)
    sweeper = Sweeper(
        parameter=Parameter.duration, values=np.array([40, 60, 80]), pulses=[wait]
    )
    assert _loops(sequence, [[sweeper]], firmware) == loops


def _ramsey(wait):
    first = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    second = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    return PulseSequence(
        [
            ("drive", first),
            ("drive", wait),
            ("drive", second),
            ("acq", Align()),
            ("acq", _readout()),
        ]
    )


def test_delay_moves_the_next_pulse():
    """The swept value is the start of the moved pulse from the previous one."""
    wait = Delay(duration=100)
    sequence = _ramsey(wait)
    sweeper = Sweeper(parameter=Parameter.duration, range=(0, 300, 100), pulses=[wait])
    channels = _controller().channels

    assert _loops(sequence, [[sweeper]], _firmware_config()) == 1
    converted = convert(
        [convert_units_sweeper(sweeper, channels, _configs())], sequence, channels
    )

    # the second pulse starts 40 ns + the delay after the first one
    assert converted.parameters == [rfsoc.Parameter.DELAY]
    assert converted.indexes == [1]
    np.testing.assert_allclose(converted.starts, [0.04])
    np.testing.assert_allclose(converted.stops, [0.24])
    assert converted.expts == 3


def test_delay_changing_the_order_runs_in_python():
    """A delay moving a pulse past one of another channel is not linear."""
    wait = Delay(duration=0)
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    sequence = PulseSequence(
        [
            ("drive", wait),
            ("drive", drive),
            ("acq", Delay(duration=80)),
            ("acq", _readout()),
        ]
    )
    sweeper = Sweeper(parameter=Parameter.duration, range=(0, 200, 50), pulses=[wait])

    assert _loops(sequence, [[sweeper]], _firmware_config()) == 0


def test_one_delay_sweep_on_hardware():
    """qibosoq sets the start of the moved pulses, one sweep at a time."""
    wait = Delay(duration=100)
    sequence = _ramsey(wait)
    sweepers = [
        [Sweeper(parameter=Parameter.duration, values=np.array([0, 50]), pulses=[wait])]
        for _ in range(2)
    ]
    assert _loops(sequence, sweepers, _firmware_config()) == 1


def test_align_is_not_a_pulse():
    """Aligns and delays on the readout channel do not prevent hardware sweeps."""
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    readout = _readout()
    sequence = PulseSequence(
        [
            ("drive", drive),
            ("acq", Align()),
            ("acq", Delay(duration=10)),
            ("acq", readout),
        ]
    )
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.5, 0.2), pulses=[readout]
    )
    assert _loops(sequence, [[sweeper]], None) == 1


def test_unequal_steps_run_in_python():
    sequence = _sequence()
    drive, _, _ = (pulse for _, pulse in sequence)
    sweeper = Sweeper(
        parameter=Parameter.amplitude, values=np.array([0.1, 0.2, 0.5]), pulses=[drive]
    )
    assert _loops(sequence, [[sweeper]], _firmware_config()) == 0


def test_hardware_sweep_reaches_the_last_value():
    """qibolab ranges exclude the stop, qick sweeps end at it."""
    sequence = _sequence()
    drive, _, _ = (pulse for _, pulse in sequence)
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0, 0.6, 0.2), pulses=[drive]
    )
    channels = _controller().channels

    converted = convert(
        [convert_units_sweeper(sweeper, channels, _configs())], sequence, channels
    )

    np.testing.assert_allclose([converted.starts[0], converted.stops[0]], [0, 0.4])
    assert converted.expts == 3


def test_inexact_delay_steps_run_in_python(caplog):
    """qick truncates the step to whole clock cycles (4 ns here)."""
    wait = Delay(duration=100)
    sequence = _ramsey(wait)
    sweeper = Sweeper(parameter=Parameter.duration, range=(0, 300, 10), pulses=[wait])

    assert _loops(sequence, [[sweeper]], _firmware_config()) == 0
    assert "8.0000 ns or 12.0000 ns" in caplog.text


def test_results_by_adc(server, monkeypatch):
    """qibosoq returns the readouts by ascending ADC, not by channel name."""
    channels = _controller().channels
    channels["probe_b"] = IqChannel(device="rfsoc", path="1")
    channels["acq_b"] = AcquisitionChannel(device="rfsoc", path="0", probe="probe_b")
    configs = _configs() | {
        "probe_b": IqConfig(frequency=6e9),
        "acq_b": _configs()["acq"],
    }
    first, second = _readout(), _readout()
    # "acq" (ADC 1) sorts before "acq_b" (ADC 0)
    sequence = PulseSequence([("acq", first), ("acq_b", second)])

    def connect(commands, host, port):
        adcs = sorted(e["adc"] for e in commands["sequence"] if e["type"] == "readout")
        i = [[float(adc)] for adc in adcs]
        return i, i

    monkeypatch.setattr(board_module.client, "connect", connect)
    options = _options(AcquisitionType.INTEGRATION, AveragingMode.CYCLIC)
    controller = RFSoC(address="host:6000", channels=channels)
    results = controller.play(configs, [sequence], options, [])

    assert results[first.id][0] == pytest.approx(1)
    assert results[second.id][0] == pytest.approx(0)


def test_results_of_channels_sharing_an_adc(server, monkeypatch):
    """Readouts of several channels on one ADC come back in execution order."""
    channels = _controller().channels
    channels["probe_b"] = IqChannel(device="rfsoc", path="0")
    channels["acq_b"] = AcquisitionChannel(device="rfsoc", path="1", probe="probe_b")
    configs = _configs() | {
        "probe_b": IqConfig(frequency=6.1e9),
        "acq_b": _configs()["acq"],
    }
    first, second = _readout(), _readout()
    # "acq_b" is played first, "acq" after it
    sequence = PulseSequence(
        [("acq_b", second), ("acq", Delay(duration=200)), ("acq", first)]
    )

    def connect(commands, host, port):
        readouts = [e for e in commands["sequence"] if e["type"] == "readout"]
        i = [[[float(n)] for n in range(len(readouts))]]
        return i, i

    monkeypatch.setattr(board_module.client, "connect", connect)
    options = _options(AcquisitionType.INTEGRATION, AveragingMode.CYCLIC)
    controller = RFSoC(address="host:6000", channels=channels)
    results = controller.play(configs, [sequence], options, [])

    assert results[second.id][0] == pytest.approx(0)
    assert results[first.id][0] == pytest.approx(1)


V1 = _firmware_config(tproc="axis_tproc64x32_x8")


def _flux_channels():
    return _controller().channels | {"flux": DcChannel(device="rfsoc", path="3")}


def _flux_configs():
    return _configs() | {"flux": DcConfig(offset=0.1)}


def _flux_sequence(envelope=None):
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    flux = Pulse(duration=60, amplitude=0.3, envelope=envelope or Rectangular())
    return PulseSequence(
        [
            ("drive", drive),
            ("flux", Delay(duration=40)),
            ("flux", flux),
            ("acq", Align()),
            ("acq", _readout()),
        ]
    )


def _flux_loops(sequence, sweepers, firmware):
    return _loops(sequence, sweepers, firmware, _flux_channels(), _flux_configs())


def _pulses(sequence):
    return [pulse for _, pulse in sequence if isinstance(pulse, Pulse)]


@pytest.mark.parametrize("firmware, loops", [(_firmware_config(), 1), (V1, 0)])
def test_flux_pulses_with_hardware_sweeps(firmware, loops):
    """tProc v2 plays flux pulses within hardware sweeps."""
    sequence = _flux_sequence()
    drive, _ = _pulses(sequence)
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.5, 0.2), pulses=[drive]
    )
    assert _flux_loops(sequence, [[sweeper]], firmware) == loops


def test_flux_amplitude_on_hardware():
    sequence = _flux_sequence()
    _, flux = _pulses(sequence)
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.5, 0.2), pulses=[flux]
    )
    channels = _flux_channels()

    assert _flux_loops(sequence, [[sweeper]], _firmware_config()) == 1
    converted = convert(
        [convert_units_sweeper(sweeper, channels, _flux_configs())], sequence, channels
    )
    assert converted.parameters == [rfsoc.Parameter.AMPLITUDE]
    assert converted.indexes == [1]


def _offset():
    return Sweeper(parameter=Parameter.offset, range=(0, 0.3, 0.1), channels=["flux"])


@pytest.mark.parametrize("firmware, loops", [(_firmware_config(), 1), (V1, 0)])
def test_offset_with_other_parameters(firmware, loops):
    """tProc v1 qibosoq cannot sweep a bias together with other parameters."""
    sequence = _sequence()
    drive, _, _ = (pulse for _, pulse in sequence)
    amplitude = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.4, 0.1), pulses=[drive]
    )
    assert _flux_loops(sequence, [[_offset(), amplitude]], firmware) == loops


@pytest.mark.parametrize("firmware, loops", [(_firmware_config(), 1), (V1, 0)])
def test_offset_with_flux_pulses(firmware, loops):
    assert _flux_loops(_flux_sequence(), [[_offset()]], firmware) == loops


@pytest.mark.parametrize("firmware, loops", [(_firmware_config(), 1), (V1, 0)])
def test_pulses_sharing_a_generator(firmware, loops):
    """tProc v2 registers each pulse by name, so several share a generator."""
    sequence = _ramsey(Delay(duration=100))
    first, *_ = _pulses(sequence)
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.5, 0.2), pulses=[first]
    )
    assert _loops(sequence, [[sweeper]], firmware) == loops


def test_multiplexed_readouts_run_in_python():
    """qibosoq does not sweep the tones of a multiplexed generator."""
    first, second = _readout(), _readout()
    channels = _controller().channels | {
        "acq2": AcquisitionChannel(device="rfsoc", path="0", probe="probe")
    }
    configs = _configs() | {"acq2": _configs()["acq"]}
    sequence = PulseSequence([("acq", first), ("acq2", second)])
    sweeper = Sweeper(
        parameter=Parameter.amplitude, range=(0.1, 0.5, 0.2), pulses=[first]
    )
    loops = _loops(sequence, [[sweeper]], _firmware_config(mux=True), channels, configs)
    assert loops == 0


def _duration(pulse, values):
    return Sweeper(
        parameter=Parameter.duration, values=np.array(values), pulses=[pulse]
    )


@pytest.mark.parametrize(
    "firmware, loops", [(_firmware_config(), 1), (V1, 0), (None, 0)]
)
def test_pulse_duration_on_hardware(firmware, loops):
    sequence = _ramsey(Delay(duration=100))
    first, _ = _pulses(sequence)
    # 20 ns steps: 10 generator cycles, and 5 timing cycles for the moved pulse
    sweeper = _duration(first, [20, 40, 60, 80])
    assert _loops(sequence, [[sweeper]], firmware) == loops


def test_pulse_duration_moves_the_next_elements():
    """The duration and the starts of the moved elements are swept together."""
    sequence = _ramsey(Delay(duration=100))
    first, _ = _pulses(sequence)
    sweeper = _duration(first, [20, 40, 60, 80])
    channels = _controller().channels

    converted = convert(
        [convert_units_sweeper(sweeper, channels, _configs())], sequence, channels
    )

    # the second pulse starts the duration + 100 ns after the first one
    assert converted.parameters == [rfsoc.Parameter.DURATION, rfsoc.Parameter.DELAY]
    assert converted.indexes == [0, 1]
    np.testing.assert_allclose(converted.starts, [0.02, 0.12])
    np.testing.assert_allclose(converted.stops, [0.08, 0.18])
    assert converted.expts == 4


def test_duration_of_the_last_pulse():
    """A duration moving no element is swept alone."""
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    sequence = PulseSequence([("acq", _readout()), ("drive", drive)])
    sweeper = _duration(drive, [20, 30, 40])
    channels = _controller().channels

    assert _loops(sequence, [[sweeper]], _firmware_config()) == 1
    converted = convert(
        [convert_units_sweeper(sweeper, channels, _configs())], sequence, channels
    )
    assert converted.parameters == [rfsoc.Parameter.DURATION]
    # sent first, since it ends first
    assert converted.indexes == [0]


def test_inexact_duration_steps_run_in_python(caplog):
    """qick truncates the duration step to whole generator cycles (2 ns here)."""
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    sequence = PulseSequence([("acq", _readout()), ("drive", drive)])
    sweeper = _duration(drive, [20, 23, 26, 29])

    assert _loops(sequence, [[sweeper]], _firmware_config()) == 0
    assert "duration" in caplog.text and "2.0000 ns or 4.0000 ns" in caplog.text


def test_shaped_duration_any_step():
    """qibosoq unrolls the durations of shaped pulses, one program per point."""
    drive = Pulse(duration=40, amplitude=0.5, envelope=Gaussian(rel_sigma=0.2))
    sequence = PulseSequence([("drive", drive), ("acq", Align()), ("acq", _readout())])
    sweeper = _duration(drive, [20, 23, 26, 29])
    # the readout moves by 3 ns steps, not whole timing cycles
    assert _loops(sequence, [[sweeper]], _firmware_config()) == 0

    sequence = PulseSequence([("acq", _readout()), ("drive", drive)])
    assert _loops(sequence, [[sweeper]], _firmware_config()) == 1


def test_flux_duration_on_hardware():
    sequence = _flux_sequence(Exponential(tau=0.1, upsilon=0.5, g=0.1))
    _, flux = _pulses(sequence)
    # the readout, aligned after the flux pulse, moves by 20 ns steps
    sweeper = _duration(flux, [40, 60, 80])
    assert _flux_loops(sequence, [[sweeper]], _firmware_config()) == 1


def test_readout_duration_runs_in_python():
    readout = _readout()
    sequence = PulseSequence([("acq", readout)])
    sweeper = _duration(readout, [100, 200, 300])
    assert _loops(sequence, [[sweeper]], _firmware_config()) == 0


def test_one_duration_or_delay_sweep_on_hardware():
    """qibosoq sets the start of the moved elements, one sweep at a time."""
    wait = Delay(duration=100)
    sequence = _ramsey(wait)
    first, _ = _pulses(sequence)
    sweepers = [[_duration(first, [20, 40])], [_duration(wait, [0, 40])]]
    assert _loops(sequence, sweepers, _firmware_config()) == 1
