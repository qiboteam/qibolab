"""Sweeps, result shapes and sampling rate of the qibosoq driver (tProc v2)."""

from typing import ClassVar

import numpy as np
import pytest
import qibosoq.components.base as rfsoc

from qibolab._core.components.channels import AcquisitionChannel, IqChannel
from qibolab._core.components.configs import (
    AcquisitionConfig,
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
from qibolab._core.instruments.qibosoq.convert import convert
from qibolab._core.pulses import (
    Custom,
    Delay,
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


def _integrated(call, flat, shot):
    """I value of a shot, encoding the python loop, the qibosoq loop and the shot."""
    return 1e4 * call + 100 * flat + shot


def _discriminated(call, flat, shot):
    """I value of a shot, with a state 1 probability changing along the loops."""
    return np.where(shot % (call + flat + 2) == 0, 1.0, -1.0)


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
        "mixed": ([[delay], [amplitude]], 1),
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
    "case", ["none", "hardware", "hardware_2d", "mixed", "software"]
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


def _firmware_config(f_output=307.2):
    return {
        "tprocs": [{"type": "qick_processor"}],
        "gens": [],
        "readouts": [
            {"ro_type": "axis_dyn_readout_v1", "avgbuf_type": "axis_avg_buffer"},
            {
                "ro_type": "axis_dyn_readout_v1",
                "avgbuf_type": "axis_avg_buffer",
                "f_output": f_output,
            },
        ],
    }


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
def test_arbitrary_envelope_samples(server, monkeypatch, envelope, samples):
    """Arbitrary envelopes do not depend on the raw trace rate."""

    def unreachable(host, port):
        raise AssertionError("the firmware is not needed to play pulses")

    monkeypatch.setattr(board_module.client, "get_firmware_config", unreachable)
    drive = Pulse(duration=40, amplitude=0.5, envelope=envelope)
    sequence = PulseSequence([("drive", drive), ("acq", _readout())])
    options = _options(AcquisitionType.INTEGRATION, AveragingMode.CYCLIC)

    _controller().play(_configs(), [sequence], options, [])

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
    assert convert([frequency], sequence, channels).indexes == [0]


def test_delay_sweep_before_virtual_z():
    wait = Delay(duration=20)
    sequence, _ = _virtual_z_sequence(wait)
    sweeper = Sweeper(
        parameter=Parameter.duration, values=np.array([20.0, 40.0]), pulses=[wait]
    )

    # the delay is between two VirtualZ, so it moves the second drive pulse
    assert convert([sweeper], sequence, _controller().channels).indexes == [1]


def test_readout_frequency_relative_to_probe_lo():
    channels = _controller().channels
    channels["probe"] = IqChannel(device="rfsoc", path="0", lo="lo")
    configs = _configs() | {"lo": OscillatorConfig(frequency=5.5e9, power=0)}
    sequence = PulseSequence([("acq", _readout())])

    (readout,) = convert(sequence, ENVELOPE_SAMPLING_RATE, channels, configs)
    assert readout["frequency"] == pytest.approx(500)  # 6 GHz probe - 5.5 GHz LO
