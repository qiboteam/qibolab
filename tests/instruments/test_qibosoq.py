"""Offline tests for the qibosoq driver (the qibosoq client is mocked)."""

from dataclasses import dataclass, field

import numpy as np
import pytest
import qibosoq.components.base as rfsoc
from pydantic import ValidationError

from qibolab._core.components.channels import AcquisitionChannel, DcChannel, IqChannel
from qibolab._core.components.configs import AcquisitionConfig, DcConfig, IqConfig
from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.instruments.qibosoq import board as board_module
from qibolab._core.instruments.qibosoq.board import BoardSettings, RFSoC, RFSoCConfig
from qibolab._core.instruments.qibosoq.convert import convert
from qibolab._core.pulses import Delay, Gaussian, Pulse, Readout, Rectangular
from qibolab._core.pulses.pulse import Acquisition
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

NBOARDS = 3
V2_OPCODES = {
    rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_V2,
    rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_RAW_V2,
}


def _boards(delays=(0.0, 0.0, 0.0)):
    return [
        BoardSettings(host=f"host{i}", port=6000 + i, delay_ns=delay)
        for i, delay in enumerate(delays)
    ]


def _channels():
    channels = {}
    for b in range(NBOARDS):
        channels[f"{b}_drive"] = IqChannel(device=f"b{b}", path="0")
        channels[f"{b}_acq"] = AcquisitionChannel(
            device=f"b{b}", path="0", probe=f"{b}_probe"
        )
        channels[f"{b}_probe"] = IqChannel(device=f"b{b}", path="1")
    return channels


def _configs(rfsoc_config):
    configs = {"rfsoc/config": rfsoc_config}
    for b in range(NBOARDS):
        configs[f"{b}_drive"] = IqConfig(frequency=4e9)
        configs[f"{b}_probe"] = IqConfig(frequency=6e9)
        configs[f"{b}_acq"] = AcquisitionConfig(delay=0.0, smearing=0.0)
    return configs


def _sequence(boards):
    seq = PulseSequence()
    for b in boards:
        drive = Pulse(duration=40, amplitude=0.1, envelope=Gaussian(rel_sigma=0.2))
        probe = Pulse(duration=100, amplitude=0.2, envelope=Rectangular())
        seq.append((f"{b}_drive", drive))
        seq.append((f"{b}_drive", Delay(duration=10)))
        seq.append(
            (f"{b}_acq", Readout(acquisition=Acquisition(duration=100), probe=probe))
        )
    return seq


@dataclass
class Calls:
    """Calls recorded by the fake qibosoq client."""

    executed: list = field(default_factory=list)
    ensured: list = field(default_factory=list)


@pytest.fixture
def calls(monkeypatch):
    """Record ``execute_multiple`` calls and return per-board fake results.

    Each submitted command answers a single value ``host_index + 1`` on I
    and ``-(host_index + 1)`` on Q, so that the mapping to boards is checkable.
    ``calls.executed`` records the ``execute_multiple`` calls and
    ``calls.ensured`` the ``ensure_chain_calibrated`` ones.
    """
    recorded = Calls()

    def fake_ensure(hosts, ports, **kwargs):
        recorded.ensured.append({"hosts": hosts, "ports": ports, **kwargs})
        return True

    def fake_execute_multiple(commands, hosts, ports, **kwargs):
        recorded.executed.append(
            {"commands": commands, "hosts": hosts, "ports": ports, **kwargs}
        )
        out = []
        for command, host in zip(commands, hosts):
            if not any(e.get("type") == "readout" for e in command["sequence"]):
                out.append(([], []))  # drive-only board: nothing acquired
                continue
            value = float(host.removeprefix("host")) + 1
            out.append(([[np.array([value])]], [[np.array([-value])]]))
        return out

    monkeypatch.setattr(board_module.client, "execute_multiple", fake_execute_multiple)
    monkeypatch.setattr(board_module.client, "ensure_chain_calibrated", fake_ensure)
    return recorded


def _controller():
    return RFSoC(channels=_channels())


def _options(**kwargs):
    return ExecutionParameters(
        nshots=10,
        relaxation_time=1000,
        acquisition_type=kwargs.pop("acquisition_type", AcquisitionType.INTEGRATION),
        averaging_mode=kwargs.pop("averaging_mode", AveragingMode.CYCLIC),
    )


def _execute(controller, config, boards, opcode=None):
    configs = _configs(config)
    opcode = opcode or rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_V2
    return controller._execute(configs, _sequence(boards), [], opcode, _options())


# --- RFSoCConfig.chain -------------------------------------------------------


def test_default_chain():
    config = RFSoCConfig(boards=_boards())
    assert config.chain is None
    assert config.effective_chain == [0, 1, 2]


def test_explicit_chain():
    config = RFSoCConfig(boards=_boards(), chain=[2, 0, 1])
    assert config.effective_chain == [2, 0, 1]


@pytest.mark.parametrize(
    "chain", [[0, 1], [0, 1, 1], [0, 1, 3], [0, 1, 2, 3], [-1, 0, 1], []]
)
def test_invalid_chain(chain):
    with pytest.raises(ValidationError, match="permutation"):
        RFSoCConfig(boards=_boards(), chain=chain)


# --- _execute ----------------------------------------------------------------


def test_time_of_flight_is_sent_in_us(calls):
    """RFSoCConfig holds ns, the qibosoq server reads the delay in us."""
    config = RFSoCConfig(boards=_boards(), ro_time_of_flight=1500)
    _execute(_controller(), config, [0])
    assert calls.executed[0]["commands"][0]["cfg"].ro_time_of_flight == pytest.approx(
        1.5
    )


def test_readout_probe_is_played_on_the_probe_dac():
    """The probe uses the DAC of the probe channel, not the ADC index of the acquisition."""
    config = RFSoCConfig(boards=_boards())
    converted = convert(_sequence([0]), 10e9, _channels(), _configs(config))
    readout = next(e for e in converted if e["type"] == "readout")
    assert (readout["dac"], readout["adc"]) == (1, 0)  # probe path "1", acq path "0"


def test_default_chain_submission(calls):
    config = RFSoCConfig(boards=_boards((0.0, 1.5, 2.5)), max_retries=3)
    results = _execute(_controller(), config, [0, 1, 2])

    assert len(calls.executed) == 1
    call = calls.executed[0]
    assert call["hosts"] == ["host0", "host1", "host2"]
    assert call["ports"] == [6000, 6001, 6002]
    assert call["delays_ns"] == [0.0, 1.5, 2.5]
    assert call["chain"] == [0, 1, 2]
    assert call["auto_calibrate"] is False
    assert call["max_retries"] == 3
    starts = [c["cfg"].start for c in call["commands"]]
    assert starts == [
        rfsoc.StartMode.START_MASTER,
        rfsoc.StartMode.START_SLAVE,
        rfsoc.StartMode.START_SLAVE,
    ]
    assert [r[0][0][0] for r in results] == [1.0, 2.0, 3.0]


def test_explicit_chain_submission(calls):
    config = RFSoCConfig(boards=_boards((0.0, 1.5, 2.5)), chain=[2, 0, 1])
    results = _execute(_controller(), config, [0, 1, 2])

    call = calls.executed[0]
    assert call["hosts"] == ["host2", "host0", "host1"]
    assert call["ports"] == [6002, 6000, 6001]
    assert call["delays_ns"] == [2.5, 0.0, 1.5]
    assert call["chain"] == [0, 1, 2]
    starts = [c["cfg"].start for c in call["commands"]]
    assert starts[0] is rfsoc.StartMode.START_MASTER
    assert starts[1:] == [rfsoc.StartMode.START_SLAVE] * 2
    # results are mapped back to the configured board indices
    assert [r[0][0][0] for r in results] == [1.0, 2.0, 3.0]


SUBSETS = [
    (None, [0, 1], [0, 1], [0, 1]),
    (None, [0, 2], [0, 1, 2], [0, 2]),
    (None, [1, 2], [0, 1, 2], [1, 2]),
    ([2, 0, 1], [0, 2], [2, 0], [2, 0]),
    ([2, 0, 1], [2, 1], [2, 0, 1], [2, 1]),
    ([2, 0, 1], [0, 1], [2, 0, 1], [0, 1]),
]


@pytest.mark.parametrize(
    "chain, active, submitted",
    [(chain, active, submitted) for chain, active, _, submitted in SUBSETS],
)
def test_subset_execution(calls, chain, active, submitted):
    config = RFSoCConfig(boards=_boards((0.0, 1.5, 2.5)), chain=chain)
    results = _execute(_controller(), config, active)

    assert calls.ensured == []  # _execute never calibrates
    assert len(calls.executed) == 1
    call = calls.executed[0]
    assert call["hosts"] == [f"host{b}" for b in submitted]
    assert call["ports"] == [6000 + b for b in submitted]
    assert call["delays_ns"] == [(0.0, 1.5, 2.5)[b] for b in submitted]
    assert call["chain"] == list(range(len(submitted)))
    assert call["auto_calibrate"] is False
    starts = [c["cfg"].start for c in call["commands"]]
    assert starts == [rfsoc.StartMode.START_MASTER] + [rfsoc.StartMode.START_SLAVE] * (
        len(submitted) - 1
    )
    for board in range(NBOARDS):
        if board in active:
            assert results[board][0][0][0] == board + 1.0
        else:
            assert results[board] == ([], [])


@pytest.mark.parametrize("board", [0, 1, 2])
def test_single_board_is_master(calls, board):
    config = RFSoCConfig(boards=_boards(), chain=[2, 0, 1])
    results = _execute(_controller(), config, [board])

    assert len(calls.executed) == 1
    call = calls.executed[0]
    assert call["hosts"] == [f"host{board}"]
    assert [c["cfg"].start for c in call["commands"]] == [rfsoc.StartMode.START_MASTER]
    assert call["chain"] == [0]
    for other in set(range(NBOARDS)) - {board}:
        assert results[other] == ([], [])
    assert results[board][0][0][0] == board + 1.0


def test_empty_sequence_makes_no_call(calls):
    config = RFSoCConfig(boards=_boards())
    results = _controller()._execute(
        _configs(config),
        PulseSequence(),
        [],
        rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_V2,
        _options(),
    )
    assert results == [([], [])] * NBOARDS
    assert calls.executed == []


def test_hardware_sweepers_rejected(calls):
    config = RFSoCConfig(boards=_boards())
    sweeper = Sweeper(
        parameter=Parameter.frequency,
        values=np.array([4e9, 4.1e9]),
        channels=["0_drive"],
    )
    with pytest.raises(NotImplementedError, match="hardware sweepers"):
        _controller()._execute(
            _configs(config),
            _sequence([0]),
            [[sweeper]],
            rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_V2,
            _options(),
        )
    assert calls.executed == []


def _flux_setup():
    config = RFSoCConfig(boards=_boards())
    controller = RFSoC(channels=_channels() | {"0_flux": DcChannel(path="2")})
    configs = _configs(config) | {"0_flux": DcConfig(offset=0.1)}
    sequence = _sequence([0, 1])
    sequence.append(
        ("0_flux", Pulse(duration=40, amplitude=0.1, envelope=Rectangular()))
    )
    return controller, configs, sequence


def test_flux_pulses_rejected_before_calibration(calls):
    controller, configs, sequence = _flux_setup()
    with pytest.raises(NotImplementedError, match="flux pulses"):
        controller.play(configs, [sequence], _options(), [])
    assert calls.executed == [] and calls.ensured == []


def test_flux_pulses_rejected(calls):
    controller, configs, sequence = _flux_setup()
    with pytest.raises(NotImplementedError, match="flux pulses"):
        controller._execute(
            configs,
            sequence,
            [],
            rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_V2,
            _options(),
        )
    assert calls.executed == [] and calls.ensured == []
    # a static flux offset (no pulse) is still allowed
    controller._execute(
        configs,
        _sequence([0]),
        [],
        rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_V2,
        _options(),
    )
    assert len(calls.executed) == 1


# --- play --------------------------------------------------------------------


def test_play_software_sweep(calls):
    config = RFSoCConfig(boards=_boards(), chain=[1, 0, 2])
    controller = _controller()
    sequence = _sequence([0, 1])
    drive = next(e for ch, e in sequence if ch == "0_drive" and isinstance(e, Pulse))
    sweeper = Sweeper(
        parameter=Parameter.amplitude,
        values=np.array([0.1, 0.2, 0.3]),
        pulses=[drive],
    )
    results = controller.play(_configs(config), [sequence], _options(), [[sweeper]])

    assert len(calls.executed) == 3
    for call in calls.executed:
        assert call["hosts"] == ["host1", "host0"]
        assert call["chain"] == [0, 1]
        assert all(c["sweepers"] == [] for c in call["commands"])
        assert {c["operation_code"] for c in call["commands"]} <= V2_OPCODES
    shapes = {v.shape for v in results.values()}
    assert shapes == {(3, 2)}


@pytest.mark.parametrize("chain, active, segment, submitted", SUBSETS)
def test_play_calibrates_segment_and_submits_active(
    calls, chain, active, segment, submitted
):
    config = RFSoCConfig(boards=_boards((0.0, 1.5, 2.5)), chain=chain, max_retries=2)
    _controller().play(_configs(config), [_sequence(active)], _options(), [])

    assert calls.ensured == [
        {
            "hosts": [f"host{b}" for b in segment],
            "ports": [6000 + b for b in segment],
        }
    ]
    (call,) = calls.executed
    assert call["hosts"] == [f"host{b}" for b in submitted]
    assert call["ports"] == [6000 + b for b in submitted]
    assert call["chain"] == list(range(len(submitted)))
    assert call["auto_calibrate"] is False
    starts = [c["cfg"].start for c in call["commands"]]
    assert starts == [rfsoc.StartMode.START_MASTER] + [rfsoc.StartMode.START_SLAVE] * (
        len(submitted) - 1
    )


def test_play_calibrates_once_per_sequence_with_own_segment(calls):
    config = RFSoCConfig(boards=_boards(), chain=[2, 0, 1])
    sequences = [_sequence([2, 0]), _sequence([0, 1])]
    _controller().play(_configs(config), sequences, _options(), [])

    assert [e["hosts"] for e in calls.ensured] == [
        ["host2", "host0"],
        ["host2", "host0", "host1"],
    ]
    assert [c["hosts"] for c in calls.executed] == [
        ["host2", "host0"],
        ["host0", "host1"],
    ]


def _lose_calibration(monkeypatch, failures):
    """Make ``execute_multiple`` raise the calibration error ``failures`` times."""
    real = board_module.client.execute_multiple
    state = {"left": failures}

    def flaky(commands, hosts, ports, **kwargs):
        if state["left"] > 0:
            state["left"] -= 1
            raise RuntimeError("Boards are not epoch-calibrated")
        return real(commands, hosts, ports, **kwargs)

    monkeypatch.setattr(board_module.client, "execute_multiple", flaky)


def test_play_recalibrates_once_when_calibration_is_lost(calls, monkeypatch):
    _lose_calibration(monkeypatch, 1)
    config = RFSoCConfig(boards=_boards())
    sequence = _sequence([0, 1])
    results = _controller().play(_configs(config), [sequence], _options(), [])

    assert [e["hosts"] for e in calls.ensured] == [["host0", "host1"]] * 2
    assert len(calls.executed) == 1
    values = [results[acq.id] for _, acq in sequence.acquisitions]
    assert np.allclose(values, [[1.0, -1.0], [2.0, -2.0]])


def test_play_gives_up_after_one_recalibration(calls, monkeypatch):
    _lose_calibration(monkeypatch, 2)
    config = RFSoCConfig(boards=_boards())
    with pytest.raises(RuntimeError, match="not epoch-calibrated"):
        _controller().play(_configs(config), [_sequence([0, 1])], _options(), [])

    assert len(calls.ensured) == 2
    assert calls.executed == []


def test_play_raw_uses_raw_v2(calls, monkeypatch):
    config = RFSoCConfig(boards=_boards())
    controller = _controller()

    def fake_execute_multiple(commands, hosts, ports, **kwargs):
        calls.executed.append({"commands": commands, "hosts": hosts, **kwargs})
        return [([[np.zeros(8)]], [[np.ones(8)]]) for _ in hosts]

    monkeypatch.setattr(board_module.client, "execute_multiple", fake_execute_multiple)
    results = controller.play(
        _configs(config),
        [_sequence([0])],
        _options(acquisition_type=AcquisitionType.RAW),
        [],
    )

    assert len(calls.executed) == 1
    assert [c["operation_code"] for c in calls.executed[0]["commands"]] == [
        rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_RAW_V2
    ]
    assert len(results) == 1


SWEEP_SIZES = (3, 4, 2)


def _sweepers(sequence, nsweepers):
    drive = next(e for ch, e in sequence if ch == "0_drive" and isinstance(e, Pulse))
    candidates = [
        Sweeper(
            parameter=Parameter.amplitude,
            values=np.linspace(0.1, 0.3, SWEEP_SIZES[0]),
            pulses=[drive],
        ),
        Sweeper(
            parameter=Parameter.relative_phase,
            values=np.linspace(0.0, 1.0, SWEEP_SIZES[1]),
            pulses=[drive],
        ),
        Sweeper(
            parameter=Parameter.frequency,
            values=np.array([4e9, 4.1e9]),
            channels=["0_drive"],
        ),
    ]
    return [[s] for s in candidates[:nsweepers]]


@pytest.mark.parametrize("nsweepers", [0, 1, 2, 3])
@pytest.mark.parametrize("mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT])
@pytest.mark.parametrize(
    "acquisition", [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]
)
def test_play_result_layout(monkeypatch, acquisition, mode, nsweepers):
    """Every element of the returned data lands at its qibolab index."""
    config = RFSoCConfig(boards=_boards()[:1])
    configs = _configs(config) | {
        "0_acq": AcquisitionConfig(delay=0.0, smearing=0.0, iq_angle=0.0, threshold=0.5)
    }
    sequence = _sequence([0])
    sweepers = _sweepers(sequence, nsweepers)
    options = _options(acquisition_type=acquisition, averaging_mode=mode)
    nshots = options.nshots
    sizes = SWEEP_SIZES[:nsweepers]
    npoints = int(np.prod(sizes))
    single = mode is AveragingMode.SINGLESHOT
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, (npoints, nshots)).astype(float)
    # integration value encodes (sweep point, shot)
    codes = 1000.0 * np.arange(npoints)[:, None] + np.arange(nshots)

    point = iter(range(npoints))

    def fake_execute_multiple(commands, hosts, ports, **kwargs):
        k = next(point)
        if acquisition is AcquisitionType.DISCRIMINATION:
            i, q = bits[k], np.zeros(nshots)
        elif single:
            i, q = codes[k], -codes[k]
        else:
            i, q = codes[k, 0], -codes[k, 0]
        return [([[i]], [[q]]) for _ in hosts]

    monkeypatch.setattr(board_module.client, "execute_multiple", fake_execute_multiple)
    channels = {k: v for k, v in _channels().items() if k.startswith("0_")}
    results = RFSoC(channels=channels).play(configs, [sequence], options, sweepers)

    (acq_id,) = [acq.id for _, acq in sequence.acquisitions]
    data = results[acq_id]
    assert data.shape == options.results_shape([[s] for [s] in sweepers])

    if acquisition is AcquisitionType.DISCRIMINATION:
        # (point, shot) -> (shot, *sweeps) or mean over shots
        expected = bits.reshape(*sizes, nshots)
        expected = np.moveaxis(expected, -1, 0) if single else expected.mean(axis=-1)
        np.testing.assert_array_equal(data, expected)
    else:
        if single:
            shots = codes.reshape(*sizes, nshots)
            shots = np.moveaxis(shots, -1, 0)
            expected = np.stack([shots, -shots], axis=-1)
        else:
            point_codes = codes[:, 0].reshape(sizes)
            expected = np.stack([point_codes, -point_codes], axis=-1)
        np.testing.assert_array_equal(data, expected)


def test_drive_only_board_is_executed(calls):
    config = RFSoCConfig(boards=_boards())
    sequence = _sequence([0])
    sequence.append(
        (
            "2_drive",
            Pulse(duration=40, amplitude=0.1, envelope=Gaussian(rel_sigma=0.2)),
        )
    )
    results = _controller().play(_configs(config), [sequence], _options(), [])
    (call,) = calls.executed
    assert call["hosts"] == ["host0", "host2"]
    assert [e["hosts"] for e in calls.ensured] == [["host0", "host1", "host2"]]
    starts = [c["cfg"].start for c in call["commands"]]
    assert starts == [rfsoc.StartMode.START_MASTER, rfsoc.StartMode.START_SLAVE]
    (acq,) = [acq for _, acq in sequence.acquisitions]
    assert np.allclose(results[acq.id], [1.0, -1.0])


def test_single_drive_only_board(calls):
    config = RFSoCConfig(boards=_boards())
    sequence = PulseSequence(
        [
            (
                "1_drive",
                Pulse(duration=40, amplitude=0.1, envelope=Gaussian(rel_sigma=0.2)),
            )
        ]
    )
    assert _controller().play(_configs(config), [sequence], _options(), []) == {}
    (call,) = calls.executed
    assert call["hosts"] == ["host1"] and calls.ensured == []


def test_calibration_once_per_sequence(calls):
    config = RFSoCConfig(boards=_boards())
    sequence = _sequence([0, 1])
    sweepers = _sweepers(sequence, 1)
    _controller().play(_configs(config), [sequence], _options(), sweepers)

    assert len(calls.executed) == SWEEP_SIZES[0]
    assert [e["hosts"] for e in calls.ensured] == [["host0", "host1"]]
    assert all(call["auto_calibrate"] is False for call in calls.executed)


def test_explicit_timeout_reaches_every_command(calls):
    config = RFSoCConfig(boards=_boards(), timeout=123.0)
    _execute(_controller(), config, [0, 1, 2])
    commands = calls.executed[0]["commands"]
    assert [c["cfg"].timeout for c in commands] == [123.0] * 3


def test_invalid_timeout():
    with pytest.raises(ValidationError):
        RFSoCConfig(boards=_boards(), timeout=0)


def test_automatic_timeout_scales_with_run_length(calls):
    def timeout(nshots, relaxation_time):
        configs = _configs(RFSoCConfig(boards=_boards()))
        options = ExecutionParameters(
            nshots=nshots,
            relaxation_time=relaxation_time,
            acquisition_type=AcquisitionType.INTEGRATION,
            averaging_mode=AveragingMode.CYCLIC,
        )
        op = rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_V2
        _controller()._execute(configs, _sequence([0]), [], op, options)
        return calls.executed[-1]["commands"][0]["cfg"].timeout

    assert timeout(10, 1000) == 10.0
    long_run = timeout(1_000_000, 100_000)
    assert long_run > timeout(1_000_000, 10_000) > 10.0
    # 1e6 shots * (100 ns + 100 us): 100.1 s, so 3 * 100.1 + 5
    assert long_run == pytest.approx(3 * 100.1 + 5)


@pytest.mark.parametrize("mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT])
def test_acquisition_channels_follow_adc_order(monkeypatch, mode):
    """Server entries are in ascending ADC, not in channel-name order."""
    channels = {
        "0_drive": IqChannel(device="b0", path="0"),
        "0_a/acquire": AcquisitionChannel(device="b0", path="3", probe="0_probe"),
        "0_b/acquire": AcquisitionChannel(device="b0", path="1", probe="0_probe"),
        "0_probe": IqChannel(device="b0", path="1"),
    }
    configs = {
        "rfsoc/config": RFSoCConfig(boards=_boards()[:1]),
        "0_drive": IqConfig(frequency=4e9),
        "0_probe": IqConfig(frequency=6e9),
        "0_a/acquire": AcquisitionConfig(delay=0.0, smearing=0.0),
        "0_b/acquire": AcquisitionConfig(delay=0.0, smearing=0.0),
    }
    sequence = PulseSequence()
    for ch in ("0_a/acquire", "0_b/acquire"):
        probe = Pulse(duration=100, amplitude=0.2, envelope=Rectangular())
        sequence.append(
            (ch, Readout(acquisition=Acquisition(duration=100), probe=probe))
        )
    ids = {ch: acq.id for ch, acq in sequence.acquisitions}
    single = mode is AveragingMode.SINGLESHOT
    nshots = 4

    def entry(adc):
        # one row per acquisition of the ADC channel
        if single:
            return (adc * 10.0 + np.arange(nshots))[None]
        return np.array([adc * 10.0])

    def fake_execute_multiple(commands, hosts, ports, **kwargs):
        adcs = [1, 3]  # ascending ADC
        return [([entry(a) for a in adcs], [-entry(a) for a in adcs]) for _ in hosts]

    monkeypatch.setattr(board_module.client, "execute_multiple", fake_execute_multiple)
    options = ExecutionParameters(
        nshots=nshots,
        relaxation_time=1000,
        acquisition_type=AcquisitionType.INTEGRATION,
        averaging_mode=mode,
    )
    results = RFSoC(channels=channels).play(configs, [sequence], options, [])
    for ch, adc in (("0_a/acquire", 3), ("0_b/acquire", 1)):
        np.testing.assert_array_equal(
            results[ids[ch]][..., 0].ravel(), entry(adc).ravel()
        )


# --- integration kernels -----------------------------------------------------


def _firmware(monkeypatch, has_weights):
    """Fake ``get_firmware_config`` with one readout, recording the queries."""
    queried = []

    def fake_get_firmware_config(host, port):
        queried.append((host, port))
        return {"readouts": [{"has_weights": has_weights}]}

    monkeypatch.setattr(
        board_module.client,
        "get_firmware_config",
        fake_get_firmware_config,
        raising=False,
    )
    return queried


def _kernel_configs(config, kernel):
    configs = _configs(config)
    configs["0_acq"] = AcquisitionConfig(delay=0.0, smearing=0.0, kernel=kernel)
    return configs


def _commands(calls):
    return calls.executed[-1]["commands"][0]


@pytest.mark.parametrize(
    "acquisition", [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]
)
def test_kernel_sent_as_weights(calls, monkeypatch, acquisition):
    queried = _firmware(monkeypatch, has_weights=True)
    kernel = np.array([1, 0.5j, -0.25])
    configs = _kernel_configs(RFSoCConfig(boards=_boards()), kernel)
    configs["0_acq"] = configs["0_acq"].model_copy(
        update={"iq_angle": 0.0, "threshold": 0.0}
    )
    controller = _controller()

    for _ in range(2):
        controller.play(
            configs, [_sequence([0])], _options(acquisition_type=acquisition), []
        )

    weights = _commands(calls)["weights"]
    assert list(weights) == [0]
    np.testing.assert_allclose(weights[0], kernel)
    assert queried == [("host0", 6000)]  # the firmware is read once


def test_kernel_not_sent_in_raw(calls, monkeypatch):
    queried = _firmware(monkeypatch, has_weights=True)
    configs = _kernel_configs(RFSoCConfig(boards=_boards()), np.ones(4))

    _controller()._execute(
        configs,
        _sequence([0]),
        [],
        rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_RAW_V2,
        _options(acquisition_type=AcquisitionType.RAW),
    )

    assert "weights" not in _commands(calls)
    assert queried == []


def test_kernel_ignored_without_weighted_buffer(calls, monkeypatch):
    _firmware(monkeypatch, has_weights=False)
    configs = _kernel_configs(RFSoCConfig(boards=_boards()), np.ones(4))

    _controller().play(configs, [_sequence([0])], _options(), [])

    assert "weights" not in _commands(calls)


def test_kernel_ignored_by_client_without_firmware_config(calls, monkeypatch):
    monkeypatch.delattr(board_module.client, "get_firmware_config", raising=False)
    configs = _kernel_configs(RFSoCConfig(boards=_boards()), np.ones(4))

    _controller().play(configs, [_sequence([0])], _options(), [])

    assert "weights" not in _commands(calls)


def test_no_kernel_no_firmware_query(calls, monkeypatch):
    queried = _firmware(monkeypatch, has_weights=True)

    _controller().play(
        _configs(RFSoCConfig(boards=_boards())), [_sequence([0])], _options(), []
    )

    assert "weights" not in _commands(calls)
    assert queried == []
