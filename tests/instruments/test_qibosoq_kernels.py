"""Integration kernels of the qibosoq driver, sent as weighted buffer weights."""

from dataclasses import dataclass, field

import numpy as np
import pytest

pytest.importorskip("qibosoq")

import qibosoq.components.base as rfsoc

from qibolab._core.components.channels import AcquisitionChannel, IqChannel
from qibolab._core.components.configs import AcquisitionConfig, IqConfig
from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.instruments.qibosoq import board as board_module
from qibolab._core.instruments.qibosoq.board import RFSoC
from qibolab._core.pulses import Pulse, Readout, Rectangular
from qibolab._core.pulses.pulse import Acquisition
from qibolab._core.sequence import PulseSequence

KERNEL = np.array([1, 0.5j, -0.25])


def _firmware_config(tproc="qick_processor", has_weights=(False, True)):
    readouts = [
        {"ro_type": "axis_dyn_readout_v1", "avgbuf_type": "axis_avg_buffer"}
        for _ in has_weights
    ]
    for readout, weighted in zip(readouts, has_weights):
        if weighted:
            readout.update(has_weights=True, wgt_maxlen=4096)
    return {"tprocs": [{"type": tproc}], "gens": [], "readouts": readouts}


@dataclass
class Server:
    """Commands and firmware queries received by the fake qibosoq server."""

    commands: list = field(default_factory=list)
    queries: list = field(default_factory=list)
    firmware: dict = field(default_factory=_firmware_config)


@pytest.fixture
def server(monkeypatch):
    """Fake qibosoq server, recording the commands and the firmware queries."""
    recorded = Server()

    def connect(server_commands, host, port):
        recorded.commands.append(server_commands)
        npoints = 8 if server_commands["operation_code"] == 2 else 1
        return [[np.zeros(npoints)]], [[np.ones(npoints)]]

    def get_firmware_config(host, port):
        recorded.queries.append((host, port))
        return recorded.firmware

    monkeypatch.setattr(board_module.client, "connect", connect)
    monkeypatch.setattr(board_module.client, "get_firmware_config", get_firmware_config)
    return recorded


def _controller(adc=1):
    channels = {
        "probe": IqChannel(device="rfsoc", path="0"),
        "acq": AcquisitionChannel(device="rfsoc", path=str(adc), probe="probe"),
    }
    return RFSoC(address="host:6000", channels=channels)


def _configs(kernel=KERNEL):
    return {
        "probe": IqConfig(frequency=6e9),
        "acq": AcquisitionConfig(
            delay=0, smearing=0, kernel=kernel, iq_angle=0.0, threshold=0.0
        ),
    }


def _sequence():
    probe = Pulse(duration=100, amplitude=0.2, envelope=Rectangular())
    readout = Readout(acquisition=Acquisition(duration=100), probe=probe)
    return PulseSequence([("acq", readout)])


def _play(controller, configs, acquisition=AcquisitionType.INTEGRATION):
    options = ExecutionParameters(
        nshots=10,
        relaxation_time=1000,
        acquisition_type=acquisition,
        averaging_mode=AveragingMode.CYCLIC,
    )
    return controller.play(configs, [_sequence()], options, [])


@pytest.mark.parametrize(
    "acquisition", [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]
)
def test_kernel_sent_as_weights(server, acquisition):
    controller = _controller()
    for _ in range(2):
        _play(controller, _configs(), acquisition)

    weights = server.commands[-1]["weights"]
    assert list(weights) == [1]
    np.testing.assert_allclose(weights[1]["i"], KERNEL.real)
    np.testing.assert_allclose(weights[1]["q"], KERNEL.imag)
    assert server.queries == [("host", 6000)]  # the firmware is read once


def test_kernel_not_sent_in_raw(server):
    _play(_controller(), _configs(), AcquisitionType.RAW)

    assert server.commands[-1]["operation_code"] == (
        rfsoc.OperationCode.EXECUTE_PULSE_SEQUENCE_RAW
    )
    assert "weights" not in server.commands[-1]
    assert server.queries == [("host", 6000)]  # only for the time of flight clock


def test_kernel_ignored_without_weighted_buffer(server):
    _play(_controller(adc=0), _configs())

    assert "weights" not in server.commands[-1]


def test_kernel_ignored_with_tproc_v1(server):
    server.firmware = _firmware_config(tproc="axis_tproc64x32_x8")
    _play(_controller(), _configs())

    assert "weights" not in server.commands[-1]


def test_kernel_ignored_by_old_server(server, monkeypatch):
    def unsupported(host, port):
        raise RuntimeError("Operation code 4 not supported")

    monkeypatch.setattr(board_module.client, "get_firmware_config", unsupported)
    _play(_controller(), _configs())

    assert "weights" not in server.commands[-1]


def test_no_kernel_no_weights(server):
    _play(_controller(), _configs(kernel=None))

    assert "weights" not in server.commands[-1]
    assert server.queries == [("host", 6000)]  # only for the time of flight clock
