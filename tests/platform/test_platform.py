import pathlib
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from qibolab._core.components import (
    AcquisitionConfig,
    DcConfig,
    IqConfig,
    OscillatorConfig,
)
from qibolab._core.dummy import create_dummy
from qibolab._core.dummy.platform import FOLDER as DUMMY_FOLDER
from qibolab._core.native import SingleQubitNatives, TwoQubitNatives
from qibolab._core.parameters import NativeGates, Parameters, update_configs
from qibolab._core.platform import Platform
from qibolab._core.platform.platform import PARAMETERS
from qibolab._core.pulses import Conditional, Delay
from qibolab._core.sequence import PulseSequence
from qibolab._core.serialize import replace
from qibolab.platform import create_platform


def test_platform_basics():
    platform = Platform(
        name="ciao",
        parameters=Parameters(native_gates=NativeGates()),
        instruments={},
        qubits={},
    )
    assert str(platform) == "ciao"
    assert platform.pairs == []

    qs = {q: SingleQubitNatives() for q in range(10)}
    ts = {(q1, q2): TwoQubitNatives() for q1 in range(3) for q2 in range(4, 8)}
    platform2 = Platform(
        name="come va?",
        parameters=Parameters(
            native_gates=NativeGates(
                single_qubit=qs,
                two_qubit=ts,
                coupler={},
            )
        ),
        instruments={},
        qubits=qs,
    )
    assert str(platform2) == "come va?"
    assert (1, 6) in platform2.pairs


def test_platform_sampling_rate(platform):
    assert platform.sampling_rate >= 1


def test_coupler_positional_lookup():
    platform = create_dummy()
    # dummy couplers are named 0, 1, 3, 4: position 2 is coupler 3
    assert platform.coupler(2) == (3, platform.couplers[3])


def test_duplicated_acquisition():
    """A shallow copy will duplicate the object.

    This leads to non-unique identifiers across all sequences, and it's
    then flagged as an error (since unique identifiers are assumed in
    the return type, to avoid overwriting dict entries).
    """
    platform = create_platform("dummy")
    sequence = platform.natives.single_qubit[0].MZ.create_sequence()

    with pytest.raises(ValueError, match="unique"):
        _ = platform.execute([sequence, sequence.copy()])


def test_unknown_channel_raises_helpful_error():
    platform = create_platform("dummy")
    sequence = PulseSequence([("missing/channel", Delay(duration=10))])

    with pytest.raises(
        ValueError, match=r"Unknown channel\(s\) in pulse sequence: missing/channel"
    ):
        platform.execute([sequence])


def test_conditional():
    """The dummy accepts a Conditional, ignoring the condition."""
    platform = create_platform("dummy")
    natives = platform.natives.single_qubit[0]
    sequence = natives.MZ()
    (acquisition, readout), ((drive, pulse),) = sequence[0], natives.RX()
    sequence.append((drive, Delay(duration=readout.duration)))
    sequence.append((drive, Conditional(pulses=[pulse], acquisition=acquisition)))

    results = platform.execute([sequence], nshots=10)
    assert list(results) == [readout.id]


def test_update_configs(platform):
    drive_name = "q0/drive"
    pump_name = "twpa_pump"
    configs = {
        drive_name: IqConfig(frequency=4.1e9),
        pump_name: OscillatorConfig(frequency=3e9, power=-5),
    }

    updated = update_configs(configs, [{drive_name: {"frequency": 4.2e9}}])
    assert updated is None
    assert configs[drive_name].frequency == 4.2e9

    update_configs(
        configs, [{drive_name: {"frequency": 4.3e9}, pump_name: {"power": -10}}]
    )
    assert configs[drive_name].frequency == 4.3e9
    assert configs[pump_name].frequency == 3e9
    assert configs[pump_name].power == -10

    update_configs(
        configs,
        [{drive_name: {"frequency": 4.4e9}}, {drive_name: {"frequency": 4.5e9}}],
    )
    assert configs[drive_name].frequency == 4.5e9

    with pytest.raises(ValueError, match="unknown component"):
        update_configs(configs, [{"non existent": {"property": 1.0}}])

    # unknown fields and invalid values are rejected
    with pytest.raises(ValueError):
        update_configs(configs, [{pump_name: {"offset": 0.0}}])
    with pytest.raises(ValueError):
        update_configs(configs, [{drive_name: {"frequency": "high"}}])


def test_dump_parameters(platform: Platform, tmp_path: Path):
    (tmp_path / PARAMETERS).write_text(platform.parameters.model_dump_json())
    final = Parameters.model_validate_json((tmp_path / PARAMETERS).read_text())
    if platform.name == "dummy":
        target = Parameters.model_validate_json((DUMMY_FOLDER / PARAMETERS).read_text())
    else:
        target_path = pathlib.Path(__file__).parent / "dummy_qrc" / f"{platform.name}"
        target = Parameters.model_validate_json((target_path / PARAMETERS).read_text())

    # assert configs section is dumped properly in the parameters
    assert final.configs == target.configs


def test_dump_parameters_with_updates(platform: Platform, tmp_path: Path):
    qubit = next(iter(platform.qubits.values()))
    frequency = platform.config(qubit.drive).frequency + 1.5e9
    smearing = platform.config(qubit.acquisition).smearing + 10
    update = {
        str(qubit.drive): {"frequency": frequency},
        str(qubit.acquisition): {"smearing": smearing},
    }
    update_configs(platform.parameters.configs, [update])
    (tmp_path / PARAMETERS).write_text(platform.parameters.model_dump_json())
    final = Parameters.model_validate_json((tmp_path / PARAMETERS).read_text())
    assert final.configs[qubit.drive].frequency == frequency
    assert final.configs[qubit.acquisition].smearing == smearing


def test_kernels(tmp_path: Path):
    """Test dumping and loading of `Kernels`."""

    platform = create_dummy()
    for name, config in platform.parameters.configs.items():
        if isinstance(config, AcquisitionConfig):
            platform.parameters.configs[name] = replace(
                config, kernel=np.random.rand(10)
            )

    platform.dump(tmp_path)
    reloaded = Platform.load(
        tmp_path,
        instruments=platform.instruments,
        qubits=platform.qubits,
        couplers=platform.couplers,
    )

    for qubit in platform.qubits.values():
        orig = platform.parameters.configs[qubit.acquisition].kernel
        load = reloaded.parameters.configs[qubit.acquisition].kernel
        np.testing.assert_array_equal(orig, load)


def test_dump_platform(tmp_path):
    """Test platform dump and loading parameters and kernels."""

    platform = create_dummy()

    platform.dump(tmp_path)

    settings = Parameters.model_validate_json(
        (tmp_path / PARAMETERS).read_text()
    ).settings

    assert settings == platform.settings


@pytest.mark.parametrize(
    "channel, latency, flux, drive",
    [
        ("flux", 3, [3, 10, 5], [10]),
        # a latency on the drive postpones the drive instead
        ("drive", 3, [10, 5], [3, 10]),
    ],
)
def test_latency(platform: Platform, monkeypatch, channel, latency, flux, drive):
    qubit = platform.qubits[0]
    sequence = PulseSequence([(qubit.drive, Delay(duration=10))])
    sequence.align([qubit.drive, qubit.flux])
    sequence.append((qubit.flux, Delay(duration=5)))

    executed = []
    monkeypatch.setattr(
        platform, "_execute", lambda sequences, *args: executed.extend(sequences) or {}
    )
    platform.execute(
        [sequence], updates=[{getattr(qubit, channel): {"latency": latency}}]
    )

    # the latency is prepended after the align is resolved, so it is not absorbed
    [postponed] = executed
    assert [p.duration for p in postponed.channel(qubit.flux)] == flux
    assert [p.duration for p in postponed.channel(qubit.drive)] == drive


def test_negative_latency():
    with pytest.raises(ValidationError):
        DcConfig(offset=0.0, latency=-1.0)


def test_probe_latency(platform: Platform, monkeypatch):
    qubit = platform.qubits[0]
    sequence = PulseSequence([(qubit.drive, Delay(duration=10))])
    sequence.align([qubit.drive, qubit.acquisition])
    sequence.append((qubit.acquisition, Delay(duration=5)))

    executed = []
    monkeypatch.setattr(
        platform, "_execute", lambda sequences, *args: executed.extend(sequences) or {}
    )
    platform.execute([sequence], updates=[{qubit.probe: {"latency": 3}}])

    # the readout is played on the acquisition channel, not postponed by its probe
    [postponed] = executed
    assert [p.duration for p in postponed.channel(qubit.acquisition)] == [10, 5]
    assert [p.duration for p in postponed.channel(qubit.drive)] == [10]
