from typing import Literal

import pytest

from qibolab._core.components.configs import Config
from qibolab._core.native import Native, TwoQubitNatives
from qibolab._core.parameters import ConfigKinds, NativeGates, Parameters
from qibolab._core.platform.load import create_platform
from qibolab._core.pulses.pulse import Pulse


def test_two_qubit_natives_labels():
    """Two-qubit natives take any label, in any pair order, and drop null gates."""
    natives = NativeGates.model_validate(
        {"two_qubit": {"1-0": {"CZ": [], "my-gate": []}}}
    )
    assert natives.two_qubit == {(1, 0): {"CZ": Native(), "my-gate": Native()}}
    assert isinstance(natives.two_qubit[(1, 0)], TwoQubitNatives)
    assert natives.model_dump()["two_qubit"] == {"1-0": {"CZ": [], "my-gate": []}}

    legacy = NativeGates.model_validate(
        {"two_qubit": {"0-1": {"CZ": [], "CNOT": None, "iSWAP": None}}}
    )
    assert legacy.two_qubit == {(0, 1): {"CZ": Native()}}
    assert isinstance(legacy.two_qubit[(0, 1)], TwoQubitNatives)


def test_two_qubit_natives_legacy_attributes():
    """Legacy attribute access to CZ, CNOT and iSWAP warns of its deprecation."""
    natives = TwoQubitNatives(CZ=Native())
    with pytest.warns(FutureWarning):
        assert natives.CZ == Native()
    with pytest.warns(FutureWarning):
        assert natives.CNOT is None
    with pytest.raises(AttributeError):
        _ = natives.Cz
    # writing an attribute would not reach the dict, so it fails
    with pytest.raises(AttributeError, match=r"natives\['CZ'\]"):
        natives.CZ = Native()


class DummyConfig(Config):
    kind: Literal["dummy"] = "dummy"
    ciao: str


class DummyConfig1(Config):
    kind: Literal["dummy1"] = "dummy1"
    come: int


class TestConfigKinds:
    @staticmethod
    @pytest.fixture(autouse=True)
    def clean_kinds():
        ConfigKinds.reset()

    def test_manipulation(self):
        ConfigKinds.extend([DummyConfig])
        assert DummyConfig in ConfigKinds.registered()

        ConfigKinds.reset()
        assert DummyConfig not in ConfigKinds.registered()

        ConfigKinds.extend([DummyConfig, DummyConfig1])
        assert DummyConfig in ConfigKinds.registered()
        assert DummyConfig1 in ConfigKinds.registered()

    def test_adapted(self):
        ConfigKinds.extend([DummyConfig, DummyConfig1])
        adapted = ConfigKinds.adapted()

        dummy = DummyConfig(ciao="come")
        dump = adapted.dump_python(dummy)
        assert dump["ciao"] == "come"
        reloaded = adapted.validate_python(dump)
        assert reloaded == dummy

        dummy1 = DummyConfig1(come=42)
        dump1 = adapted.dump_python(dummy1)
        assert dump1["come"] == 42
        reloaded1 = adapted.validate_python(dump1)
        assert reloaded1 == dummy1

    def test_within_parameters(self):
        ConfigKinds.extend([DummyConfig, DummyConfig1])
        pars = Parameters(configs={"come": DummyConfig1(come=42)})

        dump = pars.model_dump()
        assert dump["configs"]["come"]["come"] == 42
        assert "dummy1" in pars.model_dump_json()

        reloaded = Parameters.model_validate(dump)
        assert reloaded == pars


def test_update():
    dummy = create_platform("dummy")
    dummy.update({})

    assert isinstance(dummy.parameters.native_gates.single_qubit[1].RX[0][1], Pulse)
    assert dummy.natives.single_qubit[1].RX[0][1].amplitude > 0
    dummy.update({"native_gates.single_qubit.1.RX.0.1.amplitude": -0.5})
    assert dummy.natives.single_qubit[1].RX[0][1].amplitude < 0

    assert dummy.settings.nshots != 1234567890
    dummy.update({"settings.nshots": 1234567890})
    assert dummy.settings.nshots == 1234567890

    dummy.update(
        {
            "settings.nshots": 42,
            "native_gates.single_qubit.1.RX.0.1.amplitude": -0.123,
            "native_gates.single_qubit.1.RX.0.1.duration": 456.7,
        }
    )
    assert dummy.settings.nshots == 42
    assert dummy.natives.single_qubit[1].RX[0][1].amplitude == -0.123
    assert dummy.natives.single_qubit[1].RX[0][1].duration == 456.7
