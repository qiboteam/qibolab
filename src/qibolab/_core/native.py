import warnings
from typing import Any

import numpy as np
from pydantic import GetCoreSchemaHandler, model_validator
from pydantic_core import core_schema

from .pulses import Pulse
from .sequence import PulseSequence
from .serialize import Model, replace


class Native(PulseSequence):
    def create_sequence(self) -> PulseSequence:
        """Create the sequence associated to the gate."""
        return PulseSequence([(ch, p.new()) for ch, p in self])

    def __call__(self, *args, **kwargs) -> PulseSequence:
        """Create the sequence associated to the gate.

        Alias to :meth:`create_sequence`.
        """
        return self.create_sequence(*args, **kwargs)


def _normalize_angles(theta, phi):
    """Normalize theta to (-pi, pi], and phi to [0, 2*pi)."""
    assert 0 <= theta < 2 * np.pi, f"Theta {theta} must be in [0, 2*pi)"
    theta = theta % (2 * np.pi)
    theta = theta - 2 * np.pi * (theta > np.pi)
    phi = phi % (2 * np.pi)
    return theta, phi


def rotation(
    seq: PulseSequence,
    theta: float = np.pi,
    phi: float = 0.0,
    rx90: bool = False,
) -> PulseSequence:
    """Create a sequence for single-qubit rotation.

    ``theta`` will be the angle of the rotation, while ``phi`` the angle that the
    rotation axis forms with x axis. If ``rx90`` is True the rotation will be performed
    starting from an RX90 pulse doubling its amplitude, if the amplitude is greater than
    0.5 two pulses are played.
    """
    theta, phi = _normalize_angles(theta, phi)
    ch, pulse = seq[0]
    assert isinstance(pulse, Pulse)
    amplitude = pulse.amplitude * theta / np.pi
    if rx90:
        if amplitude > 0.5:
            p = replace(pulse, amplitude=amplitude, relative_phase=phi)
            return PulseSequence([(ch, p), (ch, p.model_copy())])
        else:
            return PulseSequence(
                [(ch, replace(pulse, amplitude=2 * amplitude, relative_phase=phi))]
            )
    return PulseSequence(
        [(ch, replace(pulse, amplitude=amplitude, relative_phase=phi))]
    )


class MissingNative(RuntimeError):
    """Missing native gate."""

    def __init__(self, gate: str):
        super().__init__(f"Native gate definition not found, for gate {gate}")


class NativeContainer(Model):
    def ensure(self, name: str) -> Native:
        value = getattr(self, name)
        if value is None:
            raise MissingNative(name)
        return value


class SingleQubitNatives(NativeContainer):
    """Container with the native single-qubit gates acting on a specific
    qubit."""

    RX: Native | None = None
    """Pulse to drive the qubit from state 0 to state 1."""
    RX90: Native | None = None
    """Pulse to drive the qubit from state 0 to state +"""
    RX12: Native | None = None
    """Pulse to drive to qubit from state 1 to state 2."""
    MZ: Native | None = None
    """Measurement pulse."""

    # shortcut: the unused ``CP`` (coupler pulse) native was removed, but older
    # platforms still serialize it. Drop it on load, remove once platforms are updated.
    @model_validator(mode="before")
    @classmethod
    def _drop_cp(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k != "CP"}
        return data

    def R(self, theta: float = np.pi, phi: float = 0.0) -> PulseSequence:
        """Create a sequence for single-qubit rotation.

        ``theta`` will be the angle of the rotation, while ``phi`` the angle that the
        rotation axis forms with x axis.
        """
        if self.RX90 is not None:
            return rotation(self.RX90(), theta, phi, rx90=True)
        assert self.RX is not None
        return rotation(self.RX(), theta, phi)


_LEGACY_TWO_QUBIT = ("CZ", "CNOT", "iSWAP")


class TwoQubitNatives(dict[str, Native]):
    """Native gates acting on a pair of qubits, by label.

    Labels are free: qibolab gives them no meaning, only the compiler rules do
    (e.g. :func:`qibolab._core.compilers.default.cz_rule` plays ``"CZ"``).
    """

    # shortcut: a subclass instead of a plain ``dict[str, Native]`` only to provide the
    # legacy attribute access below. pydantic cannot validate a dict subclass on its
    # own, so this hook validates a plain dict and wraps it. Remove the class, the hook
    # and the attribute access together.
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        # ``null`` entries, written by older platforms, are dropped
        return core_schema.no_info_after_validator_function(
            lambda d: cls({k: v for k, v in d.items() if v is not None}),
            handler(dict[str, Native | None]),
        )

    def __getattr__(self, name: str) -> Native | None:
        # shortcut: legacy attribute access, remove once callers use ``natives["CZ"]``
        if name in _LEGACY_TWO_QUBIT:
            warnings.warn(
                f"`natives.{name}` is deprecated, use `natives.get({name!r})`.",
                FutureWarning,
                stacklevel=2,
            )
            return self.get(name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        # shortcut: legacy attribute writes would be lost, remove with the class
        raise AttributeError(f"Use natives[{name!r}] = ... to set a two-qubit native.")
