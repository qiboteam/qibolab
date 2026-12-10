import os

from pydantic import TypeAdapter

from ..components import (
    AcquisitionChannel,
    AcquisitionConfig,
    Channel,
    Config,
    DcChannel,
    DcConfig,
    IqChannel,
    IqConfig,
    MixerOffsetConfig,
    OscillatorConfig,
)
from ..identifier import ChannelId, QubitPairId
from ..native import Native, SingleQubitNatives, TwoQubitNatives
from ..parameters import NativeGates, Parameters, Settings
from ..pulses import Acquisition, Pulse, Readout, Rectangular
from ..qubits import Qubit
from .components import Hardware
from .load import _evaluate_path, load_hardware
from .platform import PARAMETERS

__all__ = ["initialize_parameters"]


def _gate_channel(qubit: Qubit, gate: str) -> ChannelId | None:
    """Default channel that a native gate plays on."""
    if gate in ("RX", "RX90"):
        return qubit.drive
    if gate == "RX12":
        return qubit.drive_extra[(1, 2)]
    if gate == "MZ":
        return qubit.acquisition
    if gate == "CP":
        return qubit.flux


def _gate_sequence(qubit: Qubit, gate: str) -> Native:
    """Default sequence corresponding to a native gate."""
    channel = _gate_channel(qubit, gate)
    pulse = Pulse(duration=0, amplitude=0, envelope=Rectangular())
    assert channel is not None
    if gate != "MZ":
        return Native([(channel, pulse)])

    return Native(
        [(channel, Readout(acquisition=Acquisition(duration=0), probe=pulse))]
    )


def _native_builder(qubit: Qubit, natives: set[str]) -> SingleQubitNatives:
    """Build default native gates for a given qubit."""
    return SingleQubitNatives(
        **{
            gate: _gate_sequence(qubit, gate)
            for gate in SingleQubitNatives.model_fields.keys() & natives
        }
    )


def _channel_config(id: ChannelId, channel: Channel) -> dict[ChannelId, Config]:
    """Default configs correspondign to a channel."""
    if isinstance(channel, DcChannel):
        return {id: DcConfig(offset=0)}
    if isinstance(channel, AcquisitionChannel):
        return {id: AcquisitionConfig(delay=0, smearing=0)}
    if isinstance(channel, IqChannel):
        configs = {id: IqConfig(frequency=0)}
        if channel.lo is not None:
            configs[channel.lo] = OscillatorConfig(frequency=0, power=0)
        if channel.mixer is not None:
            configs[channel.mixer] = MixerOffsetConfig()
        return configs
    return {id: Config()}


def initialize_parameters(
    hardware: Hardware,
    natives: set[str] | None = None,
    pairs: list[str] | None = None,
) -> Parameters:
    """Generates default ``Parameters`` for a given hardware configuration."""
    natives = set(natives if natives is not None else ())
    unknown = natives - SingleQubitNatives.model_fields.keys()
    if unknown:
        raise ValueError(
            f"Natives {sorted(unknown)} are not single-qubit gates. Two-qubit gates are"
            " not initialized: declare the pairs with `pairs`, and create the gates by"
            " calibration."
        )
    configs = {}
    for instrument in hardware.instruments.values():
        if hasattr(instrument, "channels"):
            for id, channel in instrument.channels.items():
                configs |= _channel_config(id, channel)

    single_qubit = {
        q: _native_builder(qubit, natives - {"CP"})
        for q, qubit in hardware.qubits.items()
    }
    coupler = {
        q: _native_builder(qubit, {"CP"}) for q, qubit in hardware.couplers.items()
    }
    two_qubit = {
        TypeAdapter(QubitPairId).validate_python(pair): TwoQubitNatives()
        for pair in (pairs if pairs is not None else ())
    }

    native_gates = NativeGates(
        single_qubit=single_qubit, coupler=coupler, two_qubit=two_qubit
    )

    return Parameters(settings=Settings(), configs=configs, native_gates=native_gates)


def reset_parameters(
    name: str | os.PathLike[str],
    natives: set[str] | None = None,
    pairs: list[str] | None = None,
) -> None:
    """Reset parameters to default values."""
    hardware = load_hardware(name)
    parameters = initialize_parameters(hardware, natives=natives, pairs=pairs)
    parameters_path = _evaluate_path(name) / PARAMETERS
    parameters_path.write_text(parameters.model_dump_json(indent=2))
