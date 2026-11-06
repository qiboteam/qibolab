"""Configuration for various components.

These represent the minimal needed configuration that needs to be
exposed to users. Specific definitions of components can expose more,
and that can be used in any troubleshooting or debugging purposes by
users, but in general any user tool should try to depend only on the
configuration defined by these classes.
"""

from functools import reduce
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, NonNegativeFloat

from ..serialize import Model, NdArray, eq
from .filters import Filter

__all__ = [
    "AcquisitionConfig",
    "BuiltinConfig",
    "ChannelConfig",
    "Config",
    "Configs",
    "DcConfig",
    "IqConfig",
    "LogConfig",
    "MixerOffsetConfig",
    "OscillatorConfig",
]


class Config(Model):
    """Configuration values depot."""


Configs = dict[str, Config]
"""Configuration database."""


class ChannelConfig(Config):
    """Configuration shared by channels playing pulses."""

    latency: NonNegativeFloat = 0.0
    """Time [ns] by which everything played on the channel is postponed.

    It compensates lines that reach the qubit at different times, so only differences
    between latencies matter. It is applied with the delay resolution of the instrument.
    Readouts are played on acquisition channels, so they are not postponed by the
    latency of their probe channel.
    """


class DcConfig(ChannelConfig):
    """Configuration for a channel that can be used to send DC pulses (i.e.
    just envelopes without modulation)."""

    kind: Literal["dc"] = "dc"

    offset: float
    """DC offset/bias of the channel."""
    filters: list[Filter] = Field(default_factory=list)
    """List of filters."""

    @property
    def feedback(self) -> list[float]:
        feedback_coeff = [i.feedback for i in self.filters if i is not None]
        return reduce(np.convolve, feedback_coeff, [1])

    @property
    def feedforward(self) -> list[float]:
        feedforward_coeff = [i.feedforward for i in self.filters if i is not None]
        if len(feedforward_coeff) == 0:
            return []
        return reduce(np.convolve, feedforward_coeff)


class OscillatorConfig(Config):
    """Configuration for an oscillator."""

    kind: Literal["oscillator"] = "oscillator"

    frequency: float
    power: float


class MixerOffsetConfig(Config):
    """Per-port IQ mixer DC offsets for LO-leakage suppression.

    A single mixer is shared by all channels on the same RF port, so these
    frequency-independent offsets are defined once per port.
    """

    kind: Literal["mixer-offset"] = "mixer-offset"

    offset_i: float = 0.0
    """DC offset applied to the I component [mV], to suppress LO leakage."""
    offset_q: float = 0.0
    """DC offset applied to the Q component [mV], to suppress LO leakage."""


class IqConfig(ChannelConfig):
    """Per-channel IQ modulation configuration.

    Holds the carrier frequency of the channel together with the frequency-dependent
    sideband corrections.
    """

    kind: Literal["iq"] = "iq"

    frequency: float
    """The carrier frequency of the channel."""
    scale_q: float = 1.0
    """a dimensionless ratio equal to the Q-channel amplitude divided by the I-channel
    amplitude, correcting I-Q amplitude imbalance."""
    phase_q: float = 0.0
    """Phase offset of the Q channel [rad], correcting I-Q phase imbalance."""


class AcquisitionConfig(Config):
    """Configuration for acquisition channel.

    Currently, in qibolab, acquisition channels are FIXME:
    """

    kind: Literal["acquisition"] = "acquisition"

    delay: float
    """Delay between readout pulse start and acquisition start."""
    smearing: float
    """FIXME:"""

    # FIXME: this is temporary solution to deliver the information to drivers
    # until we make acquisition channels first class citizens in the sequences
    # so that each acquisition command carries the info with it.
    threshold: float | None = None
    """Signal threshold for discriminating ground and excited states."""
    iq_angle: float | None = None
    """Signal angle in the IQ-plane for disciminating ground and excited
    states."""
    kernel: Annotated[NdArray | None, Field(repr=False)] = None
    """Complex integration weights :math:`k_n`, one per sample :math:`n` of the
    acquisition window.

    They are applied to the samples :math:`s_n` of the baseband signal (the one returned
    by :attr:`AcquisitionType.RAW`) as :math:`\\sum_n k_n s_n`.
    """

    def __eq__(self, other) -> bool:
        return eq(self, other)


class LogConfig(Config):
    """Configuration for logging."""

    kind: Literal["log"] = "log"

    path: Path


BuiltinConfig = (
    DcConfig
    | MixerOffsetConfig
    | OscillatorConfig
    | IqConfig
    | AcquisitionConfig
    | LogConfig
)
