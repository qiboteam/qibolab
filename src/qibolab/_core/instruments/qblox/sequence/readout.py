from qibolab._core.pulses import Readout

__all__ = []


class QbloxReadout(Readout):
    """Readout, with the time of flight of its channel."""

    time_of_flight: float
    """Delay in ns between probe start and acquisition start.

    It postpones the acquisition, without being part of :attr:`duration`.
    """
