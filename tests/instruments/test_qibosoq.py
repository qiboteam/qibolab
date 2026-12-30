import pytest

pytest.importorskip("qibosoq")

from qibolab._core.components import IqChannel, IqConfig
from qibolab._core.instruments.qibosoq.convert import convert
from qibolab._core.pulses import Delay, Gaussian, Pulse, VirtualZ
from qibolab._core.sequence import PulseSequence


def start_delays(sequence: PulseSequence) -> list[float]:
    channels = {ch: IqChannel(path=str(i)) for i, ch in enumerate(sequence.channels)}
    configs = dict.fromkeys(channels, IqConfig(frequency=5e9))
    return [p["start_delay"] for p in convert(sequence, 1.0, channels, configs)]


@pytest.mark.parametrize("vzs", [0, 1, 2])
def test_virtualz_keeps_start_delay(vzs: int):
    def pulse():
        return Pulse(duration=40, amplitude=0.5, envelope=Gaussian(rel_sigma=0.2))

    first, second = "0/drive", "1/drive"
    sequence = PulseSequence(
        [(first, pulse()), (first, Delay(duration=100))]
        + [(first, VirtualZ(phase=0.1)) for _ in range(vzs)]
        + [(first, pulse()), (second, Delay(duration=200)), (second, pulse())]
    )

    # in us, relative to the start of the previous pulse
    assert start_delays(sequence) == pytest.approx([0.0, 0.14, 0.06])
