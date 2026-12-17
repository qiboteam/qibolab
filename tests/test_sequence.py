from copy import deepcopy

import numpy as np
import pytest
from pydantic import TypeAdapter

from qibolab._core.pulses import (
    Acquisition,
    Align,
    Conditional,
    Delay,
    Drag,
    Gaussian,
    Pulse,
    Readout,
    Rectangular,
    VirtualZ,
)
from qibolab._core.sequence import ALIGN, PulseSequence


def test_init():
    sequence = PulseSequence()
    assert len(sequence) == 0


def test_init_with_iterable():
    sc = "some/probe"
    oc = "other/drive"
    c5 = "5/drive"
    seq = PulseSequence(
        [
            (sc, p)
            for p in [
                Pulse(duration=20, amplitude=0.1, envelope=Gaussian(rel_sigma=3)),
                Pulse(duration=30, amplitude=0.5, envelope=Gaussian(rel_sigma=3)),
            ]
        ]
        + [(oc, Pulse(duration=40, amplitude=0.2, envelope=Gaussian(rel_sigma=3)))]
        + [
            (c5, p)
            for p in [
                Pulse(duration=45, amplitude=1.0, envelope=Gaussian(rel_sigma=3)),
                Pulse(duration=50, amplitude=0.7, envelope=Gaussian(rel_sigma=3)),
                Pulse(duration=60, amplitude=-0.65, envelope=Gaussian(rel_sigma=3)),
            ]
        ]
    )

    assert len(seq) == 6
    assert set(seq.channels) == {sc, oc, c5}
    assert len(list(seq.channel(sc))) == 2
    assert len(list(seq.channel(oc))) == 1
    assert len(list(seq.channel(c5))) == 3


def test_serialization():
    sp = "some/probe"
    sa = "some/acquisition"
    od = "other/drive"
    of = "other/flux"

    seq = PulseSequence(
        [
            (sp, Delay(duration=10)),
            (sa, Delay(duration=20)),
            (of, Pulse(duration=10, amplitude=1, envelope=Rectangular())),
            (od, VirtualZ(phase=0.6)),
            (od, Pulse(duration=10, amplitude=1, envelope=Rectangular())),
            (sp, Pulse(duration=100, amplitude=0.3, envelope=Gaussian(rel_sigma=0.1))),
            (sa, Acquisition(duration=150)),
        ]
    )

    aslist = TypeAdapter(PulseSequence).dump_python(seq)
    assert PulseSequence.load(aslist) == seq


def test_durations():
    sequence = PulseSequence()
    sequence.append(("ch1/probe", Delay(duration=20)))
    sequence.append(
        ("ch1/probe", Pulse(duration=1000, amplitude=0.9, envelope=Rectangular()))
    )
    sequence.append(
        (
            "ch2/drive",
            Pulse(duration=40, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
        )
    )
    assert sequence.channel_duration("ch1/probe") == 20 + 1000
    assert sequence.channel_duration("ch2/drive") == 40
    assert sequence.duration == 20 + 1000

    sequence.append(
        ("ch2/drive", Pulse(duration=1200, amplitude=0.9, envelope=Rectangular()))
    )
    assert sequence.duration == 40 + 1200


def test_concatenate():
    p1 = Pulse(duration=40, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    sequence1 = PulseSequence([("ch1", p1)])
    p2 = Pulse(duration=60, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    sequence2 = PulseSequence([("ch2", p2)])

    sequence1.concatenate(sequence2)
    assert set(sequence1.channels) == {"ch1", "ch2"}
    assert len(list(sequence1.channel("ch1"))) == 1
    assert len(list(sequence1.channel("ch2"))) == 1
    assert sequence1.duration == 60

    sequence3 = PulseSequence(
        [
            (
                "ch2",
                Pulse(duration=80, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
            (
                "ch3",
                Pulse(
                    duration=100, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)
                ),
            ),
        ]
    )

    sequence1.concatenate(sequence3)
    assert sequence1.channels == {"ch1", "ch2", "ch3"}
    assert len(list(sequence1.channel("ch1"))) == 1
    assert len(list(sequence1.channel("ch2"))) == 2
    assert len(list(sequence1.channel("ch3"))) == 2
    assert isinstance(next(iter(sequence1.channel("ch3"))), Delay)
    assert sequence1.duration == 60 + 100
    assert sequence1.channel_duration("ch1") == 40
    assert sequence1.channel_duration("ch2") == 60 + 80
    assert sequence1.channel_duration("ch3") == 60 + 100

    # Check order preservation, even with various channels
    vz = VirtualZ(phase=0.1)
    s1 = PulseSequence([("a", p1), ("b", vz)])
    s2 = PulseSequence([("a", vz), ("a", p2)])
    s1.concatenate(s2)
    assert isinstance(s1[0][1], Pulse)
    assert s1[0][0] == "a"
    assert isinstance(s1[1][1], VirtualZ)
    assert s1[1][0] == "b"
    assert isinstance(s1[2][1], VirtualZ)
    assert s1[2][0] == "a"
    assert isinstance(s1[3][1], Pulse)
    assert s1[3][0] == "a"

    # Check aliases
    sa1 = deepcopy(s1)
    sc1 = deepcopy(s1)
    sa1 <<= s2
    sc1.concatenate(s2)
    assert sa1 == sc1
    assert sc1 == s1 << s2


def test_juxtapose():
    p1 = Pulse(duration=40, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    sequence1 = PulseSequence([("ch1", p1)])
    p2 = Pulse(duration=60, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    sequence2 = PulseSequence([("ch2", p2)])

    sequence1.juxtapose(sequence2)
    assert set(sequence1.channels) == {"ch1", "ch2"}
    assert len(list(sequence1.channel("ch1"))) == 1
    assert len(list(sequence1.channel("ch2"))) == 2
    assert sequence1.duration == 40 + 60
    channel, delay = sequence1[1]
    assert channel == "ch2"
    assert isinstance(delay, Delay)
    assert delay.duration == 40

    sequence3 = PulseSequence(
        [
            (
                "ch2",
                Pulse(duration=80, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
            (
                "ch3",
                Pulse(
                    duration=100, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)
                ),
            ),
        ]
    )

    sequence1.juxtapose(sequence3)
    assert sequence1.channels == {"ch1", "ch2", "ch3"}
    assert len(list(sequence1.channel("ch1"))) == 2
    assert len(list(sequence1.channel("ch2"))) == 3
    assert len(list(sequence1.channel("ch3"))) == 2
    assert isinstance(next(iter(sequence1.channel("ch3"))), Delay)
    assert sequence1.duration == 40 + 60 + 100
    assert sequence1.channel_duration("ch1") == 40 + 60
    assert sequence1.channel_duration("ch2") == 40 + 60 + 80
    assert sequence1.channel_duration("ch3") == 40 + 60 + 100
    delay = next(iter(sequence1.channel("ch3")))
    assert isinstance(delay, Delay)
    assert delay.duration == 100

    # Check order preservation, even with various channels
    vz = VirtualZ(phase=0.1)
    s1 = PulseSequence([("a", p1), ("b", vz)])
    s2 = PulseSequence([("a", vz), ("a", p2)])
    s1.juxtapose(s2)
    target_channels = ["a", "b", "b", "a", "a"]
    target_pulse_types = [Pulse, VirtualZ, Delay, VirtualZ, Pulse]
    for i, (channel, pulse) in enumerate(s1):
        assert channel == target_channels[i]
        assert isinstance(pulse, target_pulse_types[i])


def test_pipe():
    p1 = Pulse(duration=40, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    s1 = PulseSequence([("ch1", p1)])
    p2 = Pulse(duration=60, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    s2 = PulseSequence([("ch2", p2)])

    # |= inserts an Align marker before appending other
    s1_ior = deepcopy(s1)
    s1_ior |= s2
    assert s1_ior[1] == (ALIGN, Align(channels=("ch1", "ch2")))
    compiled = s1_ior.align_to_delays()
    assert not any(isinstance(p, Align) for _, p in compiled)
    assert compiled.channels == {"ch1", "ch2"}
    assert compiled.channel_duration("ch1") == 40
    assert compiled.channel_duration("ch2") == 40 + 60
    assert compiled.duration == 40 + 60

    # | does not modify the original
    s1_or = s1 | s2
    assert s1 == PulseSequence([("ch1", p1)])
    assert s1_or.align_to_delays() == compiled

    # with shared channels: all ``self'' channels are synced before appending ``other''
    p3 = Pulse(duration=20, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    p4 = Pulse(duration=80, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    p5 = Pulse(duration=50, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    p6 = Pulse(duration=30, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1))
    s3 = PulseSequence([("ch1", p3), ("ch2", p4)])
    s4 = PulseSequence([("ch1", p5), ("ch2", p6)])
    s3 |= s4
    compiled2 = s3.align_to_delays()
    assert compiled2.channel_duration("ch1") == 20 + 60 + 50  # 60 is from delay
    assert compiled2.channel_duration("ch2") == 80 + 30
    assert compiled2.duration == 130


def test_copy():
    sequence = PulseSequence(
        [
            (
                "ch1",
                Pulse(duration=40, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
            (
                "ch2",
                Pulse(duration=60, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
            (
                "ch2",
                Pulse(duration=80, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
        ]
    )

    sequence_copy = sequence.copy()
    assert isinstance(sequence_copy, PulseSequence)
    assert sequence_copy == sequence

    sequence_copy.append(
        (
            "ch3",
            Pulse(duration=100, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
        )
    )
    assert "ch3" not in sequence


def test_align_to_delay():
    sequence = PulseSequence(
        [
            (
                "ch1",
                Pulse(duration=40, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
            (
                "ch1",
                Delay(duration=20),
            ),
            (
                "ch1",
                Pulse(duration=40, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
            (
                "ch2",
                Pulse(duration=60, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
            (
                "ch2",
                Pulse(duration=80, amplitude=0.9, envelope=Drag(rel_sigma=0.2, beta=1)),
            ),
        ]
    )
    sequence.align(["ch1", "ch2"])
    sequence.append(
        (
            "ch1",
            Pulse(duration=20, amplitude=0.1, envelope=Gaussian(rel_sigma=3)),
        )
    )
    sequence.append(
        (
            "ch2",
            Pulse(duration=30, amplitude=0.1, envelope=Gaussian(rel_sigma=3)),
        )
    )

    delay_sequence = sequence.align_to_delays()
    assert len(delay_sequence) == len(sequence)
    for (ch1, p1), (ch2, p2) in zip(sequence[:5], delay_sequence[:5]):
        assert ch1 == ch2
        assert p1 is p2
    assert delay_sequence[5] == ("ch1", Delay(duration=40))
    for (ch1, p1), (ch2, p2) in zip(sequence[6:], delay_sequence[6:]):
        assert ch1 == ch2
        assert p1 is p2
    # assert that pulses after align start simultaneously
    sequence_without_last = delay_sequence[:-2]
    ch1_start = sequence_without_last.channel_duration("ch1")
    ch2_start = sequence_without_last.channel_duration("ch2")
    assert ch1_start == ch2_start


def test_trim():
    p = Pulse(duration=40, amplitude=0.9, envelope=Rectangular())
    d = Delay(duration=10)
    vz = VirtualZ(phase=0.1)
    sequence = PulseSequence(
        [
            ("a", p),
            ("a", d),
            ("b", d),
            ("b", d),
            ("c", d),
            ("c", p),
            ("d", p),
            ("d", vz),
        ]
    )
    trimmed = sequence.trim()
    # the final delay is dropped
    assert len(list(trimmed.channel("a"))) == 1
    # only delays, all dropped
    assert len(list(trimmed.channel("b"))) == 0
    # initial delay is kept
    assert len(list(trimmed.channel("c"))) == 2
    # the order is preserved
    assert isinstance(next(iter(trimmed.channel("d"))), Pulse)


def test_acquisitions():
    probe = Pulse(duration=10, amplitude=1, envelope=Rectangular())
    acq = Acquisition(duration=10)
    sequence = PulseSequence.load(
        [
            ("1/drive", VirtualZ(phase=0.7)),
            ("1/probe", Delay(duration=15)),
            ("1/acquisition", Delay(duration=20)),
            ("1/probe", probe),
            ("1/acquisition", acq),
            ("1/flux", probe),
        ]
    )
    acqs = sequence.acquisitions
    assert len(acqs) == 1
    assert acqs[0][1] is acq


def test_readouts():
    probe = Pulse(duration=10, amplitude=1, envelope=Rectangular())
    acq = Acquisition(duration=10)
    sequence = PulseSequence([("1/acquisition", Readout(probe=probe, acquisition=acq))])
    assert len(sequence) == 1
    ro = sequence[0][1]
    assert isinstance(ro, Readout)
    assert ro.duration == acq.duration
    assert ro.id == acq.id

    sequence = PulseSequence(
        [
            ("1/drive", VirtualZ(phase=0.7)),
            ("1/acquisition", Delay(duration=20)),
            ("1/acquisition", Readout(probe=probe, acquisition=acq)),
            ("1/flux", probe),
        ]
    )
    assert len(sequence) == 4
    assert len(sequence.acquisitions) == 1
    assert isinstance(sequence.acquisitions[0][1], Readout)

    aslist = TypeAdapter(PulseSequence).dump_python(sequence)
    assert PulseSequence.load(aslist) == sequence


def test_phases_collect(rng: np.random.Generator) -> None:
    """Compare a sequence of individual phases after collection.

    Since the virtual rotations are the only elements present in the sequence, we expect
    them to be collected in a single rotation, equal to the sum.
    """
    phases = rng.random(10)
    phases_seq = PulseSequence([("ch", VirtualZ(phase=ph)) for ph in phases])
    collected = phases_seq.collect_vzs()
    event = collected[0][1]
    assert isinstance(event, VirtualZ)
    assert pytest.approx(event.phase) == np.sum(phases)


def test_phases_blocks_collect(rng: np.random.Generator) -> None:
    """Compare blocks of phases after collection.

    Similar to the former test, :func:`test_phases_collect`, but in this case multiple
    segments are present, separated by pulses' execution. Which act as a barrier for the
    phase collection.
    """
    phases_blocks = [rng.random(n) for n in (5, 3, 8)]
    blocks_seqs = (
        (("ch", VirtualZ(phase=ph)) for ph in phases) for phases in phases_blocks
    )
    pulse_seq = [("ch", Pulse(duration=10, amplitude=0.1, envelope=Rectangular()))]
    phases_blocks_seq = PulseSequence(
        [ev for block in blocks_seqs for subseq in (block, pulse_seq) for ev in subseq]
    )
    blocks_collected = phases_blocks_seq.collect_vzs()
    for i, phases in enumerate(phases_blocks):
        vz = blocks_collected[2 * i][1]
        assert isinstance(vz, VirtualZ)
        assert pytest.approx(vz.phase) == phases.sum()


def test_relative_phases_to_vzs(rng: np.random.Generator) -> None:
    """Compare phase values after relative phases to virtual rotations conversion.

    Each relative phase gets compiled into two different phase rotations, before and
    after the pulse execution, to change the reference frame only for that individual
    operation.
    """
    phases = rng.random(10)
    seq = PulseSequence(
        [
            (
                f"ch{i}",
                Pulse(
                    duration=10,
                    amplitude=0.1,
                    envelope=Rectangular(),
                    relative_phase=ph,
                ),
            )
            for i, ph in enumerate(phases)
        ]
    )
    vzs_seq = seq.to_vzs()
    forward: list[float] = []
    backward: list[float] = []
    for i in range(10):
        pre, pulse, post = vzs_seq[3 * i : 3 * (i + 1)]
        assert pre[0] == post[0] == pulse[0] == f"ch{i}"
        assert isinstance(pre[1], VirtualZ)
        forward.append(pre[1].phase)
        assert isinstance(pulse[1], Pulse)
        assert pytest.approx(pulse[1].relative_phase) == 0
        assert isinstance(post[1], VirtualZ)
        backward.append(post[1].phase)

    assert pytest.approx(forward) == phases == pytest.approx(-np.array(backward))


def test_relative_phases_to_collected_vzs(rng: np.random.Generator) -> None:
    """Compare phase values after relative phases expansion and collection.

    Similar to the former test, :func:`test_relative_phases_to_vzs`, but this takes
    place on a single channel, to be able to benchmark a successive virtual rotations
    collection process.
    """
    phases = rng.random(10)
    seq = PulseSequence(
        [
            (
                "ch",
                Pulse(
                    duration=10,
                    amplitude=0.1,
                    envelope=Rectangular(),
                    relative_phase=ph,
                ),
            )
            for ph in phases
        ]
    )

    collected_vzs_seq = seq.to_vzs().collect_vzs()
    collected_phases: list[float] = []
    for i in range(10):
        vz, pulse = collected_vzs_seq[2 * i : 2 * (i + 1)]
        assert vz[0] == pulse[0] == "ch"
        assert isinstance(vz[1], VirtualZ)
        collected_phases.append(vz[1].phase)
        assert isinstance(pulse[1], Pulse)
        assert pytest.approx(pulse[1].relative_phase) == 0

    assert pytest.approx(collected_phases) == np.diff(phases, prepend=0.0)
    assert isinstance(collected_vzs_seq[-1][1], VirtualZ)
    assert pytest.approx(collected_vzs_seq[-1][1].phase) == -phases[-1]


def test_vzs_to_relative_phases(rng: np.random.Generator) -> None:
    """Compare phase values after virtual rotations to relative phases conversion.

    First compare multiple ones on different channels, than on a single one. The two
    cases are distinct, since the virtual rotations are intended to be accumulated on a
    channel.
    """
    phases = rng.random(10)
    seq = PulseSequence(
        [
            (f"ch{i}", ev)
            for i, ph in enumerate(phases)
            for ev in (
                VirtualZ(phase=ph),
                Pulse(duration=10, amplitude=0.1, envelope=Rectangular()),
            )
        ]
    )
    relph_seq = seq.to_relative_phases()
    for ph, ev in zip(phases, relph_seq):
        assert isinstance(ev[1], Pulse)
        assert pytest.approx(ev[1].relative_phase) == ph

    seq = PulseSequence(
        [
            ("ch", ev)
            for ph in phases
            for ev in (
                VirtualZ(phase=ph),
                Pulse(duration=10, amplitude=0.1, envelope=Rectangular()),
            )
        ]
    )
    relph_1ch_seq = seq.to_relative_phases()
    for ph, ev in zip(np.add.accumulate(phases), relph_1ch_seq):
        assert isinstance(ev[1], Pulse)
        assert pytest.approx(ev[1].relative_phase) == ph


def _conditional_sequence() -> tuple[PulseSequence, Conditional]:
    """A reset round: the conditional element is decided by ``seq[0]``."""
    readout = Readout.from_probe(
        Pulse(duration=1000, amplitude=0.1, envelope=Rectangular())
    )
    pulse = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    cond = Conditional(pulses=[pulse, Delay(duration=8)], acquisition="q0/acquisition")
    seq = PulseSequence(
        [
            ("q0/acquisition", readout),
            ("q0/drive", Delay(duration=1400)),
            ("q0/drive", VirtualZ(phase=0.3)),
            ("q0/drive", cond),
        ]
    )
    return seq, cond


def test_conditional_sequence():
    seq, cond = _conditional_sequence()
    assert seq.channel_duration("q0/drive") == 1400 + cond.duration
    # not an acquisition, though depending on one
    assert [ch for ch, _ in seq.acquisitions] == [cond.acquisition]
    assert seq.conditional_to_acquisition() == {cond.id: seq[0][1].id}

    # the reference survives serialization and renewed identifiers
    aslist = TypeAdapter(PulseSequence).dump_python(seq)
    loaded = PulseSequence.load(aslist)
    assert loaded == seq
    renewed = PulseSequence([(ch, p.new()) for ch, p in seq])
    for new in (loaded, renewed):
        assert new.conditional_to_acquisition() == {new[3][1].id: new[0][1].id}


def test_conditional_to_acquisition():
    """The last acquisition ending before the Conditional starts decides it."""
    seq, cond = _conditional_sequence()
    readout = seq[0][1]
    # the order of the sequence across channels is irrelevant
    swapped = PulseSequence(seq[1:] + seq[:1])
    assert swapped.conditional_to_acquisition() == {cond.id: readout.id}

    # an acquisition ending after the start does not count, one ending before does
    later = Acquisition(duration=500)
    repeated = seq + [
        ("q0/acquisition", later),
        ("q0/drive", Delay(duration=200)),
        ("q0/drive", cond.new()),
    ]
    assert list(repeated.conditional_to_acquisition().values()) == [
        readout.id,
        later.id,
    ]

    # the acquisition has to end before the Conditional starts, in the same sequence
    early = PulseSequence([("q0/drive", cond), ("q0/acquisition", readout)])
    for invalid in (early, PulseSequence(seq[1:])):
        with pytest.raises(ValueError, match="ends before"):
            invalid.conditional_to_acquisition()


def test_conditional_phases():
    """The frame phase applies to the conditional pulses as well."""
    seq, _ = _conditional_sequence()

    relph = seq.to_relative_phases()[-1][1]
    assert isinstance(relph, Conditional)
    assert pytest.approx(relph.pulses[0].relative_phase) == 0.3
    assert isinstance(relph.pulses[1], Delay)

    # the conditional element delimits a rotations block, as a pulse would do
    collected = seq.collect_vzs()
    assert [type(p) for _, p in collected][-2:] == [VirtualZ, Conditional]
