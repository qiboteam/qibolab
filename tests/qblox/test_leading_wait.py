from qibolab._core.execution_parameters import ExecutionParameters
from qibolab._core.instruments.qblox.q1asm.ast_ import Play, Wait, WaitSync
from qibolab._core.instruments.qblox.sequence.sequence import compile
from qibolab._core.pulses import Delay, Gaussian, Pulse
from qibolab._core.sequence import PulseSequence


def _instructions(sequence):
    options = ExecutionParameters(nshots=1, relaxation_time=100)
    compiled = compile(
        PulseSequence(sequence), [], options, sampling_rate=1.0, merged_vzs=True
    )
    return [line.instruction for line in compiled["ch1"].program.lines]


PULSE = Pulse(duration=40, amplitude=0.5, envelope=Gaussian(rel_sigma=0.2))


def test_short_leading_wait_is_played_by_wait_sync():
    instructions = _instructions([("ch1", Delay(duration=2)), ("ch1", PULSE)])
    syncs = [i for i in instructions if isinstance(i, WaitSync)]
    assert [s.duration for s in syncs] == [6]
    # the play follows the sync directly, with no wait shorter than 4 ns in between
    after = instructions[instructions.index(syncs[0]) + 1]
    assert isinstance(after, Play)


def test_long_leading_wait_is_kept():
    instructions = _instructions([("ch1", Delay(duration=10)), ("ch1", PULSE)])
    [sync] = [i for i in instructions if isinstance(i, WaitSync)]
    assert sync.duration == 4
    assert isinstance(instructions[instructions.index(sync) + 1], Wait)


def test_delay_is_rounded():
    instructions = _instructions([("ch1", Delay(duration=6.6)), ("ch1", PULSE)])
    [sync] = [i for i in instructions if isinstance(i, WaitSync)]
    wait = instructions[instructions.index(sync) + 1]
    assert isinstance(wait, Wait) and wait.duration == 7
