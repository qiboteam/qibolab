Conditional reset
=================

A qubit can be reset by waiting several times its :math:`T_1`, which is what
``relaxation_time`` does. A conditional reset (also called active or fast reset) is much
faster. It measures the qubit, and if the outcome is 1 it plays a :math:`\pi` pulse to
bring the qubit back to :math:`|0\rangle`.

Qibolab expresses this with a :class:`qibolab.Conditional` element, placed on the
drive channel. It holds the readout and the pulses to play, and names the acquisition
channel of the readout:

.. code-block:: python

    Conditional(
        readout=readout,
        pulses=[Delay(duration=WAIT), pi],
        acquisition="0/acquisition",
    )

The readout plays on ``0/acquisition`` at the start of the element. When it ends,
``pi`` plays if the readout measured :math:`|1\rangle`. Otherwise the drive channel
stays idle for the same duration, so the timing of everything that follows does not
depend on the outcome. The element occupies both channels for its whole duration.


A reset at the start of each shot
---------------------------------

One reset round is a readout, a wait, and the conditional :math:`\pi` pulse. A single
round leaves some residual excitation, so it is usually repeated:

.. testcode:: python

    from qibolab import (
        AcquisitionType,
        Conditional,
        Delay,
        PulseSequence,
        create_platform,
    )

    platform = create_platform("dummy")
    qubit = platform.qubits[0]
    natives = platform.natives.single_qubit[0]
    ((_, pi),) = natives.RX

    WAIT = 2000  # ns, from the end of the readout to the pi pulse
    ROUNDS = 3
    IDLE = 5000  # ns, between the reset and the experiment


    def reset_round():
        ((_, readout),) = natives.MZ()
        return [
            (
                qubit.drive,
                Conditional(
                    readout=readout,
                    pulses=[Delay(duration=WAIT), pi],
                    acquisition=qubit.acquisition,
                ),
            )
        ]


    sequence = PulseSequence()
    for _ in range(ROUNDS):
        sequence |= reset_round()
    sequence |= [(qubit.drive, Delay(duration=IDLE))]

    # the experiment itself
    sequence |= natives.RX.create_sequence()
    sequence |= natives.MZ.create_sequence()

    platform.connect()
    results = platform.execute(
        [sequence],
        nshots=1000,
        relaxation_time=1000,  # ns
        acquisition_type=AcquisitionType.DISCRIMINATION,
    )
    platform.disconnect()

Use ``|`` to concatenate the rounds, as above. Each element starts its pulses after its
own readout, and the driver adds the readout's time of flight, so no delays have to be
placed by hand.

The results contain one entry per readout, including the reset readouts. The
experiment's outcome is the last acquisition in the sequence.

The ``relaxation_time`` is now much shorter than :math:`T_1`. It only has to cover the
trigger of the last readout, see :ref:`conditional-parameters`.


A reset at the end of each shot
-------------------------------

The experiment's final readout can serve as the readout of the first reset round,
which saves one readout per shot:

.. code-block:: text

    experiment -> Conditional(final readout, [Delay(WAIT), pi])
               -> [Conditional(readout, [Delay(WAIT), pi])] x (ROUNDS - 1)

The settle time then goes into ``relaxation_time``. The final readout has to be the
first acquisition of that qubit in the sequence.

If a conditional pulse is skipped, a frame change (:class:`qibolab.VirtualZ`) that
is still pending on that channel is lost. Frames are reset at every shot, so this
only matters if more gates follow the reset on that channel.

.. _conditional-parameters:

Choosing the parameters
-----------------------

Besides a well-calibrated :math:`\pi` pulse and high-fidelity readout, conditional
reset requires calibrating the parameters below. ``WAIT`` is measured from the end of
the readout, the others from its start. ``acq_end`` is the end of the acquisition: time
of flight, plus the probe output latency, plus the acquisition duration. ``probe_end``
is the end of the probe.

.. list-table::
    :header-rows: 1
    :widths: 20 40 40

    * - Parameter
      - How to choose it
      - What happens if it is wrong
    * - ``WAIT``
      - ``max(feedback latency, probe_end + depletion time - acq_end)``, plus a
        small margin.
      - Too short for the latency: the outcome has not arrived yet, so the pulse
        never plays. Too short for the depletion: photons left in the resonator
        shift the qubit frequency, and the :math:`\pi` pulse only partly flips it.
        Too long: a qubit measured as 1 may decay before the pulse, which then
        excites it.
    * - ``ROUNDS``
      - The smallest number that makes the result independent of the previous
        shot.
      - With too few rounds, the outcome depends on how the previous shot ended. Each
        extra round adds another readout and another chance of a false 1.
    * - ``IDLE``
      - Long enough for the qubit and resonator to settle after the last reset
        readout. Increase it until the experiment's result stops changing. For a
        reset at the end of the shot, this time goes into ``relaxation_time``.
      - The qubit has not settled after the readouts, so the preparation error
        depends on the length of the experiment.
    * - ``relaxation_time``
      - Long enough that the last readout's trigger, at ``acq_end`` plus the
        feedback latency, arrives before the next shot starts. For a reset at the
        end of the shot, add the settle time (``IDLE``).
      - The last readout's trigger arrives after the next shot has started, and the
        next reset acts on it.

The depletion time and the feedback latency depend on the device, and are best measured:
scan ``WAIT`` to find where the reset switches on, and then scan the delay between the
end of the probe and the :math:`\pi` pulse, after a few readouts, to find where the
pulse reaches full contrast.

To check the result, measure the excited population after the reset when the previous
shot ended in :math:`|1\rangle` and when it ended in :math:`|0\rangle`. The two should
agree.
