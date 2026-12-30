"""Tests ``pulses.py``."""

import numpy as np
from pydantic import ValidationError
from pytest import approx, raises

from qibolab._core.pulses import (
    Acquisition,
    Conditional,
    Custom,
    Delay,
    Pulse,
    Rectangular,
    VirtualZ,
)
from qibolab._core.pulses.pulse import Readout


def test_virtual_z():
    vz = VirtualZ(phase=-0.3)
    assert vz.duration == 0


def test_readout():
    p = Pulse(duration=5, amplitude=0.9, envelope=Rectangular())
    a = Acquisition(duration=60)
    r = Readout(acquisition=a, probe=p)
    assert r.duration == a.duration
    assert r.id == a.id


def test_conditional():
    p = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    r = Readout.from_probe(Pulse(duration=1000, amplitude=0.1, envelope=Rectangular()))
    c = Conditional(
        readout=r, pulses=[p, Delay(duration=8)], acquisition="0/acquisition"
    )
    assert c.duration == 1048
    assert Conditional.model_validate(c.model_dump()) == c

    new = c.new()
    assert new == c
    assert new.id != c.id
    assert new.pulses[0].id != p.id
    assert new.readout.id != r.id
    assert new.acquisition == c.acquisition

    # only pulses and delays can be conditionally played
    for invalid in (r, VirtualZ(phase=0.1), c):
        with raises(ValidationError):
            Conditional(readout=r, pulses=[invalid], acquisition="0/acquisition")


def test_envelope_waveform_i_q():
    d = 1000
    p = Pulse(duration=d, amplitude=1, envelope=Rectangular())
    assert approx(p.i(1)) == np.ones(d)
    assert approx(p.i(2)) == np.ones(2 * d)
    assert approx(p.q(1)) == np.zeros(d)
    assert approx(p.envelopes(1)) == np.stack([np.ones(d), np.zeros(d)])

    envelope_i = np.cos(np.arange(0, 10, 0.01))
    envelope_q = np.sin(np.arange(0, 10, 0.01))
    custom_shape_pulse = Custom(i_=envelope_i, q_=envelope_q)
    pulse = Pulse(duration=1000, amplitude=1, relative_phase=0, envelope=Rectangular())

    custom_shape_pulse = custom_shape_pulse.model_copy(update={"i_": pulse.i(1)})
    with raises(ValueError):
        custom_shape_pulse.i(samples=10)
    with raises(ValueError):
        custom_shape_pulse.q(samples=10)
