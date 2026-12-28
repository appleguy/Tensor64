import pytest
from codesign.event_sim.v6_consumer_hook import ByDown, Consumer


class Clock:
    wire={512: 42}
    def carry(self,band,n):
        return (2,3,999,4)


def test_idle_and_signed_active_replace_consumer_only():
    idle=(100,)*112
    delta=(-7,)*112
    timed=Consumer(idle,delta)(Clock(),288)
    assert timed.consume[0]==100
    assert timed.carry(0,512)==(2,3,93,4)
    assert timed.wire[512]==42


def test_reject_invalid_or_nonphysical_values():
    with pytest.raises(ValueError):
        Consumer((1,)*111,(0,)*111)
    with pytest.raises(ValueError):
        Consumer((1,)*112,(-1,)*112)
    with pytest.raises(ValueError):
        Consumer((1,)*112,(0,)*112)(Clock(),999)


def test_down_family_selects_independent_prices():
    q4=Consumer((100,)*112,(0,)*112)
    q6=Consumer((130,)*112,(0,)*112)
    prices=ByDown(q4,q6)
    assert prices(Clock(),288).consume[0]==100
    assert prices(Clock(),420).consume[0]==130


def test_active_delta_only_applies_to_matched_transfer_size():
    c=Consumer((100,)*112,(7,)*112,(512,)*112)(Clock(),288)
    assert c.carry(0,512)[2]==107
    assert c.carry(0,256)[2]==100
