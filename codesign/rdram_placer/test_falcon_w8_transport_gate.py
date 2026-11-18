import pytest

from codesign.rdram_placer.falcon_w8_transport_gate import byte_budget, independent_budget


def test_byte_budget_floors_fractional_byte():
    assert byte_budget(7, 750) == 5
    with pytest.raises(ValueError):
        byte_budget(7, 0)


def test_independent_paths_limit_cart_by_capacity_and_time():
    assert independent_budget(90, 8, 64, 20, 24, 750) == dict(
        max_total_bytes=41, shortfall_bytes=49, usable_cart_to_pi_bytes=15, usable_sd_bytes=18)
    assert independent_budget(30, 8, 7, 400, 32, 750) == dict(
        max_total_bytes=39, shortfall_bytes=0, usable_cart_to_pi_bytes=7, usable_sd_bytes=24)
