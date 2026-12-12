from fractions import Fraction

import pytest

from codesign.event_sim.operation_model import Op, ScheduleError, Span, simulate


def test_pairwise_slowdown_counts_only_overlap_and_preserves_asymmetry():
    p = Op("p", 10, "pi", memory="pi")
    s = Op("s", 16, "sp_dma", memory="sp_dma", ready=2)
    r = Op("r", 100, "rsp")
    schedule = simulate([p, s, r], slowdown={("sp_dma", "pi"): Fraction(2)})
    assert schedule.spans == {"p": Span(0, 10), "s": Span(2, 22), "r": Span(0, 100)}
    assert schedule.end == 100
    assert schedule.memory_overlap == {("pi",): 2, ("pi", "sp_dma"): 8, ("sp_dma",): 12}
    assert schedule.memory_busy == 22
    assert schedule.busy == {"pi": 10, "sp_dma": 20, "rsp": 100}


def test_uncached_cpu_serializes_against_sp_but_not_cart_or_vectors():
    ops = [
        Op("u", 8, "cpu", memory="cpu_uncached"),
        Op("s", 6, "sp_dma", memory="sp_dma"),
        Op("p", 4, "pi", memory="pi"),
        Op("r", 4, "rsp"),
    ]
    s = simulate(ops, slowdown={}).spans
    assert s["u"] == Span(0, 8) and s["s"] == Span(8, 14)
    assert s["p"] == s["r"] == Span(0, 4)


def test_zero_fences_tie_order_and_readiness():
    ops = [
        Op("d", 2, "cpu", ("f",), ready=9),
        Op("a", 3, "rsp"),
        Op("b", 3, "rsp"),
        Op("f", 0, "fence", ("b",)),
    ]
    s = simulate(ops)
    assert s.spans["b"] == Span(3, 6)
    assert s.spans["f"] == Span(6, 6)
    assert s.spans["d"] == Span(9, 11)


@pytest.mark.parametrize("bad", [
    [Op("a", -1, "rsp")],
    [Op("a", 0, "fence", ("b",))],
    [Op("a", 1, "fence")],
    [Op("a", 1, "cpu", memory="dmem")],
    [Op("a", 1, "cpu", ("a",))],
    [Op("a", 0, "fence"), Op("a", 0, "fence")],
])
def test_bad_operations_rejected(bad):
    with pytest.raises(ScheduleError):
        simulate(bad)
