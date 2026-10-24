"""CP-SAT token schedule (SIM-CPSAT): hand-computed synthetic cases, and equivalence with Tick on the real baseline.

Needs ortools (no cp315 wheel yet): /Volumes/NVM/AI_Agent_Runtime/python/tick-cpsat/bin/python -m pytest <this file>
"""
from __future__ import annotations

import pytest

pytest.importorskip("ortools")

from .calibration import CAP_ROOT  # noqa: E402
from .cpsat_schedule import CpsatError, Dag, Event, asap_longest_path, extract, ms, solve  # noqa: E402


def mini(token0_end_work: int) -> Dag:
    """4 tokens, 1 load each (2..5, ring 3, two preloaded), one 5-tick RSP command per token, ISR gap 10."""
    ev, begins, ends = [], [], []
    for t in range(4):
        begins.append(len(ev)); ev.append(Event("token_beg", 0, token=t))
        ev.append(Event("rsp_submit", 100, cmd=t))
        ev.append(Event("rsp_wait", 0, cmd=t))
        ev.append(Event("fence", 0, load=2 + t))
        ends.append(len(ev)); ev.append(Event("token_end", token0_end_work if t == 0 else 50, release=2 + t, token=t))
    return Dag(ev, [5] * 4, {k: 1000 for k in range(2, 6)}, 2, 6, (0, 1), 10, 3, begins, ends)


def test_mini_pi_bound_hand_computed():
    d = mini(50)
    # loads end 1000, 2010, 3020, 4030; each token waits for its load: begins 0, 1050, 2060, 3070
    a = asap_longest_path(d)
    r = solve(d, time_limit_s=10)
    for x in (a, r):
        assert x["token_starts"] == [0, 1050, 2060, 3070]
        assert x["period_ticks"] == 1010 and x["makespan_ticks"] == 4080
    assert r["status"] == "OPTIMAL" and r["makespan_bound_ticks"] == 4080


def test_mini_ring_depth_is_the_knob():
    d = mini(5000)  # token 0 retires load 2 late, so load 5 (needs load 2's slot at ring 3) is held back
    s3, s4 = solve(d, ring_slots=3, time_limit_s=10), solve(d, ring_slots=4, time_limit_s=10)
    assert s3["makespan_ticks"] == 7050     # load 5 issued at 6000, done 7000, token 3 ends 50 later
    assert s4["makespan_ticks"] == 6465     # load 5 not gated: token 3 limited by the CPU chain
    assert asap_longest_path(d, ring_slots=3)["makespan_ticks"] == 7050
    assert asap_longest_path(d, ring_slots=4)["makespan_ticks"] == 6465


def test_unsupported_programs_raise():
    class Ins:
        def __init__(self, kind): self.kind, self.arg, self.delay = kind, 0, 0

    class Cal:
        def __init__(self, case, kinds): self.case, self.program = case, [Ins(k) for k in kinds]
    with pytest.raises(CpsatError, match="p5_steady"):
        extract(Cal("p5_sd8_hold_steady", ["TOKEN_BEG"]))
    with pytest.raises(CpsatError, match="unsupported"):
        extract(Cal("p5_steady", ["TOKEN_BEG", "SD_JOB_BEG"]))


@pytest.mark.skipif(not CAP_ROOT.exists(), reason="Private calibration captures not mounted")
def test_reproduces_tick_period_on_p5_steady():
    from .calibration import calibrate
    from .resim import TokenSim
    c = calibrate("p5_steady")
    tick = TokenSim(c, "none").run()
    dag = extract(c)
    cp = solve(dag, time_limit_s=60)
    asap = asap_longest_path(dag)
    assert cp["status"] == "OPTIMAL" and cp["makespan_bound_ticks"] == cp["makespan_ticks"]
    assert cp["token_starts"] == asap["token_starts"] and cp["period_ticks"] == asap["period_ticks"]
    # Same steady-state period as Tick to the tick; token starts differ by one ISR duration (constant offset from token 1 on).
    assert abs(cp["period_ticks"] - tick.steady_ticks) <= 1
    assert all(abs(t - m) <= dag.isr_ticks for t, m in zip(tick.token_starts, cp["token_starts"]))
    assert ms(cp["period_ticks"]) == pytest.approx(933.347, abs=0.001)


@pytest.mark.skipif(not CAP_ROOT.exists(), reason="Private calibration captures not mounted")
def test_p5_steady_is_pi_bound_with_no_ring_headroom():
    from .calibration import calibrate
    dag = extract(calibrate("p5_steady"))
    base = solve(dag, time_limit_s=60)["period_ticks"]
    assert solve(dag, ring_slots=6, time_limit_s=60)["period_ticks"] == base
    free_pi = Dag(dag.events, dag.rsp_ticks, {k: 1 for k in dag.load_ticks}, dag.first_load, dag.last_load, dag.preloaded,
                  dag.isr_ticks, dag.ring_slots, dag.token_begin, dag.token_end)
    floor = solve(free_pi, time_limit_s=60)["period_ticks"]
    assert ms(base - floor) == pytest.approx(109.6, abs=0.1)   # fence-wait total Tick reports for the baseline
