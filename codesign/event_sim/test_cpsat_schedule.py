"""CP-SAT token schedule (SIM-CPSAT): hand-computed synthetic cases, and equivalence with Tick on the real baseline.

Needs ortools (no cp315 wheel yet): /Volumes/NVM/AI_Agent_Runtime/python/tick-cpsat/bin/python -m pytest <this file>
"""
from __future__ import annotations

import os

import pytest
from .calibration_inputs import calibration_available

pytest.importorskip("ortools")

from .calibration import CAP_ROOT  # noqa: E402
from .cpsat_schedule import (CpsatError, Dag, Event, HoldDag, TokenIdx, asap_longest_path, extract, extract_hold, ms,  # noqa: E402
                             solve, solve_hold, solve_hold_fixed_point)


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


@pytest.mark.skipif(not calibration_available(CAP_ROOT), reason="Private calibration captures not mounted")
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


@pytest.mark.skipif(not calibration_available(CAP_ROOT), reason="Private calibration captures not mounted")
def test_p5_steady_is_pi_bound_with_no_ring_headroom():
    from .calibration import calibrate
    dag = extract(calibrate("p5_steady"))
    base = solve(dag, time_limit_s=60)["period_ticks"]
    assert solve(dag, ring_slots=6, time_limit_s=60)["period_ticks"] == base
    free_pi = Dag(dag.events, dag.rsp_ticks, {k: 1 for k in dag.load_ticks}, dag.first_load, dag.last_load, dag.preloaded,
                  dag.isr_ticks, dag.ring_slots, dag.token_begin, dag.token_end)
    floor = solve(free_pi, time_limit_s=60)["period_ticks"]
    assert ms(base - floor) == pytest.approx(109.6, abs=0.1)   # fence-wait total Tick reports for the baseline


# ---- v2: SD service placement (hold program) --------------------------------------------------------------------------
def hook_dag() -> HoldDag:
    """One token, one 1000-tick PI load (id 2) that the SD hold delays; SD takes 40 ticks, ISR 5, no RSP, no router chunks.

    CPU chain (work before each event): 0 token_beg 10 | 1 hook 100 | 2 sd_deadline 200 | 3 pass_end 0 | 4 forced_done 0 |
    5 fence(load 2) 0 | 6 token_end 10. The load is issued when the SD ends, the fence waits for load end + ISR, so the finish
    is SD start + 40 + 1000 + 5 + 10, and every tick the SD starts earlier is a tick saved."""
    ev = [Event("token_beg", 10, token=0, hook="token_start_idle"), Event("hook", 100, token=0, hook="stage_checkpoint"),
          Event("sd_deadline", 200, token=0, hook="pass1_deadline"), Event("pass_end", 0, token=0),
          Event("forced_done", 0, token=0), Event("fence", 0, load=2, token=0), Event("token_end", 10, token=0)]
    tk = TokenIdx(begin=0, deadline=2, anchor=-1, pass_end=3, forced_done=4, end=6, fences=[], hooks=[1, 2])
    return HoldDag(ev, [], {2: 1000}, 0, 2, 3, 1, 5, 40, 3, [0], 1, [tk])


def test_hook_placement_hand_computed():
    d = hook_dag()
    free = solve_hold(d, sd="free", time_limit_s=10)
    assert free["status"] == "OPTIMAL" and free["makespan_ticks"] == 1165           # SD at the stage hook: starts 10+100, ends 150
    assert free["sd"][0]["event"] == 1 and free["sd"][0]["start_tick"] == 110
    late = solve_hold(d, sd="free", fix_sd={0: 2}, time_limit_s=10)                  # forced to the deadline: starts 310
    assert late["makespan_ticks"] == 1365 and late["sd"][0]["start_tick"] == 310
    assert late["makespan_ticks"] - free["makespan_ticks"] == 200                    # the 200-tick deadline wait is the headroom
    hold = solve_hold(d, sd="hold", time_limit_s=10)                                 # Tick's rule: PI idle at token start -> SD there
    assert hold["makespan_ticks"] == 1065 and hold["sd"][0]["event"] == 0 and hold["sd"][0]["start_tick"] == 10


def test_full_hint_starts_from_the_hold_schedule():
    d = hook_dag()
    anchor = solve_hold(d, sd="free", fix_sd={0: 2}, time_limit_s=10)
    hinted = solve_hold(d, sd="free", hint_all=anchor["values"], finish_ub=anchor["makespan_ticks"], time_limit_s=10)
    assert hinted["status"] == "OPTIMAL" and hinted["makespan_ticks"] == 1165
    with pytest.raises(CpsatError, match="different structure"):
        solve_hold(d, sd="free", hint_all=anchor["values"][:-1], time_limit_s=10)


def test_unsupported_hold_programs_raise():
    class Cal:
        case, program = "p5_steady", []
    with pytest.raises(CpsatError, match="p5_sd8_hold_steady"):
        extract_hold(Cal(), {})


# ---- v2 on the real A2 hold program (needs the Private calibration captures) -------------------------------------------------
def hold_setup():
    from .calibration import calibrate
    from .freeze_c import CROOT, P1, P2
    from .resim import TokenSim
    from .router_extension import RouterPlacement, router_calibration
    c1 = calibrate("p5_sd8_hold_steady", capture_root=CROOT, sessions=P1)
    rt = router_calibration(c1, calibrate("p5_sd8_hold_steady", capture_root=CROOT, sessions=P2))

    def tick(policy, **kw):
        sim = TokenSim(c1, policy, extension=RouterPlacement(rt, "defer", forced_at="pass_end"), **kw)
        return sim.run(), sim
    return c1, rt, tick


def _have_hold_captures() -> bool:
    try:
        from .freeze_c import CROOT
        return calibration_available(CROOT)
    except Exception:   # noqa: BLE001
        return False


needs_hold = pytest.mark.skipif(not _have_hold_captures(), reason="Private calibration captures not mounted")


@needs_hold
def test_tick_rule_reproduces_tick_hold_period_exactly():
    c1, rt, tick = hold_setup()
    t_hold, sim = tick("hold", stage_check=False)
    sol = solve_hold_fixed_point(extract_hold(c1, rt, "hold"), sd="hold", router="tick")
    assert sol["status"] == "OPTIMAL" and sol["isr_converged"]
    assert sol["token_starts"] == t_hold.token_starts                                # 0 ticks of difference
    assert ms(sol["period_ticks"]) == pytest.approx(t_hold.ms(), abs=1e-9) and t_hold.ms() == pytest.approx(956.38544, abs=1e-6)
    tick_sd = {r["token"]: r["start_tick"] for r in sim.sd_service_records}
    assert all(sol["sd"][t]["start_tick"] == tick_sd[t] for t in sol["sd"] if t in tick_sd and t > 0)
    assert {t: (v["in_fence_waits"], v["forced"]) for t, v in sol["chunks"].items()} == {t: (400, 0) for t in range(4)}


@needs_hold
def test_free_sd_over_hold_hooks_has_no_headroom():
    c1, rt, tick = hold_setup()
    t_hold, _ = tick("hold", stage_check=False)
    sol = solve_hold_fixed_point(extract_hold(c1, rt, "hold"), sd="free", router="tick", time_limit_s=300)
    assert sol["status"] == "OPTIMAL" and sol["makespan_bound_ticks"] == sol["makespan_ticks"]
    assert ms(sol["period_ticks"]) == pytest.approx(t_hold.ms(), abs=1e-9)           # token start or deadline only: Tick's rule is optimal


@pytest.mark.skipif(not os.environ.get("T64_CPSAT_LONG"), reason="~2 min; set T64_CPSAT_LONG=1")
@needs_hold
def test_free_sd_over_sched_hooks_beats_hold_and_matches_tick_sched():
    c1, rt, tick = hold_setup()
    t_hold, _ = tick("hold", stage_check=False)
    t_sched, _ = tick("sched", stage_check=True)
    sol = solve_hold_fixed_point(extract_hold(c1, rt, "sched"), sd="free", router="tick", time_limit_s=900)
    assert sol["status"] == "OPTIMAL" and sol["makespan_bound_ticks"] == sol["makespan_ticks"]   # proven for the final ISR pin set
    # The ISR landings depend on the SD hook, so the pin sets can cycle (isr_converged False): the optimum is then a RANGE.
    periods = [ms(h["period_ticks"]) for h in sol["isr_history"]]
    assert 0.0 <= max(periods) - min(periods) < 0.05                                 # observed spread 0.028 ms across iterates
    assert all(9.9 < t_hold.ms() - p < 10.0 for p in periods)                        # headroom over hold reachable by stage-checkpoint hooks
    assert all(abs(t_sched.ms() - p) < 0.05 for p in periods)                        # Tick's sched policy is within the ISR-pin spread of optimum


# ---- v3: opt-in X5V6_OVERLAP program (SIM-CPSAT of a SIM-UNVALIDATED program) ---------------------------------------------
def _ovl_cal(spec_kind: str):
    """Fake calibration: 4 tokens, one OVL instruction each; checks event expansion order and work conservation."""
    from types import SimpleNamespace as NS
    n = 16 if spec_kind == "attention" else 14
    ids = list(range(100, 100 + n))
    spec = NS(kind=spec_kind, ids=ids, cpu_pre=7, cpu_finish=0, cpu_chunks=list(range(1, 9)) if spec_kind == "attention" else list(range(1, 8)),
              issue_overhead=3, rsp_ticks=[5] * n)
    prog = []
    for t in range(4):
        prog += [NS(kind="TOKEN_BEG", arg=t, delay=0), NS(kind="OVL_" + spec_kind.upper(), arg=10000 + t, delay=11),
                 NS(kind="TOKEN_END", arg=t, delay=0)]
    cal = NS(case="p5_steady", program=prog, rsp_ticks={i: 5 for i in ids}, pi_ticks={k: 1 for k in range(10)}, fence_overhead=0,
             initial_pi_residual_ticks=1, isr_ticks=1)
    return cal, {10000 + t: spec for t in range(4)}, spec


def test_overlap_expansion_order_and_work_conservation():
    for kind, n_ev in (("attention", 32), ("ffn", 14 + 7)):
        cal, specs, spec = _ovl_cal(kind)
        dag = extract(cal, overlap_specs=specs)
        body = dag.events[dag.token_begin[0] + 1:dag.token_end[0]]
        assert len(body) == n_ev
        kinds = [e.kind for e in body]
        if kind == "attention":     # K0 K1; h0: wK0 sV0 sK2; h1..h5: wK sV sK(h+2) wV(h-1); h6, h7: wK sV wV(h-1); wV7
            S, W = "rsp_submit", "rsp_wait"
            assert kinds == [S, S] + [W, S, S] + [W, S, S, W] * 5 + [W, S, W] * 2 + [W]
            cmds = [e.cmd for e in body]   # command index = submission order: K0=0 K1=1 V0=2 K2=3 V1=4 K3=5 ...
            assert cmds[2] == 0 and cmds[3] == 2 and cmds[4] == 3     # h0 waits K0, issues V0 then K2
            assert cmds[-1] == [e.cmd for e in body if e.kind == S][-1]  # last wait is the last submitted command (V7)
        else:                        # all 14 commands first, then wait each odd (up) command in order
            assert kinds == ["rsp_submit"] * 14 + ["rsp_wait"] * 7
            assert [e.cmd for e in body[14:]] == [2 * i + 1 for i in range(7)]
        total = sum(e.work for e in dag.events[dag.token_begin[0]:dag.token_end[0] + 1])
        assert total == 11 + 7 + sum(spec.cpu_chunks) + 3 * n_ev_submits(kind)


def n_ev_submits(kind: str) -> int:
    return 16 if kind == "attention" else 14


def test_overlap_requires_specs():
    cal, specs, _ = _ovl_cal("ffn")
    with pytest.raises(CpsatError, match="unsupported"):
        extract(cal)


@pytest.mark.skipif(not calibration_available(CAP_ROOT), reason="Private calibration captures not mounted")
def test_overlap_fast_pi_reproduces_tick_p5_steady():
    from .overlap_model import attach_model
    from .predict import VerifiedInputs
    from .resim import TokenSim
    ins = VerifiedInputs()
    c = ins.get("p5_steady")
    oc, specs = attach_model(c, ins.v2["PI_ratio_source"]["empirical_fast_to_ctrl"], 1.0)
    tick = TokenSim(oc, "none", stage_check=False, overlap_specs=specs).run()
    dag = extract(oc, overlap_specs=specs)
    cp, asap = solve(dag, time_limit_s=120), asap_longest_path(dag)
    assert cp["status"] == "OPTIMAL" and cp["token_starts"] == asap["token_starts"]
    assert ms(tick.steady_ticks) == pytest.approx(746.340, abs=0.001)         # frozen heldout_overlap_g5l2_fast_v1 p5_steady
    # v1 charges no ISR CPU preemption, so it is optimistic: never above Tick, within 0.1 ms (0.013 %) here
    assert 0 <= ms(tick.steady_ticks) - ms(cp["period_ticks"]) <= 0.1
    assert ms(cp["period_ticks"]) == pytest.approx(746.252, abs=0.001)
