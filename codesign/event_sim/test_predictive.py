"""Held-out-safe tests: no scheduled capture CSV is opened."""
import pytest

from .calibration import calibrate, THRESHOLD
from .resim import TokenSim, initial_pi_residual


def test_calibration_rejects_target_case():
    with pytest.raises(ValueError, match="forbids"):
        calibrate("p5_sd8_sched_steady")
    with pytest.raises(ValueError, match="forbids"):
        calibrate("p5_sd8_a2moe")


@pytest.mark.parametrize("case,policy", [
    ("p5_steady","none"),("p5_sd8_hold_steady","hold")
])
def test_dependency_simulation_in_sample_gate_05percent(case, policy):
    calibration=calibrate(case)
    sim=TokenSim(calibration,policy).run()
    assert all(abs(sim.steady_ticks-physical)/physical<=0.005
               for physical in calibration.observed_periods)
    assert sim.counters["rsp_submits"]==(644 if policy=="none" else 648)
    assert sim.counters["cache_fence_ready"]==40
    assert sim.counters["pi_started"]==38
    assert sim.counters["sd_jobs"]==(0 if policy=="none" else 4)
    assert sim.counters["cpu_unattributed_gaps_ticks"]==calibration.unattributed_cpu_gap_ticks
    assert sim.counters["stage_cpu_ticks"]==calibration.cpu_stage_work_ticks
    assert sim.counters["cache_cpu_ticks"]==calibration.cpu_cache_work_ticks


def test_rsp_excludes_unwaited_samples_and_has_kind_spreads():
    c=calibrate("p5_sd8_hold_steady")
    assert c.rsp_upper_bound_ids==[]
    assert c.rsp_kind_stats.keys()=={"0","1","2","3"}
    assert all(r["wait_threshold_ticks"]==THRESHOLD for r in c.rsp_kind_stats.values())
    assert all(r["waited_samples"]==r["total_samples"] for r in c.rsp_kind_stats.values())


def test_sched_counterfactual_moves_sd_earlier_without_observed_issue_times():
    c=calibrate("p5_sd8_hold_steady")
    hold=TokenSim(c,"hold").run()
    sched=TokenSim(c,"sched").run()
    assert hold.counters["sd_jobs"]==sched.counters["sd_jobs"]==4
    assert c.sd_ticks>0
    assert all(x.delay>=0 and not hasattr(x,"tick") for x in c.program)
    hold_jobs=[t for t,msg in hold.timeline if msg.startswith("sd:begin")]
    sched_jobs=[t for t,msg in sched.timeline if msg.startswith("sd:begin")]
    assert len(hold_jobs)==len(sched_jobs)==4
    assert all(a<b for a,b in zip(sched_jobs[1:],hold_jobs[1:]))
    assert sched.steady_ticks<hold.steady_ticks
    assert sched.counters["pi_fence_wait_ticks"]<hold.counters["pi_fence_wait_ticks"]
    assert sched.counters["stage_cpu_ticks"]==hold.counters["stage_cpu_ticks"]
    assert sched.counters["cpu_unattributed_gaps_ticks"]==hold.counters["cpu_unattributed_gaps_ticks"]


def test_warmup_initial_condition_is_completion_residual_not_issue_timestamp():
    assert 4_000_000<initial_pi_residual()<4_500_000


def test_session_calibration_sensitivity_simulates_without_issue_timestamps():
    for i in range(3):
        c=calibrate("p5_sd8_hold_steady",i)
        hold=TokenSim(c,"hold").run()
        sched=TokenSim(c,"sched").run()
        assert sched.steady_ticks<hold.steady_ticks
        assert abs(hold.steady_ticks-c.observed_periods[0])/c.observed_periods[0]<0.005
