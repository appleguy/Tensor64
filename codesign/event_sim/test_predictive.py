"""Held-out-safe tests: no scheduled capture CSV is opened."""
import pytest

from .calibration import calibrate, THRESHOLD
from .predict import valid_config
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


def test_ffn_state_gap_config_is_validated_and_dense_only():
    cfg, moe, issues = valid_config({"ffn": 960, "ffn_state_gap_after_gate_bytes": "4096"})
    assert cfg["ffn_state_gap_after_gate_bytes"] == 4096
    assert not moe and issues == []

    _, _, issues = valid_config({"ffn": 960, "ffn_state_gap_after_gate_bytes": "65"})
    assert any("multiple of 64" in issue for issue in issues)

    _, _, issues = valid_config({
        "moe_shared": 704, "experts": 10, "expert_ffn": 640, "top_k": 1,
        "ffn_state_gap_after_gate_bytes": 4096,
    })
    assert any("supported only for dense FFN" in issue for issue in issues)


def test_ffn_state_gap_is_diagnostic_and_does_not_change_tick_timing(monkeypatch):
    from . import predict

    class Inputs:
        shape = {"uncertainty": {"bands_ms_per_token": {}}}
        v2 = {"bands": {}}

    fixed = {
        "wall_ms_per_token": 698.8496213333333,
        "PI_busy_ms": 559.14,
        "PI_idle_ms": 0.0,
        "CPU_busy_ms": 322.3408533333333,
        "RSP_busy_ms": 381.10,
        "SD_busy_ms": 0.0,
        "PI_fence_wait_ms": 0.0,
        "RSP_exposed_wait_ms": 380.47,
        "SD_PI_wait_ms": 0.0,
    }
    monkeypatch.setattr(predict, "dense_cases", lambda config, inputs: {
        case: dict(fixed) for case in ("p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady")
    })
    monkeypatch.setattr(predict, "expected_evidence", lambda *args: ("EXTRAPOLATED", "test stub"))
    monkeypatch.setattr(predict, "matching_registry_entry", lambda *args: None)

    rows = [predict.predict_one({"ffn": 960, "pi": "fast",
                                 "ffn_state_gap_after_gate_bytes": gap}, i, Inputs())
            for i, gap in enumerate((0, 4096, 8192), start=1)]
    timings = [row["cases"]["p5_steady"] for row in rows]
    assert all(item["wall_ms_per_token"]["value"] == pytest.approx(698.8496213333333)
               for item in timings)
    assert all(item["CPU_busy_ms"]["value"] == pytest.approx(322.3408533333333)
               for item in timings)
    profiles = [row["ffn_cache_simulation"]["profile"] for row in rows]
    assert profiles[0]["state_gap_after_gate_bytes"] == 0
    assert profiles[1]["state_gap_after_gate_bytes"] == 4096
    assert profiles[2]["state_gap_after_gate_bytes"] == 8192


def test_session_calibration_sensitivity_simulates_without_issue_timestamps():
    for i in range(3):
        c=calibrate("p5_sd8_hold_steady",i)
        hold=TokenSim(c,"hold").run()
        sched=TokenSim(c,"sched").run()
        assert sched.steady_ticks<hold.steady_ticks
        assert abs(hold.steady_ticks-c.observed_periods[0])/c.observed_periods[0]<0.005


def test_explicit_capture_set_and_stage_off_do_not_use_predicted_case():
    """Generic source selection and manifest-conditioned stage switch."""
    from pathlib import Path
    root=Path('/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_g5l2_real')
    sessions=('20261022T104303Z_g5l2_real_s1',
              '20261022T105934Z_g5l2_real_s3',
              '20261022T110609Z_g5l2_real_s4')
    baseline=calibrate('p5_steady',capture_root=root,sessions=sessions)
    hold=calibrate('p5_sd8_hold_steady',capture_root=root,sessions=sessions)
    pbase=TokenSim(baseline,'none',stage_check=False).run()
    phold=TokenSim(hold,'hold',stage_check=False).run()
    assert all(abs(pbase.steady_ticks-v)/v<.005 for v in baseline.observed_periods)
    assert all(abs(phold.steady_ticks-v)/v<.005 for v in hold.observed_periods)
    assert baseline.initial_pi_residual_ticks>0
    assert all('g5l2_real_s2' not in x for x in baseline.input_paths+hold.input_paths)
