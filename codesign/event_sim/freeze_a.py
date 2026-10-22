"""Freeze SOL10 stage-check held-out A without reading a scheduled capture.

After execution, commit JSON + SHA256SUMS *before* running any scorer.
"""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

from .calibration import CAP_ROOT, SESSIONS, THRESHOLD, calibrate
from .resim import TokenSim, initial_pi_residual
from .trace import TICKS_HZ


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def freeze(destination:Path):
    calibrations={
        "base":calibrate("p5_steady"),
        "hold":calibrate("p5_sd8_hold_steady"),
    }
    baseline=TokenSim(calibrations["base"],"none").run()
    hold=TokenSim(calibrations["hold"],"hold").run()
    counterfactual=TokenSim(calibrations["hold"],"sched").run()
    sims={"p5_steady":baseline,"p5_sd8_hold_steady":hold}
    insample={}
    maximum_error_ms=0.0
    for key,cal in (("p5_steady",calibrations["base"]),
                    ("p5_sd8_hold_steady",calibrations["hold"])):
        modeled=sims[key].ms()
        measured=[x*1000/TICKS_HZ for x in cal.observed_periods]
        errors=[modeled - obs for obs in measured]
        maximum_error_ms=max(maximum_error_ms,*map(abs,errors))
        relative=[abs(diff)/obs for diff,obs in zip(errors,measured)]
        if any(err>.005 for err in relative):
            raise RuntimeError(f"IN-SAMPLE GATE FAILED {key}: {relative}; no freeze")
        insample[key]={
            "prediction_ms_per_token":modeled,"measured_phys_ms_per_token":measured,
            "signed_error_ms":errors,"max_abs_relative_error":max(relative),
            "pass_0p5pct":True,
            "replay_kind":"dependency-driven SimPy, no issue timestamp inputs",
            "cpu_unattributed_gaps_ticks_four_tokens":cal.unattributed_cpu_gap_ticks,
            "cpu_stage_work_ticks_four_tokens":cal.cpu_stage_work_ticks,
            "cpu_cache_work_ticks_four_tokens":cal.cpu_cache_work_ticks,
        }
    per_session=[]
    for idx,session in enumerate(SESSIONS):
        c=calibrate("p5_sd8_hold_steady",session_index=idx)
        h=TokenSim(c,"hold").run()
        s=TokenSim(c,"sched").run()
        per_session.append({
            "session":session,
            "sim_hold_ms":h.ms(),
            "sim_sched_ms":s.ms(),
            "sim_sched_minus_hold_ms":s.ms()-h.ms(),
            "calibration_trace_sha256":_digest(c.input_paths[0]),
        })
    deltas=[x["sim_sched_minus_hold_ms"] for x in per_session]
    point=counterfactual.ms()-hold.ms()
    lower=min(deltas)-maximum_error_ms
    upper=max(deltas)+maximum_error_ms
    # Partial-engine interval attribution, averaged over steady token periods
    # 1->2 and 2->3 only. This is SIM, not an observed critical path.
    def split(prediction):
        beg,end=prediction.token_starts[1],prediction.token_starts[3]
        totals={}
        for category,a,b,label in prediction.operation_spans:
            if category=="cpu":category=label.split(":")[0]
            overlap=max(0,min(end,b)-max(beg,a))
            totals[category]=totals.get(category,0)+overlap
        return {k:v*1000/TICKS_HZ/2 for k,v in sorted(totals.items())}
    hold_categories=split(hold);sched_categories=split(counterfactual)
    category_delta={k:sched_categories.get(k,0)-hold_categories.get(k,0)
                    for k in sorted(set(hold_categories)|set(sched_categories))}
    input_paths=(calibrations["base"].input_paths+calibrations["hold"].input_paths)
    data={
        "artifact_kind":"tensor64:event_sim:heldout_a:frozen_prediction:v1",
        "label":"SIM RETRODICTION PREDICTION, not yet compared to held-out",
        "target_case":"p5_sd8_sched_steady",
        "target_policy":"stage-check (stage begin && scheduled && pending && held && !PI pending && !failed); otherwise rsp idle gap/deadline",
        "data_embargo":"no p5_sd8_sched_steady CSV or JSON opened before committing this artifact + SHA256SUMS",
        "engine":"SimPy 4.1.2, integer CP0 ticks",
        "ticks_per_second":TICKS_HZ,
        "repo_branch":"agent/codesign-eventsim",
        "base_commit":"1ec0baa",
        "calibration_mode":"median from three independent physical sessions; program order without measured issue timestamps; occurrence-conditioned per-command RSP medians",
        "inputs_only":{
            "cases":["p5_steady","p5_sd8_hold_steady"],
            "paths":input_paths,
            "sha256":{str(p):_digest(p) for p in input_paths},
        },
        "in_sample_gates":insample,
        "calibrated":{
            "rsp_wait_threshold_ticks":THRESHOLD,
            "rsp_by_kind_waited_median_spread_ticks":calibrations["hold"].rsp_kind_stats,
            "rsp_unwaited_upper_bound_command_ids":calibrations["hold"].rsp_upper_bound_ids,
            "pi_by_load_index_median_spread_ticks":calibrations["hold"].pi_stats,
            "sd_job_median_spread_ticks":calibrations["hold"].sd_stats,
            "pi_completion_isr_median_spread_ticks":calibrations["hold"].isr_stats,
            "cache_by_arg_median_spread_ticks":calibrations["hold"].cache_stats,
            "stage_exclusive_cpu_work_by_stage_median_spread_ticks":calibrations["hold"].stage_cpu_stats,
            "base_warmup_pi_1242_completion_residual_ticks":initial_pi_residual(),
            "fence_poll_overhead_ticks":calibrations["hold"].fence_overhead,
        },
        "prediction":{
            "sim_p5_sd8_hold_steady_ms_per_token":hold.ms(),
            "sim_p5_sd8_sched_steady_ms_per_token":counterfactual.ms(),
            "sim_sched_minus_hold_ms_per_token":point,
            "sim_sched_minus_hold_empirical_uncertainty_ms_per_token":{
                "lower":lower,"upper":upper,
                "definition":"three per-session resimulated deltas min/max, expanded on both sides by the largest absolute in-sample baseline/hold calibration residual (ms/token), not a statistical 80/95% CI",
                "max_abs_in_sample_residual_ms":maximum_error_ms,
                "session_sensitivity":per_session,
            },
            "sim_steady_token_periods_ms":[(counterfactual.token_starts[i+1]-counterfactual.token_starts[i])*1000/TICKS_HZ for i in (1,2)],
            "sim_per_steady_token_occupation_ms":{
                "hold":hold_categories,
                "sched":sched_categories,
                "sched_minus_hold":category_delta,
            },
            "sim_hold_counters":hold.counters,
            "sim_sched_counters":counterfactual.counters,
            "sim_sd_job_starts_relative_token_ms":[
                (t-counterfactual.token_starts[i])*1000/TICKS_HZ
                for i,(t,msg) in enumerate([x for x in counterfactual.timeline
                                             if x[1].startswith("sd:begin")])],
        },
        "limits":[
            "RSP execution ending at WAIT_END is only a waited-bound proxy, not an independent RSP completion trace",
            "First baseline PI is already in flight at TOKEN_BEG; only its remaining completion latency was calibrated",
            "ROM FENCE waits for finalized/LOADED; CACHE_END(4) then transitions to READY, so a literal fence wait on READY would deadlock",
            "Observed main-thread gaps exclusive of ISR/waits are calibrated CPU work, not asserted idle",
            "Measured stage and cache operation clocks do not provide CPU pipeline cycle-level modeling",
            "PI starts after ring retirement or ISR completion are GENERATED, not copied from the calibration CSV",
        ]
    }
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf8")
    checksum=_digest(destination)
    checksum_path=destination.parent/"SHA256SUMS"
    checksum_path.write_text(f"{checksum}  {destination.name}\n",encoding="ascii")
    return data

def main():
    destination=(Path(__file__).resolve().parent/"frozen"/"heldout_a_stage_sched_prediction.json")
    data=freeze(destination)
    print(json.dumps({"frozen_path":str(destination),
        "sha256_path":str(destination.parent/"SHA256SUMS"),
        "prediction":data["prediction"]["sim_sched_minus_hold_ms_per_token"],
        "uncertainty":data["prediction"]["sim_sched_minus_hold_empirical_uncertainty_ms_per_token"],
        "in_sample":data["in_sample_gates"],
    },sort_keys=True))
if __name__=="__main__":main()
