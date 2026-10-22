"""Score held-out A ONLY after frozen-prediction commit exists in Git.

No inference, no hardware access. Uses physical captures and trace-wall scoring.
Writes an independent score artifact; never modifies frozen prediction or SHA.
"""
from __future__ import annotations
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

from .calibration import CAP_ROOT,SESSIONS
from .trace import TICKS_HZ,load_trace

FROZEN="codesign/event_sim/frozen/heldout_a_stage_sched_prediction.json"
SHA="codesign/event_sim/frozen/SHA256SUMS"

def _hash(path:Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def score(root:Path, output:Path):
    frozen=root/FROZEN
    # An uncommitted freeze, mismatched checkout, or SHA modification MUST stop
    # before reading even the first held-out row.
    published=subprocess.check_output(["git","show","2899155:"+FROZEN],cwd=root)
    if published!=frozen.read_bytes():
        raise RuntimeError("frozen prediction changed since pre-heldout commit 2899155")
    expected=(root/SHA).read_text().strip().split()[0]
    if _hash(frozen)!=expected:
        raise RuntimeError("frozen SHA256SUMS mismatch")
    metadata=json.loads(published)
    point=metadata["prediction"]["sim_sched_minus_hold_ms_per_token"]
    bound=metadata["prediction"]["sim_sched_minus_hold_empirical_uncertainty_ms_per_token"]
    per_session=[]
    grouped={key:[] for key in ("fence","rspwait","sdstart","pi2issue")}
    fence_by_index={"hold":{},"sched":{}}
    for session in SESSIONS:
        capture=CAP_ROOT/session
        strict=json.loads((capture/"strict.json").read_text())
        if strict.get("passed") is not True:
            raise RuntimeError(f"capture failed strict gate: {capture}")
        source={}
        metrics={}
        for tag,case in (("hold","p5_sd8_hold_steady"),
                         ("sched","p5_sd8_sched_steady")):
            path=capture/"trace"/(case+".csv")
            graph=load_trace(path)
            source[tag]={"sha256":_hash(path),"path":str(path)}
            starts={op.arg:op.start for op in graph.token_ops}
            by_token=[]
            for j in (1,2):
                start,end=starts[j],starts[j+1]
                rows=[op for op in graph.operations if start<=op.start<end]
                sd=next(op for op in rows if op.kind=="sd_job")
                pi=next(op for op in rows if op.kind=="pi" and op.arg%10==2)
                fence=sum(op.duration for op in rows if op.kind=="fence")*1000/TICKS_HZ
                rsp=sum(op.duration for op in rows if op.kind=="rsp_wait")*1000/TICKS_HZ
                by_token.append({"token":j,"sd_begin_relative_ms":(sd.start-start)*1000/TICKS_HZ,
                    "load_index_2_pi_issue_relative_ms":(pi.start-start)*1000/TICKS_HZ,
                    "fence_wait_sum_ms":fence,"rsp_wait_sum_ms":rsp})
                for key,v in (("fence",fence),("rspwait",rsp),
                     ("sdstart",(sd.start-start)*1000/TICKS_HZ),
                     ("pi2issue",(pi.start-start)*1000/TICKS_HZ)):
                    grouped[key].append((tag,v))
                for op in rows:
                    if op.kind=="fence":
                        fence_by_index[tag].setdefault(op.arg%10,[]).append(op.duration*1000/TICKS_HZ)
            metrics[tag]={"steady_ms_token":graph.steady_ticks()*1000/TICKS_HZ,
                          "steady_token_details":by_token}
        delta=metrics["sched"]["steady_ms_token"]-metrics["hold"]["steady_ms_token"]
        per_session.append({"session":session,
            "strict_phys_capture":True,
            "capture_sha256":source,
            "hold_ms_token":metrics["hold"]["steady_ms_token"],
            "sched_ms_token":metrics["sched"]["steady_ms_token"],
            "sched_minus_hold_ms_token":delta,
            "physical_token_details":metrics})
    physical_median=statistics.median(s["sched_minus_hold_ms_token"] for s in per_session)
    shifts={}
    for key,data in grouped.items():
        a=statistics.median(v for tag,v in data if tag=="hold")
        b=statistics.median(v for tag,v in data if tag=="sched")
        shifts[key]={"hold_median_ms":a,"sched_median_ms":b,"sched_minus_hold_ms":b-a}
    fence_shifts={}
    for index in range(10):
        a=statistics.median(fence_by_index["hold"][index])
        b=statistics.median(fence_by_index["sched"][index])
        fence_shifts[str(index)]={"hold_median_ms":a,
                                  "sched_median_ms":b,"sched_minus_hold_ms":b-a}
    results={
        "label":"MEASURED-PHYS HELD-OUT A scored after frozen SIM commit",
        "frozen_commit":"289915525841cf80602b56d6d026a5f6cc58ed80",
        "frozen_commit_time_pacific":"2026-10-22T11:16:19-07:00",
        "frozen_sha256":expected,
        "per_session":per_session,
        "heldout_phys_median_delta_ms_token":physical_median,
        "frozen_sim_delta_ms_token":point,
        "frozen_sim_empirical_band_ms_token":[bound["lower"],bound["upper"]],
        "sim_minus_phys_signed_error_ms_token":point-physical_median,
        "absolute_prediction_error_ms_token":abs(point-physical_median),
        "target_abs_error_le_0p8_ms":abs(point-physical_median)<=.8,
        "physical_displacements":shifts,
        "physical_fence_by_load_index":fence_shifts,
        "method":"Physical medians across six steady token intervals; two periods 1->2 and 2->3 per strict-PASS session. Individual median differences need not add due to independent medians.",
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(results,sort_keys=True,indent=2)+"\n",encoding="utf8")
    return results

def main():
    root=Path(__file__).resolve().parents[2]
    dest=Path(__file__).resolve().parent/"results"/"heldout_a_stage_sched_score.json"
    r=score(root,dest)
    print(json.dumps({"output":str(dest),"frozen_commit":r["frozen_commit"],
         "sim_delta":r["frozen_sim_delta_ms_token"],
         "physical_delta":r["heldout_phys_median_delta_ms_token"],
         "absolute_error_ms":r["absolute_prediction_error_ms_token"],
         "pass":r["target_abs_error_le_0p8_ms"]}))
if __name__=="__main__":main()
