"""Reproducible post-freeze held-out B scoring, strict-PASS sessions only."""
from __future__ import annotations
import hashlib,json,statistics,subprocess
from collections import defaultdict
from pathlib import Path

from .trace import load_trace,TICKS_HZ
from .freeze_b import CAPTURES,SESSIONS

FREEZE_COMMIT="105399844b7bae3bcccaaf2f8cb33eb0ed2f4a50"
ARTIFACT="codesign/event_sim/frozen/heldout_b_g5l2_sched_prediction.json"

def hash_file(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def ms(t):return t*1000/TICKS_HZ

def score():
    root=Path(__file__).resolve().parents[2]
    path=root/ARTIFACT
    committed=subprocess.check_output(["git","show",f"{FREEZE_COMMIT}:{ARTIFACT}"],cwd=root)
    if committed != path.read_bytes():raise RuntimeError("heldout B freeze has changed")
    hashline=next(x for x in (root/"codesign/event_sim/frozen/SHA256SUMS").read_text().splitlines()
                  if "heldout_b_g5l2_sched_prediction.json" in x)
    if hashline.split()[0]!=hash_file(path):raise RuntimeError("B SHA mismatch")
    frozen=json.loads(committed)
    sessions=[]
    intervals=defaultdict(lambda:defaultdict(list))
    for name in SESSIONS:
        cap=CAPTURES/name
        status=json.loads((cap/"strict.json").read_text())
        if status.get("passed") is not True:raise RuntimeError(f"not strict PASS: {name}")
        cases={}
        capture_files={}
        for tag,case in (("hold","p5_sd8_hold_steady"),("sched","p5_sd8_sched_steady")):
            p=cap/"trace"/(case+".csv")
            g=load_trace(p)
            starts={o.arg:o.start for o in g.token_ops}
            four=[]
            for t in range(4):
                begin=starts[t]
                end=starts[t+1] if t<3 else next(o.end for o in g.token_ops if o.arg==3)
                token_ops=[o for o in g.operations if o.start>=begin and o.start<end]
                job=next(o for o in token_ops if o.kind=="sd_job")
                read_ops=[o for o in token_ops if o.kind=="sd"]
                pi_ops=[o for o in g.operations if o.kind=="pi" and o.end>begin and o.start<end]
                overlaps=sum(any(max(q.start,p.start)<min(q.end,p.end) for p in pi_ops) for q in read_ops)
                deadlines=sum(1 for x in g.records if x.kind=="SD_DEADLINE_HIT" and begin<=x.tick<end)
                entry={
                   "token":t,"job_reason_code":job.arg,"job_start_ms":ms(job.start-begin),
                   "job_end_ms":ms(job.end-begin),
                   "sd_deadline_hits":deadlines,"sd_pi_overlap_reads":overlaps,
                }
                if t:
                    held=1242+10*t-1
                    pi_done=next(o.end for o in g.operations if o.kind=="pi" and o.arg==held)
                    callbacks=[x for x in g.records if x.kind=="RSP_WAIT_END" and begin<=x.tick<=job.start]
                    candidate=min(callbacks,key=lambda x:(abs(x.tick-pi_done),x.tick))
                    entry["racing_callback_minus_pi_completion_ticks"]=candidate.tick-pi_done
                    entry["racing_callback_arg"]=candidate.arg
                    entry["branch"]="late" if candidate.tick<pi_done else "early"
                else:entry["branch"]="token_start_idle"
                four.append(entry)
                if t in (1,2):
                    d={"fence":sum(o.duration for o in token_ops if o.kind=="fence"),
                       "rsp_wait":sum(o.duration for o in token_ops if o.kind=="rsp_wait"),
                       "sd_job":job.duration,
                       "sdstart":job.start-begin}
                    for kind,val in d.items():intervals[tag][kind].append(ms(val))
                    for op in token_ops:
                        if op.kind=="fence":
                            intervals[tag][f"fence_index_{op.arg%10}"].append(ms(op.duration))
                    issue=next(x.tick for x in g.records if
                         x.kind=="PI_ISSUE" and x.arg==1242+10*t and begin<=x.tick<end)
                    intervals[tag]["next_pi_issue"].append(ms(issue-begin))
                    intervals[tag]["sdend"].append(ms(job.end-begin))
                    intervals[tag]["postjob_to_pi_issue"].append(ms(issue-job.end))
            cases[tag]={"steady_ms_token":ms(g.steady_ticks()),"per_token":four}
            capture_files[tag]={"path":str(p),"sha256":hash_file(p)}
        delta=cases["sched"]["steady_ms_token"]-cases["hold"]["steady_ms_token"]
        sessions.append({"session":name,"strict_pass":True,"captures":capture_files,
                         "cases":cases,"sched_minus_hold_ms":delta})
    physical=statistics.median(s["sched_minus_hold_ms"] for s in sessions)
    f=frozen["frozen_prediction"]
    sim=f["sched_minus_hold_ms_per_token"]
    physical_wall=statistics.median(s["cases"]["sched"]["steady_ms_token"] for s in sessions)
    branches_ok=all(z["branch"]==b["branch"] for s in sessions for z,b in
           zip(s["cases"]["sched"]["per_token"],f["per_token"]))
    reasons_ok=all([z["job_reason_code"] for z in s["cases"]["sched"]["per_token"]]==f["reason_codes"] for s in sessions)
    zero_deadlines=all(not z["sd_deadline_hits"] for s in sessions for z in s["cases"]["sched"]["per_token"])
    zero_overlaps=all(not z["sd_pi_overlap_reads"] for s in sessions for z in s["cases"]["sched"]["per_token"])
    displacements={}
    for key in sorted(set(intervals["hold"]) & set(intervals["sched"])):
        a=statistics.median(intervals["hold"][key]);b=statistics.median(intervals["sched"][key])
        displacements[key]={"hold_med_ms":a,"sched_med_ms":b,"delta_ms":b-a}
    result={
       "evidence_label":"MEASURED-PHYS post-freeze heldout B score vs frozen SIM",
       "frozen_commit":FREEZE_COMMIT,"frozen_commit_time":"2026-10-22T11:32:56-07:00",
       "frozen_sha256":hash_file(path),
       "sim_sched_minus_hold_ms_token":sim,
       "sim_sched_wall_ms_token":f["sched_wall_ms_per_token"],
       "phys_sched_minus_hold_median_ms_token":physical,
       "phys_sched_wall_median_ms_token":physical_wall,
       "signed_sim_minus_phys_delta_error_ms_token":sim-physical,
       "abs_delta_error_ms_token":abs(sim-physical),
       "pass_0p15_ms_branch_every_token":branches_ok and abs(sim-physical)<=.15,
       "pass_strict_10pct_delta_0p049_ms":abs(sim-physical)<=.049,
       "branch_all_tokens":branches_ok,
       "reason_codes_all_sessions":reasons_ok,
       "zero_deadline_hits":zero_deadlines,
       "zero_SD_PI_overlaps":zero_overlaps,
       "sessions":sessions,
       "physical_operation_displacements_medians":displacements,
       "aggregation":"MEASURED-PHYS session wall from mean 1->2 and 2->3 TOKEN_BEG periods; median paired deltas across 3 strict-PASS sessions; operation medians from 6 individual steady periods, independently",
       "limits":"Physical PI_COMPLETE is completion observation; callback-minus-PI proximity supports branch; measured stage wall contains SD service so cannot be added as independent CPU compute",
    }
    out=Path(__file__).parent/"results/heldout_b_g5l2_sched_score.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    return result,out
if __name__=="__main__":
    result,out=score()
    print(json.dumps({"output":str(out),"delta_physical":result["phys_sched_minus_hold_median_ms_token"],
      "delta_sim":result["sim_sched_minus_hold_ms_token"],"wall_physical":result["phys_sched_wall_median_ms_token"],
      "error":result["abs_delta_error_ms_token"],"pass":result["pass_0p15_ms_branch_every_token"],
      "strict_10pct":result["pass_strict_10pct_delta_0p049_ms"],
      "branches":result["branch_all_tokens"]}))
