"""Post-freeze v1 PI-fast diagnostic, explicitly forbids fv2/cv2 captures.

Physical busy spans are descriptive interval measures and OVERLAP; they must
never be summed into a non-overlapping wall-time budget.
"""
from __future__ import annotations
import csv,json,hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median
from .calibration import _read,_main_sequence,_classify,calibrate
from .freeze_shape import BROOT,BSESSIONS
from .freeze_pifast import PI_RATIO,scaled
from .resim import TokenSim

CAP=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_pifast/captures")
SESSIONS={
 "ctrl":["20261022T201925Z_ctrl_r1","20261022T204540Z_ctrl_r2","20261022T205321Z_ctrl_r3"],
 "fast":["20261022T203021Z_fast_r1","20261022T203801Z_fast_r2"],
}
CASES=("p5_sd8_hold_steady","p5_sd8_sched_steady")
OUT=Path(__file__).parent/"results/pifast_v1_causal_diagnosis.json"

def ms(t):return t/46875

def clip(a,b,lo,hi):return max(0,min(hi,b)-max(lo,a))

def physical(session,case):
    assert session in sum(SESSIONS.values(),[])
    assert case in CASES
    path=CAP/session/"trace"/f"{case}.csv"
    rows=_read(path)
    starts=[z["tick"] for z in rows if z["kind"]=="TOKEN_BEG"]
    assert len(starts)==4
    out=[]
    # NOTE: _main_sequence has one blank/dropped SD marker in fast cases
    # because their early token_start service occurs before the trace-derived
    # slow-ROM CPU program's first stage. It still classifies CPU work.
    ops,_,_=_main_sequence(rows)
    category,_=_classify(ops)
    for t in (1,2):
        lo,hi=starts[t:t+2]
        curr={"token":t,"wall_ms":ms(hi-lo)}
        main=defaultdict(int)
        for instruction,typ in zip(ops,category):
            # Exclusive CPU work, duration belongs immediately BEFORE marker.
            # For each steady window, clip its backward-time support; the
            # serialized source main trace makes the assignment unique.
            # Interruption was already subtracted in _main_sequence.
            kind,arg,detail,dur=instruction
            main[typ]+=dur if kind=="TOKEN_BEG" and arg in (t,t+1) else 0
        # More accurate per-token category, using op occurrence indices.
        idx=[i for i,x in enumerate(ops) if x[0]=="TOKEN_BEG"]
        agg=defaultdict(int)
        for i in range(idx[t]+1,idx[t+1]+1):
            agg[category[i]]+=ops[i][3]
        curr.update({k+"_CPU_work_ms":ms(agg[k]) for k in ("stage_cpu","cache_cpu","cpu_unattributed_gaps")})
        intervals={
          "rsp_wait":("RSP_WAIT_BEG","RSP_WAIT_END"),
          "fence_wait_total":("FENCE_BEG","FENCE_END"),
          "sd_job":("SD_JOB_BEG","SD_JOB_END"),
          "isr":("ISR_ENTER","ISR_EXIT"),
          "stage_wall":("STAGE_BEG","STAGE_END")
        }
        for label,(begin,end) in intervals.items():
            stack=defaultdict(list);total=0
            for z in rows:
                if z["kind"]==begin:stack[z["arg"]].append(z["tick"])
                elif z["kind"]==end and stack[z["arg"]]:
                    start=stack[z["arg"]].pop()
                    total+=clip(start,z["tick"],lo,hi)
            curr[label+"_ms"]=ms(total)
        issues={};busy=0
        for z in rows:
            if z["kind"]=="PI_ISSUE":issues[z["arg"]]=z["tick"]
            elif z["kind"]=="PI_COMPLETE" and z["arg"] in issues:
                busy+=clip(issues.pop(z["arg"]),z["tick"],lo,hi)
        curr["PI_busy_ms"]=ms(busy)
        curr["PI_idle_ms"]=curr["wall_ms"]-curr["PI_busy_ms"]
        jobs=[z for z in rows if z["kind"]=="SD_JOB_BEG" and lo<=z["tick"]<hi]
        curr["SD_start_offsets_ms"]=[ms(z["tick"]-lo) for z in jobs]
        curr["SD_reason_codes"]=[z["arg"] for z in jobs]
        curr["SD_PI_WAIT_span_ms"]=0.
        begins=[]
        for z in rows:
            if z["kind"]=="SD_PI_WAIT_BEG":begins.append(z["tick"])
            elif z["kind"]=="SD_PI_WAIT_END" and begins:
                curr["SD_PI_WAIT_span_ms"]+=ms(clip(begins.pop(),z["tick"],lo,hi))
        out.append(curr)
    return {"session":session,"trace_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"tokens":out}

def simulated(policy,ratio,legacy):
    c=calibrate("p5_sd8_hold_steady",capture_root=BROOT,sessions=BSESSIONS)
    m=TokenSim(scaled(c,ratio) if ratio!=1.0 else c,policy,stage_check=False,
      legacy_sd_boundary=legacy)
    p=m.run()
    out=[]
    for t in (1,2):
        lo,hi=p.token_starts[t:t+2];d={"token":t,"wall_ms":ms(hi-lo)}
        by=defaultdict(int)
        for kind,start,end,detail in p.operation_spans:
            val=clip(start,end,lo,hi)
            if kind=="cpu":
                by[detail.split(":")[0]+"_CPU_work"]+=val
                if detail=="fence_poll_overhead":by["fence_poll"]+=val
            else:by[kind]+=val
        for key in ("pi","rsp","rsp_wait","pi_fence","fence_poll","sd","sd_pi_wait","isr",
                    "stage_cpu_CPU_work","cache_cpu_CPU_work","cpu_unattributed_gaps_CPU_work"):
            d[key+"_ms"]=ms(by[key])
        d["PI_busy_ms"]=d["pi_ms"]
        d["PI_idle_ms"]=d["wall_ms"]-d["PI_busy_ms"]
        d["SD_start_offsets_ms"]=[ms(x["start_tick"]-lo) for x in m.sd_service_records if x["token"]==t]
        d["SD_reason_codes"]=[x["job_reason_code"] for x in m.sd_service_records if x["token"]==t]
        out.append(d)
    return {"model":"SIM legacy (old freeze)" if legacy else "SIM corrected source schedule",
      "wall_ms_per_token":p.ms(),"tokens":out}

def main():
    out={"kind":"MEASURED-PHYS v1 valid SD case vs simulated old/fixed PI rate", "cases":{}}
    for case in CASES:
        policy="hold" if "hold" in case else "sched"
        sets={kind:[physical(sess,case) for sess in sessions] for kind,sessions in SESSIONS.items()}
        models={
         "ctrl":simulated(policy,1.,False),
         "fast_legacy":simulated(policy,PI_RATIO,True),
         "fast_fixed":simulated(policy,PI_RATIO,False)
        }
        medians={}
        for rate,runs in sets.items():
            nums=defaultdict(list)
            for run in runs:
                for tok in run["tokens"]:
                    for k,v in tok.items():
                        if k.endswith("_ms") and isinstance(v,(int,float)):
                            nums[k].append(v)
            medians[rate]={k:median(v) for k,v in nums.items()}
        out["cases"][case]={"sessions":sets,"physical_medians":medians,"models":models,
          "miss_old_ms":models["fast_legacy"]["wall_ms_per_token"]-medians["fast"]["wall_ms"],
          "miss_fixed_ms":models["fast_fixed"]["wall_ms_per_token"]-medians["fast"]["wall_ms"],
          "removed_false_wait_ms":(sum(x["sd_pi_wait_ms"] for x in models["fast_legacy"]["tokens"])/2),
        }
    OUT.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    for c,x in out["cases"].items():
        print(c, "old SIM",round(x["models"]["fast_legacy"]["wall_ms_per_token"],3),
              "new SIM",round(x["models"]["fast_fixed"]["wall_ms_per_token"],3),
              "phys med",round(x["physical_medians"]["fast"]["wall_ms"],3),
              "old_err",round(x["miss_old_ms"],3),"new_err",round(x["miss_fixed_ms"],3),
              "false PI wait",round(x["removed_false_wait_ms"],3))
        for rate in ("ctrl","fast"):
            f=x["physical_medians"][rate]
            print(" PHYS",rate, {k:round(v,3) for k,v in f.items()
                 if k in ("wall_ms","PI_busy_ms","PI_idle_ms","rsp_wait_ms",
                          "stage_cpu_CPU_work_ms","cache_cpu_CPU_work_ms",
                          "cpu_unattributed_gaps_CPU_work_ms","sd_job_ms",
                          "fence_wait_total_ms","isr_ms","SD_PI_WAIT_span_ms")})
if __name__=="__main__":main()
