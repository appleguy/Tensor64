#!/usr/bin/env python3
"""Offline BF16/Q4 full-logp comparison of conservative versus contextual EOS.

The ONLY change is routing source LFM <|endoftext|> ID124895 to
Ultra EOS0, alongside existing LFM <|im_end|> ID124900. This is
CONTEXT-DEPENDENT projection analysis, not tokenizer/model modification.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,math,time
from pathlib import Path
import numpy as np
try:
    from . import sco301_real_full_logp_projection_v1 as base
    from . import sco301_terminal_policy_projection_v1 as policy
except ImportError:
    import sco301_real_full_logp_projection_v1 as base
    import sco301_terminal_policy_projection_v1 as policy

BASE_SHA=base.MAPPING_SHA
DUAL_SHA="4f9a7eb8a09648770e0f7751366e1a66b8ff8c65fdcae919bcf6eb486c574212"
def rankK(mass,k):return float(np.partition(mass,-k)[-k:].sum())
def summarize(values):
    a=np.asarray(values,dtype=np.float64)
    return {"mean":float(a.mean()),"median":float(np.quantile(a,.5)),
            "p90":float(np.quantile(a,.9)),"p99":float(np.quantile(a,.99)),
            "max":float(a.max()),"above_0_005":int(np.sum(a>.005)),
            "above_0_001":int(np.sum(a>.001))}
def run(old_path,new_path,scorefiles):
    if base.hashfile(old_path)!=BASE_SHA or base.hashfile(new_path)!=DUAL_SHA:
        raise ValueError("mapped source/alternative sha changed")
    old=json.loads(old_path.read_text(encoding="utf-8"))
    new=json.loads(new_path.read_text(encoding="utf-8"))
    a=np.asarray(old["source_to_student_or_residual"],dtype=np.int32)
    b=np.asarray(new["source_to_student_or_residual"],dtype=np.int32)
    diff=np.flatnonzero(a!=b)
    if diff.tolist()!=[policy.ID_ENDOFTEXT] or a[policy.ID_ENDOFTEXT]!=base.STUDENT or b[policy.ID_ENDOFTEXT]!=0:
        raise ValueError("only native endoftext source ID may move to Ultra EOS")
    results={};duration=time.monotonic()
    for name,path in scorefiles.items():
        if base.checked_header(path)!=(128000,3380):
            raise ValueError("reference matrix format or row count mismatch")
        values=collections.defaultdict(list)
        with path.open("rb") as f:
            f.seek(20)
            for row in range(3380):
                data=f.read(128000*4)
                if len(data)!=512000:raise ValueError("short logged teacher row")
                l=np.frombuffer(data,dtype="<f4")
                if not np.isfinite(l).all():raise ValueError("bad native log-probs")
                p=np.exp(l.astype(np.float64))
                total=p.sum()
                if abs(float(total)-1)>4e-4:raise ValueError("source logp not normalized")
                dist=np.bincount(a,weights=p,minlength=base.STUDENT+1)/total
                old_res=float(dist[-1])
                endoftext=float(p[policy.ID_ENDOFTEXT]/total)
                dist[0]+=endoftext
                dist[-1]-=endoftext
                if dist[-1]<-1e-12 or abs(float(dist.sum())-1)>1e-8 or dist[1]!=0:
                    raise ValueError("terminal relabel violated probability conservation")
                new_res=float(max(0,dist[-1]))
                values["baseline_residual"].append(old_res)
                values["dual_terminal_residual"].append(new_res)
                values["original_endoftext_mass"].append(endoftext)
                values["dual_terminal_eos_mass"].append(float(dist[0]))
                values["projected_top32_mass"].append(rankK(dist[:base.STUDENT],32))
                values["projected_top64_mass"].append(rankK(dist[:base.STUDENT],64))
        results[name]={field:summarize(entries) for field,entries in values.items()}
    return {"schema":"sco301-real-LFM-to-Ultra-dual-EOS-contextual-projection-v1",
        "evidence":"HOST_GPU_RECORDED_CPU_REPROJECTED_UNCLEAN",
        "positions_per_arm":3380,"role":"train only","alternatives":["conservative","dual_terminator"],
        "conservative_map_sha256":BASE_SHA,"dual_map_sha256":DUAL_SHA,
        "source_model_logp_sha256":{name:base.hashfile(path) for name,path in scorefiles.items()},
        "source_id_changed":policy.ID_ENDOFTEXT,
        "student_target_id":0,
        "same_original_model_weights_and_student_tokenizer":True,
        "metrics":results,"duration_cpu_seconds":time.monotonic()-duration,
        "caveats":["Doc endoftext and assistant-message im_end are distinct source native semantics.",
                   "Dual mapping is defensible only when student output/target wants to terminate text/answer.",
                   "Independent response/validation assessment is still needed before promoting it globally.",
                   "All probabilities genuinely originate from the previous qualified 3380-row BF16/Q4 Base panel.",
                   "This is first-hop BPM projection; multi-hop exactness is not measured here.",
                   "No new GPU model run, tokenizer edit, or training performed."]}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("baseline","dual","bf16","q4","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only result")
    result=run(a.baseline,a.dual,{"bf16":a.bf16,"q4":a.q4})
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({"output":str(a.output),"sha256":base.hashfile(a.output),
     "bf16_base_residual":result["metrics"]["bf16"]["baseline_residual"],
     "bf16_dual_EOS_residual":result["metrics"]["bf16"]["dual_terminal_residual"],
     "bf16_dual_top32":result["metrics"]["bf16"]["projected_top32_mass"],
     "q4_dual_residual":result["metrics"]["q4"]["dual_terminal_residual"],
     "duration_seconds":result["duration_cpu_seconds"]},indent=2))
if __name__=="__main__":main()
