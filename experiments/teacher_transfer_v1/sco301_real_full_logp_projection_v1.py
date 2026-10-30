#!/usr/bin/env python3
"""Real original LFM Base BF16/Q4 recorded 128K-way log-probabilities -> Ultra16K.

OFFLINE CPU-ONLY analysis of previously completed native GPU1 run.
We do not load any model/GPU, train, or touch other agent's reserved slots.
All projections from full 128000 logp rows, BEFORE topK selection.
Host/UNCLEAN role. No raw private text in output.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,statistics,struct,time
from pathlib import Path
from collections import defaultdict
import numpy as np

MAPPING_SHA="9c6db7ff93bb9801f57466705f08e3de9d460122036e568e7380607b47b8e3c7"
ORIGINAL_TOKENIZER_SHA="c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
ULTRA_TOKENIZER_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
SOURCE_INPUTS_SHA=None # checked by content identities rather than unchecked filename
N=128000
STUDENT=16384
EOS=124900
TOPS=(32,64,128)

def hashfile(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda:f.read(4<<20),b""):h.update(piece)
    return h.hexdigest()

def checked_header(f:Path)->tuple[int,int]:
    size=f.stat().st_size
    with f.open("rb") as h:raw=h.read(20)
    if len(raw)!=20 or raw[:8]!=b"T64LP001":raise ValueError("logp native format magic/header mismatch")
    vocab,rows=struct.unpack("<IQ",raw[8:])
    if vocab!=N or size!=20+rows*vocab*4 or rows<1:
        raise ValueError("native logp full-vocab size/counter invalid")
    return vocab,rows

def percentile(series:list[float])->dict[str,float]:
    if not series:return {}
    x=np.asarray(series,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError("nonfinite metric")
    return {"mean":float(x.mean()),"median":float(np.quantile(x,.5)),
            "p90":float(np.quantile(x,.9)),"p99":float(np.quantile(x,.99)),
            "max":float(np.max(x)),"min":float(np.min(x))}

def measure_row(logp:np.ndarray,mp:np.ndarray,special_mask:np.ndarray,
                hole_mask:np.ndarray,*, gold:int,nll:float, row:int)->tuple[dict[str,float],np.ndarray]:
    if logp.shape!=(N,) or not np.isfinite(logp).all():
        raise ValueError("nonfinite or malformed full 128k teacher log-probability")
    if not 0<=gold<N or abs(float(-logp[gold])-nll)>2.5e-4:
        raise ValueError(f"teacher logp row {row}: gold-NLL sidecar mismatch")
    probs=np.exp(logp.astype(np.float64))
    total=float(probs.sum())
    if abs(total-1)>0.0004:raise ValueError(f"logp unnormalized at row {row}: {total}")
    # Use the exact full-logp normalization; no topK clipping before mapping.
    projected=np.bincount(mp,weights=probs,minlength=STUDENT+1)
    if projected.shape!=(STUDENT+1,) or abs(float(projected.sum())-total)>1e-9:
        raise ValueError(f"projection nonconserving at row {row}")
    if projected[1]!=0:
        raise ValueError("teacher probability assigned to Ultra PAD")
    residual=float(projected[STUDENT]/total)
    source_hole=float(np.sum(probs[hole_mask])/total)
    source_other_special=float(np.sum(probs[special_mask])/total)
    if abs(residual-source_hole-source_other_special)>2e-8:
        raise ValueError("residual decomposition inconsistent")
    source_native_top={k:float(np.partition(probs,-k)[-k:].sum()/total) for k in TOPS}
    target_top={k:float(np.partition(projected[:STUDENT],-k)[-k:].sum()/total) for k in TOPS}
    # The residual remains separate and is NEVER renormalized into student IDs.
    entropy_native=float(-np.dot(probs,logp.astype(np.float64))/total)
    positive=projected>0
    entropy_projected=float(-np.sum((projected[positive]/total)*np.log(projected[positive]/total)))
    metrics={
      "residual":residual,"orphan_output_mass":source_hole,
      "nonEOS_special_mass":source_other_special,
      "eos_mass":float(projected[0]/total),
      "native_entropy_nats":entropy_native,
      "projected_entropy_nats":entropy_projected,
      "normalized_logp_total":total,
    }
    for k in TOPS:
        metrics[f"source_top{k}_absolute_mass"]=source_native_top[k]
        metrics[f"projected_top{k}_absolute_mass"]=target_top[k]
        metrics[f"projected_top{k}_conditional_given_mapped"]=target_top[k]/(1-residual)
        metrics[f"source_top{k}_tail_mass"]=1-source_native_top[k]
        metrics[f"post_projection_top{k}_discarded_including_residual"]=1-target_top[k]
    return metrics,projected/total

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("mapping","inputs","panel","reference_rows","candidate_rows","reference_logp","candidate_logp","sequence_exit","output"):
        ap.add_argument("--"+k.replace("_","-"),type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only analysis")
    t0=time.monotonic()
    if hashfile(a.mapping)!=MAPPING_SHA:raise ValueError("source-to-Ultra map SHA changed")
    m=json.loads(a.mapping.read_text(encoding="utf-8"))
    if (m["source_model_output_width"]!=N or m["target_student_output_width"]!=STUDENT
        or m["student_sha256"]!=ULTRA_TOKENIZER_SHA):
        raise ValueError("wrong native Ultra/student mapping")
    mp=np.asarray(m["source_to_student_or_residual"],dtype=np.int32)
    if mp.shape!=(N,) or mp[EOS]!=0 or bool(np.any(mp==1)) or bool(np.any((mp<0)|(mp>STUDENT))):
        raise ValueError("map EOS/PAD/bounds invalid")
    parents=json.loads(a.inputs.read_text(encoding="utf-8"))
    if (parents["role"]!="train" or parents["label"]!="UNCLEAN" or
        parents["teacher_tokenizer_sha256"]!=ORIGINAL_TOKENIZER_SHA or
        parents["student_tokenizer_sha256"]!=ULTRA_TOKENIZER_SHA):
        raise ValueError("parent source/tokenizer and data role changed")
    panel=json.loads(a.panel.read_text(encoding="utf-8"))
    if panel["role"]!="train" or panel["label"]!="UNCLEAN":
        raise ValueError("not a pinned training-only scoring panel")
    exitlog=json.loads(a.sequence_exit.read_text(encoding="utf-8"))
    jobs=exitlog.get("jobs",[])
    if len(jobs)!=4 or any(job.get("exitCode")!=0 for job in jobs) or not exitlog.get("finishedAtUtc"):
        raise ValueError("original scoring run not completely closed/successful")
    v1,nref=checked_header(a.reference_logp)
    v2,ncand=checked_header(a.candidate_logp)
    if (v1,nref)!=(v2,ncand):raise ValueError("paired score matrix shape mismatch")
    docs=panel["documents"]
    expected_order=[(d["sample_id"],i) for d in docs for i in range(d["teacher_tokens"])]
    if nref!=len(expected_order):raise ValueError("score rows not bounded to panel")
    def read_sidecars(file):
        with file.open("r",encoding="utf-8") as f:
            rows=[json.loads(line) for line in f if line.strip()]
        observed=[(r["window_id"],r["token_index"]) for r in rows]
        if observed!=expected_order:raise ValueError("scorer output row ordering not aligned with documented panel")
        return rows
    r_ref=read_sidecars(a.reference_rows)
    r_cand=read_sidecars(a.candidate_rows)
    for i,(r,c) in enumerate(zip(r_ref,r_cand)):
        if r["gold_teacher_id"]!=c["gold_teacher_id"]:
            raise ValueError(f"paired gold reference mismatch at {i}")
    # Original tokenizer added IDs and model output gaps from pinned WRX score inputs.
    # All source output IDs that cannot be mapped to an Ultra byte prefix
    # are either one of 123 non-EOS LFM native AddedTokens or one of 2983 holes.
    original_native=np.zeros(N,dtype=np.bool_)
    # Load immutable original tokenizer from parent model metadata path (not data).
    source_tokenizer=a.inputs.parent.parent.parent/"sco139/models/LFM2.5-8B-A1B-Base/tokenizer.json"
    # Inputs path cannot be used to infer source tokenizer location; the
    # source model is an explicit E: location whose bytes are separately SHA-pinned.
    source_tokenizer=Path(r"E:\Tensor64\sco139\models\LFM2.5-8B-A1B-Base\tokenizer.json")
    if hashfile(source_tokenizer)!=ORIGINAL_TOKENIZER_SHA:
        raise ValueError("original teacher tokenizer file identity changed")
    document=json.loads(source_tokenizer.read_text(encoding="utf-8"))
    src_added={int(x["id"]) for x in document["added_tokens"]}
    if len(src_added)!=124 or EOS not in src_added:
        raise ValueError("original native special token list changed")
    for source_id in src_added-{EOS}: original_native[source_id]=True
    missing=mp==STUDENT
    orphan_mask=missing&(~original_native)
    if int(orphan_mask.sum())!=2983 or int(original_native.sum())!=123:
        raise ValueError("source output orphan/native special accounting changed")
    if bool(np.any(~missing&original_native)) or bool(np.any(orphan_mask&original_native)):
        raise ValueError("residual class overlap")
    cohort={"bf16":defaultdict(list),"q4":defaultdict(list)}
    doccohort={name:{d["sample_id"]:defaultdict(list) for d in docs} for name in cohort}
    paired_metrics=defaultdict(list)
    # Preserve only aggregate statistics and document identifiers, NOT raw text or full logits.
    with a.reference_logp.open("rb") as f1,a.candidate_logp.open("rb") as f2:
        f1.seek(20);f2.seek(20)
        for i,row_key in enumerate(expected_order):
            raw1=f1.read(N*4);raw2=f2.read(N*4)
            if len(raw1)!=N*4 or len(raw2)!=N*4:raise ValueError("truncated full logp row")
            l1=np.frombuffer(raw1,dtype="<f4")
            l2=np.frombuffer(raw2,dtype="<f4")
            if any(not math.isfinite(float(x["gold_nll_nats"])) for x in (r_ref[i],r_cand[i])):
                raise ValueError("nonfinite score reference NLL")
            one,p1=measure_row(l1,mp,original_native,orphan_mask,gold=r_ref[i]["gold_teacher_id"],
                               nll=float(r_ref[i]["gold_nll_nats"]),row=i)
            two,p2=measure_row(l2,mp,original_native,orphan_mask,gold=r_cand[i]["gold_teacher_id"],
                               nll=float(r_cand[i]["gold_nll_nats"]),row=i)
            for key,measurements in (("bf16",one),("q4",two)):
                for metric,val in measurements.items():
                    cohort[key][metric].append(val)
                    doccohort[key][row_key[0]][metric].append(val)
            paired_metrics["q4_minus_bf16_projected_top32_mass"].append(two["projected_top32_absolute_mass"]-one["projected_top32_absolute_mass"])
            paired_metrics["q4_minus_bf16_residual_mass"].append(two["residual"]-one["residual"])
            mask=p1>0
            # Both full vectors are normalized, but may contain tiny underflow.
            q=np.maximum(p2,1e-300)
            kl=float(np.sum(p1[mask]*(np.log(p1[mask])-np.log(q[mask]))))
            paired_metrics["KL_bf16_to_q4_projected_nats"].append(max(0.,kl))
            if (i+1)%500==0:print(json.dumps({"row_progress":i+1,"total":nref,"elapsed_seconds":round(time.monotonic()-t0,1)}),flush=True)
    # For model-fidelity follow-up, make a distributional summary and a doc-mean
    # summary to avoid treating adjacent teacher rows as independent documents.
    def summaries(c):
        return {k:percentile(v) for k,v in c.items()}
    bydoc={name:{k:percentile([float(np.mean(doccohort[name][doc][k])) for doc in doccohort[name]])
                 for k in cohort[name]} for name in cohort}
    hashes={name:hashfile(path) for name,path in [
        ("input_manifest",a.inputs),("panel",a.panel),("reference_rows",a.reference_rows),
        ("candidate_rows",a.candidate_rows),("bf16_logp",a.reference_logp),
        ("q4_logp",a.candidate_logp),("sequence_exit",a.sequence_exit)]}
    out={
      "schema":"sco301-real-LFM125k-to-native-Ultra16k-projection-v1",
      "label":"HOST_GPU_RECORDED_CPU_REPROJECTED_UNCLEAN",
      "teacher":"LiquidAI/LFM2.5-8B-A1B-Base pinned original 128K-output model, BF16 and published Q4_K_M",
      "original_teacher_tokenizer_sha256":ORIGINAL_TOKENIZER_SHA,
      "student_tokenizer_sha256":ULTRA_TOKENIZER_SHA,
      "projection_sha256":MAPPING_SHA,"source_hashes":hashes,
      "data_role":"train (prior SCO-265 16-prefix panel), not held-out",
      "windows":len(docs),"positions":nref,"full_vocab_rows":N,
      "model_gpu_launch_in_this_study":False,"trained_in_this_study":False,
      "recorded_model_result_classes":{"bf16":"published source weights in BF16 GGUF","q4":"published professional Q4_K_M GGUF"},
      "per_row":{name:summaries(cohort[name]) for name in cohort},
      "per_document_mean":bydoc,
      "paired":summaries(paired_metrics),
      "loss_normalization":"full 128K source logp, no pre-projection topK truncation; 16K+residual mass sums to 1",
      "topK_policy":"K ordinary Ultra student target classes INCLUDING EOS, residual separate; retained absolute mass and conditional mapped mass BOTH reported",
      "residual_breakdown":"123 non-EOS source native specials + 2983 unassigned source output IDs",
      "gold_token_order_verified":True,"checkpoint_exit_all_four_jobs_zero":True,
      "duration_seconds":time.monotonic()-t0,
      "limitations":[
        "This measures actual prior logged LFM Base BF16/Q4 probabilities, NOT Qwen3.8, not student response quality.",
        "Source train-role 16-prefix panel is UNCLEAN, selected and not source-family-independent.",
        "Prompt/text boundary source-selection claims are inherited from SCO-139/SCO-265; not newly re-tokenized from raw text in this run.",
        "16K first-hop projected classes are approximate: one teacher token can span multiple student tokens and vice versa.",
        "Full 128K logit projection is needed before topK cache creation; no teacher probability mass is dropped without residual accounting.",
        "No inference model was loaded, so GPU2 GLM service, other agents and prior teacher healing pause were untouched.",
      ]
    }
    with a.output.open("x",encoding="utf-8") as f:json.dump(out,f,indent=2,sort_keys=True)
    print(json.dumps({"output":str(a.output),"receipt_sha256":hashfile(a.output),
      "windows":len(docs),"positions":nref,
      "bf16_residual":out["per_row"]["bf16"]["residual"],
      "bf16_top32_projected":out["per_row"]["bf16"]["projected_top32_absolute_mass"],
      "q4_residual":out["per_row"]["q4"]["residual"],
      "paired_projected_KL":out["paired"]["KL_bf16_to_q4_projected_nats"],
      "duration_seconds":out["duration_seconds"]},indent=2))

if __name__=="__main__":main()
