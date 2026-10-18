#!/usr/bin/env python3
"""Analyze actual timestamped training-token throughput without touching a trainer.

Reported training tokens/sec are input+target tokens processed, NOT generation
tokens/sec or measured N64 inference. GPU utilization and hardware identity
are intentionally outside this log parser. All outputs are create-only.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, statistics
from pathlib import Path

def sha(path: Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def quantile(a, q):
    if not a: return None
    return sorted(a)[round((len(a)-1)*q)]

def load_records(path: Path):
    records=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record=json.loads(line)
            if "step" in record and "tokens_seen" in record and "time" in record:
                records.append(record)
    if not records:
        raise ValueError("no timestamped training progress records")
    for last,now in zip(records,records[1:]):
        if now["step"]<=last["step"] or now["tokens_seen"]<=last["tokens_seen"]:
            raise ValueError("non-monotonic progress: possible resume/duplicate log")
    return records

def summarize(records, metadata):
    args=metadata.get("args",{})
    cfg=metadata.get("arch_config",{})
    distributed=metadata.get("distributed",{})
    world_size=int(distributed.get("world_size",1))
    if world_size<1: raise ValueError("invalid distributed world size in training metadata")
    steps=int(args["steps"]); qat_step=int(float(args.get("qat_start_frac",0.75))*steps)
    b=int(args["batch_size"]); seq=int(args["seq_len"]); accum=int(args.get("grad_accum",1))
    sample_step=b*seq*accum*world_size
    if any(now["tokens_seen"]-last["tokens_seen"] != (now["step"]-last["step"])*sample_step
           for last,now in zip(records,records[1:])):
        raise ValueError("token accounting differs from batch*seq*gradient accum")
    intervals=[]
    for left,right in zip(records,records[1:]):
        elapsed=(dt.datetime.fromisoformat(right["time"])-dt.datetime.fromisoformat(left["time"])).total_seconds()
        if elapsed<=0: raise ValueError("nonpositive progress timestamp gap")
        phase=("pre_qat" if right["step"]<qat_step else
               "post_qat" if left["step"]>=qat_step else "qat_transition")
        includes_validation=any(k.startswith("val_nll_") for k in right)
        includes_checkpoint=("checkpoint" in right or "persona_overall" in right)
        interval={"start":left["step"],"end":right["step"],"seconds":elapsed,
                  "tokens":right["tokens_seen"]-left["tokens_seen"],
                  "throughput_tok_s":round((right["tokens_seen"]-left["tokens_seen"])/elapsed,1),
                  "phase":phase,"validation_end":includes_validation,
                  "checkpoint_end":includes_checkpoint,
                  "steady_interval":right["step"]-left["step"]==int(args.get("log_every",100))
                    and not includes_validation and not includes_checkpoint}
        intervals.append(interval)
    by_phase={}
    for phase in ("pre_qat","qat_transition","post_qat"):
        a=[r for r in intervals if r["phase"]==phase]
        if not a:continue
        tok=sum(r["tokens"] for r in a); el=sum(r["seconds"] for r in a)
        st=[r["throughput_tok_s"] for r in a if r["steady_interval"]]
        by_phase[phase]={"intervals":len(a),"tokens":tok,
                         "inclusive_elapsed_seconds":round(el,1),
                         "inclusive_tokens_per_second":round(tok/el,1),
                         "steady_interval_p10_tps":quantile(st,.10),
                         "steady_interval_median_tps":statistics.median(st) if st else None,
                         "steady_interval_p90_tps":quantile(st,.90),
                         "steady_interval_count":len(st)}
    return {"schema":"t64-cross-host-training-speed-audit-v1",
            "model_config":{k:cfg.get(k) for k in ("d_model","n_physical_layers","loops","use_moe","use_engram",
                         "shared_ffn_hidden","num_experts","top_k","kv_share_loops","route_mode")},
            "batch_size":b,"seq_len":seq,"grad_accum":accum,"world_size":world_size,
            "global_batch_tokens_per_step":sample_step,"qat_start_step":qat_step,
            "first_step":records[0]["step"],"last_step":records[-1]["step"],
            "completed":records[-1]["step"]>=steps,
            "last_cumulative_tps":records[-1].get("tok_s"),
            "last_time":records[-1]["time"],
            "phase_rates":by_phase,
            "scope":"timestamped train progress, includes evaluation/checkpoint delays in inclusive rates",
            "comparison_warning":"Different model shapes, MoE, batches, QAT or hardware cannot be ranked via raw tps alone",
            "not_an_inference_benchmark":True}

def analyze_dir(run:Path):
    logs=run/"progress.jsonl"; meta=run/"run_meta.json"
    out=summarize(load_records(logs),json.loads(meta.read_text(encoding="utf-8")))
    out["progress_sha256"]=sha(logs)
    out["metadata_sha256"]=sha(meta)
    out["run_name"]=run.name
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run_dirs",type=Path,nargs="+")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise SystemExit("Output exists; refusing overwrite")
    rows=[analyze_dir(p) for p in args.run_dirs]
    names=[r["run_name"] for r in rows]
    if len(names)!=len(set(names)):raise ValueError("duplicate run names")
    result={"schema":"t64-cross-host-training-throughput-bundle-v1","runs":rows,
            "training_admission":False,"changes_training":False}
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    for row in rows:
        print(row["run_name"],"latest_tps",row["last_cumulative_tps"],
              "phase inclusive", {k:v["inclusive_tokens_per_second"] for k,v in row["phase_rates"].items()})
if __name__=="__main__":main()
