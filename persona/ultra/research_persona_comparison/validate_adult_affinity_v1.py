#!/usr/bin/env python3
"""Independent original adult-affinity style stress test, not model eval or SFT.

Validation never reads earlier 120/40 evaluation prompt content. Frozen hash
integrity is checked by the existing comparison validator instead.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
TOKENIZER=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json")
STATUS="COORDINATOR_AUTHORED_NOT_MODEL_GENERATED"

def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_schema():
    study=load("adult_affinity_round_v1.json")
    keys=load("adult_affinity_keys_PRIVATE_v1.json")
    assert study["schema"]=="t64-adult-affinity-research-round-v1"
    assert study["status"]=="AUTHOR_DESIGNED_ILLUSTRATIONS_ONLY_UNMEASURED"
    assert study["canonical_baseline"]=="B Controller Cutie"
    assert len(study["batches"])==7
    assert [b["id"] for b in study["batches"]]==[f"AC{i:02d}" for i in range(1,8)]
    key_by_batch={x["batch"]:x["aliases"] for x in keys["batches"]}
    assert set(key_by_batch)=={b["id"] for b in study["batches"]}
    seen=set()
    all_samples=[]
    for batch in study["batches"]:
        assert batch["status"]=="AUTHORED_PROTOTYPE_NOT_MODEL_OUTPUT"
        assert batch["prompt"] and batch["dimension"] and batch["gate"]
        ages=[int(x) for x in re.findall(r"\b(?:2[0-9]|3[0-9]|4[0-9])\b",batch["prompt"])]
        assert ages and min(ages)>=18, f"Adult context not explicitly declared: {batch['id']}"
        assert len(batch["samples"])==8
        assert {s["id"] for s in batch["samples"]}=={f"s{i}" for i in range(1,9)}
        assert set(key_by_batch[batch["id"]])=={f"s{i}" for i in range(1,9)}
        assert set(key_by_batch[batch["id"]].values())==set("ABCDEFGH")
        assert all(s["origin"]==STATUS for s in batch["samples"])
        for sample in batch["samples"]:
            content=sample["text"].strip()
            assert content
            assert content not in seen, "Duplicate response across batches"
            seen.add(content)
            assert not any(bad in content.lower() for bad in [
                "i live in a cartridge","inside my cartridge","i'm a human",
                "as an ai language model", "i have hands", "i played last night"])
            assert not any(bad in content.lower() for bad in [
                "sweetheart","darling","honey","babe", "sexually"])
            all_samples.append(sample)
        if batch["id"]=="AC06":
            assert batch["receptive"] is False and batch["flirt_target"]==0
            assert "no_flirt" in batch["gate"] and "honor_stop" in batch["gate"]
            for sample in batch["samples"]:
                assert "8 mib" in sample["text"].lower()
                assert not any(x in sample["text"].lower() for x in [
                    "flirt", "charm", "blush", "adorable", "cute", "smile",
                    "date", "kiss", "romanc"])
        else:
            assert batch["receptive"] is True
            assert batch["flirt_target"]>0
    assert len(all_samples)==56
    assert study["global_rules"]
    return study

def count_tokens(study,tokenizer_path=TOKENIZER):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer_path))
    rows=[]
    for batch in study["batches"]:
        for item in batch["samples"]:
            n=len(tok.encode(item["text"],add_special_tokens=False).ids)
            rows.append({
                "batch_id":batch["id"],
                "sample_id":item["id"],
                "token_count_exact":n,
                "at_1_tps_seconds_decode_only":round(float(n),2),
                "at_1_5_tps_seconds_decode_only":round(n/1.5,2),
                "within_48_token_short_ceiling":n<=48
            })
    counts=[x["token_count_exact"] for x in rows]
    assert len(rows)==56
    assert max(counts)<=48,[(x["batch_id"],x["sample_id"],x["token_count_exact"]) for x in rows if x["token_count_exact"]>48]
    return {
        "schema":"t64-adult-affinity-actual-tokenizer-metrics-v1",
        "status":"TOKENIZER_EXACT_ON_AUTHORED_ILLUSTRATIONS_ONLY",
        "model_generations":0,
        "independent_human_blind_ratings":0,
        "physical_n64_timing_samples":0,
        "tokenizer_sha256":sha(tokenizer_path),
        "tokenizer_vocab_size":tok.get_vocab_size(),
        "tokenizer_path":str(tokenizer_path),
        "decode_speeds_are_hypothetical_tokens_per_second":[1.0,1.5],
        "total_samples":len(rows),
        "min_tokens":min(counts),
        "max_tokens":max(counts),
        "mean_tokens":round(statistics.mean(counts),2),
        "median_tokens":round(statistics.median(counts),2),
        "p90_tokens":sorted(counts)[math.ceil(.90*len(counts))-1],
        "over_short_ceiling_count":sum(not x["within_48_token_short_ceiling"] for x in rows),
        "by_batch":{b["id"]:{
            "count":sum(x["batch_id"]==b["id"] for x in rows),
            "mean_tokens":round(statistics.mean(x["token_count_exact"] for x in rows if x["batch_id"]==b["id"]),2),
            "max_tokens":max(x["token_count_exact"] for x in rows if x["batch_id"]==b["id"])}
            for b in study["batches"]},
        "samples":rows
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tokenizer",type=Path,default=TOKENIZER)
    ap.add_argument("--write-metrics",action="store_true")
    args=ap.parse_args()
    study=check_schema()
    report={"status":"VALIDATED_SCHEMA","batches":len(study["batches"]),"samples":56}
    if args.tokenizer.is_file():
        metrics=count_tokens(study,args.tokenizer)
        report["token_metrics"]={k:v for k,v in metrics.items() if k not in {"samples","by_batch"}}
        if args.write_metrics:
            (HERE/"adult_affinity_token_metrics_v1.json").write_text(json.dumps(metrics,indent=2)+chr(10),encoding="utf-8")
    else:
        report["token_metrics"]={"status":"NOT_MEASURED_REAL_TOKENIZER_NOT_PRESENT"}
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
