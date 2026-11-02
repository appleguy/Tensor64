"""Independent, NumPy-free C1 goldmap readback. Does not print private rows/IDs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dir",type=Path,required=True)
    args=ap.parse_args()
    p=args.dir/"UNCLEAN_C1_PRIVATE_GOLDMAP_ROWS_V1.jsonl"
    q=args.dir/"UNCLEAN_C1_AGGREGATE_STRATA_V1.json"
    if not p.is_file() or not q.is_file():
        raise FileNotFoundError("Both private and aggregate versioned output required")
    a=json.loads(q.read_text(encoding="utf8"))
    if a["source_scoping"].startswith("C1 scoring ONLY") is False or a["new_GPU_used"] is not False:
        raise ValueError("C1 data-role changed")
    if sha(p)!=a["private_row_file_sha256"]:
        raise ValueError("Original private row hash mismatch")
    counts=Counter()
    matches=Counter()
    mismatches=Counter()
    families=Counter()
    keys={}
    lines=0
    with p.open(encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            lines+=1
            model=r["model"]
            counts[model]+=1
            if model not in ("BF16","Q8_0","Q8_K_XL") or r["temperature"]!=1.0:
                raise ValueError("Unsupported quant/model identity")
            if not r["scoring_only_not_training"] or r["student_pad_mass"]!=0:
                raise ValueError("C1 role or PAD-zero violated")
            if r["original_eligibility_mask"]:
                matches[model]+=int(r["firsthop_gold_matches_ultra_gold"])
                mismatches[model]+=int(not r["firsthop_gold_matches_ultra_gold"])
                families[(model,r["source_family"])]+=1
            key=r["row_key_sha256"]
            keys.setdefault(model,set())
            if key in keys[model]:raise ValueError("Duplicate C1 numeric row")
            keys[model].add(key)
    if lines!=1980 or a["private_row_count"]!=lines or a["unreachable_Ultra_ordinary_ids"]!=49:
        raise ValueError("Source coverage/Unreachable IDs drift")
    if any(counts[m]!=660 or matches[m]!=582 or mismatches[m]!=24 for m in counts):
        raise ValueError("Expected source per-model row/mismatch counts drift")
    if set(counts)!={"BF16","Q8_0","Q8_K_XL"} or not(keys["BF16"]==keys["Q8_0"]==keys["Q8_K_XL"]):
        raise ValueError("Not source-parallel C1 rows")
    if not (a["max_source_full_mass_error"]<=5e-5 and a["max_CPU_v_GPU_firstbyte_event_abs_error"]<1e-5):
        raise ValueError("Unacceptable source/GPU mass mismatch")
    for model in counts:
        ag=a["aggregate"][model]
        if ag["direct_matches"]!=matches[model] or ag["mismatch_count"]!=mismatches[model]:
            raise ValueError("Aggregate/per-position disagreement")
        for fam,stat in ag["by_source_family"].items():
            if families[(model,fam)]!=stat["count"]:
                raise ValueError("Family count mismatch")
    print("INDEPENDENT_GOLDMAP_READBACK_OK",
          json.dumps({"aggregates_sha256":sha(q),"private_row_sha256":sha(p),
                      "rows":lines,"models":dict(counts),"direct_matches":dict(matches),
                      "mismatches":dict(mismatches),
                      "firsthop_unreachable_ultra_ids":49,
                      "max_cuda_cpu_byte_error":a["max_CPU_v_GPU_firstbyte_event_abs_error"],
                      "C1_training_authorized":False},sort_keys=True))


if __name__=="__main__":
    main()
