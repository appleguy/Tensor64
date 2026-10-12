#!/usr/bin/env python3
"""Read-only, fail-closed comparison of completed WRX80 training snapshots.

A change to the architecture is interpretable only when all *training bytes*
and sampling configuration match. Identical seed does NOT imply identical
randomly generated persona training corpus. A contaminated validation set
also prevents an independent-generalization claim.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SNAPSHOT=ROOT/"docs/research_notes/2026-10-11_wrx80_four_run_hash_verified_snapshot.json"
QUEUE=ROOT/"docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json"
MATCHED_HYPERPARAMS=("seed","steps","tokens_seen","batch_size","seq_len",
                     "gradient_accumulation","training_mix")
METRICS=("tps","val_nll_fineweb","val_nll_tinystories","val_nll_instruct",
         "persona_held_out","persona_overall")

def audit(data,source_reference,control,challenger,allowed_arch_difference):
    if data["schema"]!="t64-wrx80-training-results-evidence-v1":
        raise ValueError("unsupported evidence schema")
    if not data.get("shared_data_hashes_verified_against_mac_reference"):
        raise ValueError("unverified cross-host data hashes")
    hashes=data["dataset_sha256"]
    if not hashes or any(source_reference["source_data_pins"][k]["sha256"]!=v
                         for k,v in hashes.items()):
        raise ValueError("mismatch between observed WRX80 data and pinned Mac reference")
    items={x["name"]:x for x in data["runs"]}
    if len(items)!=len(data["runs"]):
        raise ValueError("duplicate source runs")
    a=items[control];b=items[challenger]
    errors=[]
    if not a["checkpoint_sha256"] or not b["checkpoint_sha256"]:
        errors.append("checkpoint digest absent")
    if a["persona_bin_sha256"]!=b["persona_bin_sha256"]:
        errors.append("synthetic persona training token bytes differ")
    for key in MATCHED_HYPERPARAMS:
        if a[key]!=b[key]:
            errors.append(f"unmatched training hyperparameter {key}")
    arch_diff={key:[a["arch"].get(key),b["arch"].get(key)]
               for key in set(a["arch"])|set(b["arch"])
               if a["arch"].get(key)!=b["arch"].get(key)}
    if set(arch_diff)!={allowed_arch_difference}:
        errors.append(f"architectural difference not isolated: {sorted(arch_diff)}")
    if a["checkpoint_sha256"]==b["checkpoint_sha256"]:
        errors.append("control and challenger checkpoints identical")
    score_deltas={key:round(b[key]-a[key],4) for key in METRICS}
    return {
        "schema":"t64-training-trial-equivalence-v1",
        "control":a["name"],"challenger":b["name"],
        "allowed_architecture_difference":allowed_arch_difference,
        "actual_architecture_differences":arch_diff,
        "input_dataset_hashes_equal":True,
        "synthetic_persona_hashes_equal":a["persona_bin_sha256"]==b["persona_bin_sha256"],
        "training_comparability_pass":not errors,
        "reasons_blocked":errors,
        "delta_challenger_minus_control":score_deltas,
        "independent_validation_verified":False,
        "source_rights_cleared_for_new_training":False,
        "claim_policy":"Historical results only. No architecture winner; trials confounded and validation has known contamination.",
        "launch_authorized":False,
        "writes_to_existing_runs":False,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--snapshot",type=Path,default=SNAPSHOT)
    ap.add_argument("--queue",type=Path,default=QUEUE)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise SystemExit("output already exists")
    data=json.loads(args.snapshot.read_text())
    queue=json.loads(args.queue.read_text())
    scenarios=[
        ("pilot10k_p0_hybrid_nr","pilot10k_p3_kvshare_nr","kv_share_loops"),
        ("t64cs_hybrid_50k_nr_20261011","t64cs_ablate_noengram_50k_nr_20261011","use_engram"),
    ]
    reports=[audit(data,queue,a,b,arch) for a,b,arch in scenarios]
    output={"schema":"t64-training-comparability-pair-bundle-v1",
            "snapshot_sha256":hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
            "queue_sha256":hashlib.sha256(args.queue.read_bytes()).hexdigest(),
            "scenarios":reports,"training_admission":False,
            "all_comparisons_valid":all(x["training_comparability_pass"] for x in reports)}
    with args.output.open("x") as f:
        json.dump(output,f,indent=2,sort_keys=True);f.write("\n")
    for report in reports:
        print(report["control"],"vs",report["challenger"],
              "comparable",report["training_comparability_pass"],
              "why",report["reasons_blocked"])
if __name__=="__main__":main()
