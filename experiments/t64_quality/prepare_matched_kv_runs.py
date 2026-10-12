#!/usr/bin/env python3
"""Create-only, NON-EXECUTING A1/A2 shared-KV pilot queue from a completed run.

Pins actual training bytes (including the pre-existing synthetic persona bin).
Only a separate admission/scheduler may materialize run dirs and launch.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path

DATA_FILES=("train_fineweb.bin","val_fineweb.bin","train_tinystories.bin",
"val_tinystories.bin","train_instruct.bin","val_instruct.bin",
"tokenizer/tokenizer.json","tokenizer/tokenizer_config.json",
"tokenizer/special_tokens_map.json")

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(4*1024*1024),b""):
            h.update(part)
    return h.hexdigest()

def artifact(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing/symlink input: "+str(path))
    return {"file":path.name,"bytes":path.stat().st_size,"sha256":sha(path)}

def generate(baseline,data_dir,target_root,steps=10000):
    base_path=baseline/"run_meta.json"
    info=json.loads(base_path.read_text(encoding="utf-8"))
    a=info["args"]; cfg=info["arch_config"]
    if not (cfg["n_physical_layers"]==4 and cfg["loops"]==3 and
            cfg["n_kv_heads"]==2 and cfg["d_model"]==512 and
            cfg["shared_ffn_hidden"]==1408 and
            cfg["use_moe"] is False and cfg["use_engram"] is False):
        raise ValueError("baseline incompatible with isolated two-arm KV comparison")
    if cfg.get("kv_share_loops",False) is not False:
        raise ValueError("control must start unshared")
    if int(a["steps"])!=50000:
        raise ValueError("baseline not expected completed 50k reference")
    progress=json.loads((baseline/"progress.json").read_text())
    if int(progress["step"])!=50000:raise ValueError("reference did not finish")
    if steps<100 or steps>50000:raise ValueError("pilot steps out of bounds")
    if target_root.is_symlink():raise ValueError("symlink target root")
    seed=int(a["seed"]);batch=int(a["batch_size"]);seq=int(a["seq_len"])
    sample_toks=steps*batch*seq*int(a.get("grad_accum",1))
    if a["mix"]!="fineweb=0.45,tinystories=0.20,instruct=0.33,persona=0.02":
        raise ValueError("unexpected source mix")
    pins={}
    for item in DATA_FILES:
        path=data_dir/item
        pins[item]={"bytes":path.stat().st_size,"sha256":sha(path)}
    persona=baseline/"train_persona.bin"
    if not persona.is_file():raise ValueError("no reference persona tokens")
    persona_pin=artifact(persona)
    base_cfg={key:cfg[key] for key in (
        "d_model","n_heads","n_kv_heads","head_dim","n_physical_layers","loops",
        "shared_ffn_hidden","use_moe","use_engram","core_resident")}
    executable=[
        "--data-dir",str(data_dir),"--steps",str(steps),
        "--batch-size",str(batch),"--seq-len",str(seq),
        "--grad-accum",a.get("grad_accum","1"),
        "--mix",a["mix"],"--seed",str(seed),
        "--lr",a["lr"],"--min-lr-frac",a["min_lr_frac"],
        "--warmup",str(min(int(a["warmup"]),max(100,steps//10))),
        "--weight-decay",a["weight_decay"],
        "--engram-lr-mult",a["engram_lr_mult"],"--aux-coef",a["aux_coef"],
        "--persona-pairs",a["persona_pairs"],
        "--qat-start-frac",a["qat_start_frac"],
        "--log-every",a["log_every"],
        "--val-every",a["val_every"],
        "--val-seqs",a["val_seqs"],
        "--ckpt-every",a["ckpt_every"],
        "--persona-samples",a["persona_samples"],
        "--device","mps","--no-resume"]
    jobs=[]
    for name,share in (("A1_unsharedKV",False),("A2_sharedKV",True)):
        arch=dict(base_cfg,kv_share_loops=share)
        dirname=f"t64cs_kvmatched_{name}_{steps}steps_20261011"
        folder=target_root/dirname
        if folder.exists():raise ValueError("run path already exists: "+str(folder))
        jobs.append({"name":name,"status":"PREPARED_NOT_LAUNCHED",
                     "target_dir":str(folder),"steps":steps,"effective_training_tokens":sample_toks,
                     "arch":arch,
                     "trainer_argv":["/opt/anaconda3/bin/python3","-u",
                        "experiments/t64_quality/train_t64cs.py",
                        "--save-dir",str(folder),"--arch",json.dumps(arch,sort_keys=True),*executable],
                     "prelaunch_materialization":"create new run dir; copy frozen reference train_persona.bin exactly and verify its SHA256 BEFORE trainer launch; never regenerate it",
                     "checkpoint_dir_must_be_absent":True})
    return {"schema":"t64-kvmatched-queue-v1","purpose":"matched shared-KV 10k-step GPU training",
            "repo_reference":"main at verified current checkout; pin git SHA at execution",
            "reference_baseline":baseline.name,
            "reference_run_meta_sha256":sha(base_path),
            "reference_final_step":50000,
            "reference_checkpoint_sha256":sha(baseline/"final.pt"),
            "source_data_pins":pins,
            "reference_persona_bin":{"file":"train_persona.bin",**persona_pin},
            "data_rights_gate":"PUBLIC DATASET LICENSES IDENTIFIED; item-level chain-of-title and source manifest not fully audited. Require operator prelaunch source admissibility review.",
            "sources_declared":{"fineweb":"ODC-BY v1.0, CommonCrawl terms",
                                "tinystories":"CDLA-Sharing-1.0",
                                "instruct":"CC-BY-4.0 dataset label; underlying generated examples require review",
                                "persona":"existing synthetic retro pairs, not new unapproved Ultra SFT"},
            "approval_gate":"verify no training/inference resource collisions on actual execution host",
            "holdout_training_admission":False,"new_ultra_persona_sft_admission":False,
            "jobs":jobs,"training_launched":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--target-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=10000)
    a=p.parse_args()
    if a.output.exists():raise SystemExit("queue output exists")
    out=generate(a.baseline,a.data_dir,a.target_root,a.steps)
    with a.output.open("x") as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    print("QUEUED ONLY",len(out["jobs"]),"matched arms",out["jobs"][0]["effective_training_tokens"],"tokens/arm")
if __name__=="__main__":main()
