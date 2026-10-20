#!/usr/bin/env python3
"""Print registered optimizer-pilot argv; never starts training."""
import argparse, hashlib, json
from pathlib import Path
ROOT = r"T:\z-scratch\t64q1"
RUN = ROOT + r"\optimizer_pilot_20261020\runs"
META = ROOT + r"\optimizer_pilot_20261020\launcher"
BASE = ["--data-dir", ROOT+r"\data_nr", "--v2-corpus-root", r"E:\Tensor64\corpus-cache\compiled\english_facts_refined_v2",
 "--tokenizer", r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1", "--steps", "381", "--batch-size", "64",
 "--seq-len", "256", "--grad-accum", "8", "--min-lr-frac", "0.1", "--lr-schedule", "wsd", "--wsd-cooldown-frac", "0.1",
 "--warmup", "20", "--weight-decay", "0.1", "--engram-lr-mult", "5", "--mix", "general=0.78,simplewiki=0.06,facts=0.16",
 "--aux-coef", "0.01", "--arch", json.dumps({"core_resident": True, "d_model": 512, "engram_after_step": 0, "engram_v2": {"d_head": 64, "heads": 4, "orders": [2, 3], "rows": [147456, 245760], "seed": 0, "table_bits": 4}, "head_dim": 64, "kv_share_loops": True, "loops": 4, "n_groups": 1, "n_heads": 8, "n_kv_heads": 2, "n_physical_layers": 3, "shared_ffn_hidden": 1024, "use_engram": False, "use_moe": False}),
 "--persona-pairs", "10000", "--val-seqs", "64", "--ckpt-every", "381", "--no-persona-eval", "--no-resume", "--max-exposure", "4", "--extra-corpus-root", ROOT+r"\corpora\knowledge_v1\compiled", "--family-max-exposure", "simplewiki=6,facts=6.5", "--keep-ckpts", "1", "--locked-eval-audit-root", ROOT+r"\evals", "--locked-eval-arm", "refined", "--policy-exclusion-list", ROOT+r"\policy\policy_exclusions_refined_v3_v1.json",
 "--log-every", "10", "--val-every", "100", "--compile", "model"]
def rows(path): return json.loads(Path(path).read_text())["arms"]
def winner(path, key):
    rs=rows(path); best=min(rs,key=lambda r:r["val_nll_general"])
    return best[key], best, rs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("stage",choices=["A1","A2","B"]); ap.add_argument("--a1-result"); ap.add_argument("--a2-result"); ap.add_argument("--json",action="store_true"); a=ap.parse_args()
    arms=[]
    if a.stage=="A1":
        arms=[dict(id=f"A1_adamw_lr{x:g}",optimizer="adamw",lr=x,mult=1.,qat=1.,seed=1996) for x in (0.0005,0.001,0.002)]
    elif a.stage=="A2":
        if not a.a1_result: ap.error("A2 requires --a1-result")
        lr,best,rs=winner(a.a1_result,"lr"); grid=[0.5,1.,2.]
        if best["lr"] in (min(r["lr"] for r in rs), max(r["lr"] for r in rs)) and not json.loads(Path(a.a1_result).read_text()).get("extension_done",False):
            ext=best["lr"] * (0.5 if best["lr"] == min(r["lr"] for r in rs) else 2.0)
            arms=[dict(id=f"A1_adamw_edge_lr{ext:g}",optimizer="adamw",lr=ext,mult=1.,qat=1.,seed=1996)]
        else:
            arms=[dict(id=f"A2_normuon_m{x:g}",optimizer="normuon",lr=lr,mult=x,qat=1.,seed=1996) for x in grid]
    else:
        if not a.a1_result or not a.a2_result: ap.error("B requires --a1-result and --a2-result")
        alr,_,_=winner(a.a1_result,"lr"); settings,best,rs=winner(a.a2_result,"muon_lr_mult")
        if best["muon_lr_mult"] in (min(r["muon_lr_mult"] for r in rs),max(r["muon_lr_mult"] for r in rs)) and not json.loads(Path(a.a2_result).read_text()).get("extension_done",False):
            ext=best["muon_lr_mult"] * (0.5 if best["muon_lr_mult"] == min(r["muon_lr_mult"] for r in rs) else 2.0)
            arms=[dict(id=f"A2_normuon_edge_m{ext:g}",optimizer="normuon",lr=best["lr"],mult=ext,qat=1.,seed=1996)]
            settings=None
        else:
            nlr=best["lr"]; nmult=best["muon_lr_mult"]
        for seed in (() if settings is None else (1997,2001)):
            for opt,lr,mult in (("adamw",alr,1.),("normuon",nlr,nmult)):
                for qat in (1.,0.85): arms.append(dict(id=f"B_{opt}_s{seed}_q{qat:g}",optimizer=opt,lr=lr,mult=mult,qat=qat,seed=seed))
            if abs(alr-0.001)>1e-12: arms.append(dict(id=f"B_adamw_recipe_s{seed}_q0.85",optimizer="adamw",lr=0.001,mult=1.,qat=0.85,seed=seed))
    out=[]
    for arm in arms:
        save=RUN+"\\"+arm["id"]; argv=["python","-m","experiments.t64_quality.train_t64cs",*BASE,"--save-dir",save,"--lr",str(arm["lr"]),"--optimizer",arm["optimizer"],"--muon-lr-mult",str(arm["mult"]),"--qat-start-frac",str(arm["qat"]),"--seed",str(arm["seed"])]
        out.append({**arm,"save_dir":save,"metadata_path":META+"\\"+arm["id"]+".command.json","argv":argv,"argv_sha256":hashlib.sha256(json.dumps(argv,separators=(",",":")).encode()).hexdigest()})
    result={"stage":a.stage,"dry_run":True,"gpu_gate":"before each run: GPU utilization <5% continuously for 120 seconds (torch_upgrade_20261020/gate_runner.py pattern)","arms":out}
    print(json.dumps(result,indent=2) if a.json else "\n".join(" ".join(x["argv"])+f"  # argv_sha256={x['argv_sha256']} metadata={x['metadata_path']}" for x in out))
if __name__=="__main__":main()
