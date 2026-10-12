#!/usr/bin/env python3
"""Verify matched private LM pilots and ablate actual exact-key retrieval.

Read-only source and checkpoint access. Numeric-only create-once report.
Pan Docs are held out of the declared training mixture, not globally certified
free of FineWeb overlap. No release or claims about independent generalization.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import torch
from experiments.t64_quality.train_collision_aware_engram_lm_pilot import (
    ARMS, CFG, admission_grams, model_for, REFERENCE_PERSONA, DATA_DIR, check_source_pins
)
from experiments.t64_quality.ultra_architecture_sweep import sha, DEFAULT_QUEUE
from experiments.t64_quality.eval_persona_quality import load_tokenizer
from experiments.t64_quality.eval_ultra_pandocs_external_holdout import pinned_docs,evaluate as eval_docs
from experiments.t64_quality.collision_aware_engram import ngram_keys
from experiments.t64_quality.t64cs_hybrid import ngram_slot_ids
from experiments.t64_quality.train_t64cs import MixtureSampler

def verify(root:Path):
    if not root.is_dir() or root.is_symlink():
        raise ValueError("private pilot absent or redirected")
    queue=json.loads(DEFAULT_QUEUE.read_text())
    hashes=check_source_pins(queue)
    tokenizer=load_tokenizer(str(DATA_DIR/"tokenizer"))
    out=[]
    for name in ARMS:
        p=root/name
        receipt=json.loads((p/"receipt.json").read_text())
        weights=p/f"ckpt_step_{receipt['steps']}.pt"
        if (weights.is_symlink() or p.is_symlink()
                or sha(weights)!=receipt["final_checkpoint_sha256"]
                or receipt["seed"]!=1996
                or receipt["steps"]!=600
                or receipt["learning_tokens"]!=614400
                or receipt["architecture"]!=dict(CFG,vocab_size=len(tokenizer),max_seq_len=512)
                or receipt["source_sha256"]!=hashes
                or receipt["frozen_persona_sha256"]!=sha(REFERENCE_PERSONA)
                or sha(p/"train_persona.bin")!=sha(REFERENCE_PERSONA)):
            raise RuntimeError("pilot receipt/source/architecture mismatch: "+name)
        ck=torch.load(weights,map_location="cpu",weights_only=True)
        if (ck["arm"]!=name or ck["step"]!=600 or
                ck["tokens_seen"]!=614400 or ck["qat_enabled"] is not True):
            raise RuntimeError("pilot checkpoint payload mismatch: "+name)
        out.append({"arm":name,"checkpoint_sha256":sha(weights),
                    "heldout_pandocs_nll":receipt["external_pandocs"]["microaverage_nll"],
                    "fineweb_nll_exploratory":receipt["exploratory_fineweb_nll"],
                    "learning_tokens":receipt["learning_tokens"],
                    "parameter_count":receipt["parameter_count"]})
    return out,tokenizer

def ablate_exact(root:Path,tokenizer):
    p=root/"exact"
    receipt=json.loads((p/"receipt.json").read_text())
    ck=torch.load(p/f"ckpt_step_{receipt['steps']}.pt",map_location="cpu",weights_only=True)
    grams=admission_grams(1996,per_family=15000)
    config=dict(CFG,vocab_size=len(tokenizer),max_seq_len=512)
    model=model_for("exact",config,grams)
    model.load_state_dict(ck["model_state_dict"],strict=True)
    model.enable_qat(True)
    model.eval()
    source=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_pilot_20261011")
    lock=Path("training_material/source_manifests/pandocs_cc0_pilot.lock.json")
    docs,_=pinned_docs(source,lock,tokenizer,128)
    gain_param=model.engram.base.gain_raw
    observed_gain=float(torch.tanh(gain_param.detach()))
    with torch.no_grad():
        on=eval_docs(model,docs,gain=1.0)
        saved=gain_param.detach().clone()
        gain_param.zero_()
        off=eval_docs(model,docs,gain=1.0)
        gain_param.copy_(saved)
    if abs(on["microaverage_nll"]-receipt["external_pandocs"]["microaverage_nll"])>1e-5:
        raise RuntimeError("replayed Pan Docs evaluation not equal to receipt")
    if not math.isfinite(off["microaverage_nll"]):
        raise RuntimeError("nonfinite retriever ablation")
    # Compute admission success separately by training source family, samples
    # are TRAIN data only; no Pan Docs key/tag exposure in the report.
    from experiments.t64_quality.train_t64cs import MixtureSampler
    family=[]
    for name in ("fineweb","tinystories","instruct"):
        mix={name:1.0}
        sampler=MixtureSampler(DATA_DIR,None,mix,128,tokenizer.eos_token_id,
                               seed=2026,vocab_size=len(tokenizer))
        n2=n3=seen=0
        with torch.no_grad():
            for _ in range(8):
                x,y,left=sampler.batch(8,torch.device("cpu"))
                s2,s3=ngram_slot_ids(x,model.cfg.engram_slots,
                                      model.cfg.vocab_size,left)
                k2,k3=ngram_keys(x,model.cfg.vocab_size,left)
                n2+=int((model.engram.base.key2[s2]==k2).sum())
                n3+=int((model.engram.base.key3[s3]==k3).sum())
                seen+=x.numel()
        family.append({"source_family":name,"sample_positions":seen,
                       "bigram_hit_fraction":round(n2/seen,6),
                       "trigram_hit_fraction":round(n3/seen,6)})
    return {"on_pandocs_nll":on["microaverage_nll"],
            "gain_zero_pandocs_nll":off["microaverage_nll"],
            "retrieval_on_minus_zero_NLL":round(on["microaverage_nll"]-off["microaverage_nll"],6),
            "learned_tanh_gain":observed_gain,
            "hit_rates_train_only":family,
            "full_web_source_disjoint_proven":False,
            "actual_token_generation_tested":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():
        raise SystemExit("create-only output occupied")
    torch.set_num_threads(4)
    arms,tokenizer=verify(a.root)
    details=ablate_exact(a.root,tokenizer)
    report={"schema":"t64-collaware-lm-three-arm-600-step-causal-audit-v1",
            "private":True,"model_release_authorized":False,
            "steps_per_arm":600,"learning_tokens_per_arm":614400,
            "fully_verified":True,"external_heldout_global_disjointness_unproven":True,
            "arms":arms,"exact_ablation":details,
            "recommendation":"Do not promote retrieval. Validate multi-seed & source-disjoint tests.",
            "historical_mps_results_untrusted_without_retrain":True}
    with a.output.open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
    print("PASS",json.dumps({"arms":len(arms),"retrieval_effect":details["retrieval_on_minus_zero_NLL"],"hits":details["hit_rates_train_only"]}))
if __name__=="__main__":main()
