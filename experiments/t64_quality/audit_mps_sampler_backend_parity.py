#!/usr/bin/env python3
"""Three-seed Mac MPS vs CPU batch/Engram hash parity admission on real pinned data.

No model training; only read-only frozen source memmaps and tiny batches.
Reject any mismatched token, left-context, target or hashed n-gram slot.
Numeric aggregate report only, absolutely no token strings in Git.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from experiments.t64_quality.t64cs_hybrid import ngram_slot_ids
from experiments.t64_quality.train_t64cs import MixtureSampler
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE,sha
from experiments.t64_quality.train_collision_aware_engram_lm_pilot import DATA_DIR,REFERENCE_PERSONA

SEEDS=(1996,2026,4096)
STEPS_PER_SEED=256
BATCH=8
SEQ=128
VOCAB=8192
SLOTS=(8191,524287)

def run():
    if not torch.backends.mps.is_available():raise RuntimeError("MPS hardware unavailable")
    queue=json.loads(DEFAULT_QUEUE.read_text())
    files=("train_fineweb.bin","train_tinystories.bin","train_instruct.bin",
           "val_fineweb.bin","val_tinystories.bin","val_instruct.bin")
    for n in files:
        path=DATA_DIR/n
        if sha(path)!=queue["source_data_pins"][n]["sha256"]:
            raise RuntimeError("frozen source changed: "+n)
    if sha(REFERENCE_PERSONA)!=queue["reference_persona_bin"]["sha256"]:
        raise RuntimeError("frozen persona changed")
    torch.set_num_threads(4)
    total_positions=0
    hash_positions=0
    mix={"fineweb":.45,"tinystories":.2,"instruct":.33,"persona":.02}
    rows=[]
    for seed in SEEDS:
        cpu=MixtureSampler(DATA_DIR,REFERENCE_PERSONA,mix,SEQ,0,seed,vocab_size=VOCAB)
        mps=MixtureSampler(DATA_DIR,REFERENCE_PERSONA,mix,SEQ,0,seed,vocab_size=VOCAB)
        matched=0
        for n in range(STEPS_PER_SEED):
            cx,cy,cl=cpu.batch(BATCH,torch.device("cpu"))
            mx,my,ml=mps.batch(BATCH,torch.device("mps"))
            if not (torch.equal(cx,mx.cpu()) and
                    torch.equal(cy,my.cpu()) and torch.equal(cl,ml.cpu())):
                raise RuntimeError(f"CPU/MPS source tensor mismatch seed={seed} batch={n}")
            for slots in SLOTS:
                c2,c3=ngram_slot_ids(cx,slots,VOCAB,cl)
                m2,m3=ngram_slot_ids(mx,slots,VOCAB,ml)
                if not(torch.equal(c2,m2.cpu()) and torch.equal(c3,m3.cpu())):
                    raise RuntimeError(f"CPU/MPS ngram slot mismatch seed={seed} batch={n}")
                hash_positions+=cx.numel()*2
            matched+=1;total_positions+=cx.numel()
        rows.append({"seed":seed,"matched_batches":matched,"mismatch_batches":0})
        print("MPS_PARITY",seed,matched,"ok",flush=True)
    return {"schema":"t64-mps-CPU-token-and-Engram-hash-parity-three-seeds-v1",
            "device":"Mac Pro M2 Ultra / torch MPS",
            "real_frozen_source_files_sha_verified":True,
            "frozen_persona_sha_verified":True,
            "backend_mismatches_detected":0,
            "tokens_checked":total_positions,
            "bigram_plus_trigram_index_checks":hash_positions,
            "vocab_upper_exclusive":VOCAB,
            "mps_nonblocking_host_to_device_enabled":False,
            "training_or_inference_performed":False,
            "seeds":rows,
            "legacy_mac_checkpoints_revalidated_by_retraining":False}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit("create-only output occupied")
    result=run()
    with args.output.open("x") as f:json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
    print("SUCCESS",result["tokens_checked"],result["bigram_plus_trigram_index_checks"])
if __name__=="__main__":main()
