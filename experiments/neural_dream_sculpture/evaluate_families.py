#!/usr/bin/env python3
"""CPU-only, independently seeded evaluation across three Q8 NCA art families.

Does not claim VGG perceptual texture similarity; only image-space error,
spatial contrast, time drift and palette occupancy under a frozen seed suite.
No GPU jobs, external artwork, image embeddings or inference.
"""
from pathlib import Path
import json
import numpy as np
from train_image_nca import FAMILIES,SEED,STEPS,samples,roll_lap
from validate_fixed_nca import load_header,simulate

HERE=Path(__file__).resolve().parent
PHASES=np.array([.29,1.13,2.57,4.48,5.66],dtype=np.float32)
CHECKPOINTS=(20,40,80,160)

def evaluate():
    data={}
    for fam in FAMILIES:
        header=HERE/("image_nca_weights.h" if fam=="marble" else f"image_nca_{fam}_weights.h")
        weights=load_header(header)
        start,target=samples(PHASES,fam)
        baseline=float(np.mean((start[...,1]-target)**2))
        records=[]
        prev=None
        for steps in CHECKPOINTS:
            result=simulate(start,weights,steps=steps,integer=True)
            img=result[...,1]
            mse=float(np.mean((img-target)**2))
            contrast=float(np.mean(np.std(img,axis=(1,2))))
            indices=np.clip(np.rint(img*255),0,255).astype(np.uint8)
            hist=np.bincount(indices.reshape(-1),minlength=256).astype(np.float64)
            probs=hist[hist>0]/hist.sum()
            occupancy=int(np.count_nonzero(hist))
            entropy=float(-np.sum(probs*np.log2(probs)))
            motion=float(np.mean(np.abs(img-prev))) if prev is not None else 0.
            records.append(dict(steps=steps,target_mse=mse,mean_spatial_std=contrast,
                                occupied_ci8_indices=occupancy,ci8_entropy_bits=entropy,
                                distance_from_previous_snapshot=motion))
            if not np.isfinite(mse):raise RuntimeError(f"{fam} diverged at {steps}")
            prev=img
        data[fam]={"heldout_seeds":list(map(float,PHASES)),
                    "initial_mse":baseline,"rollout":records,"params_q8":144}
    out={"schema":"neural_dream_texture_family_evaluation_v1",
         "evidence":"HOST-SIMULATION", "source":"synthetic self-authored reference textures",
         "note":"Single-seed fixed NCA, no temporal training after 20 steps; 160-step viability is a diagnostic not a guarantee.",
         "families":data}
    (HERE/"image_nca_family_eval.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({"families":{k:v["rollout"] for k,v in data.items()}},indent=2))
    for fam,d in data.items():
        first=d["rollout"][0]
        assert first["target_mse"]<d["initial_mse"]*.7, (fam,first)
        assert first["occupied_ci8_indices"]>=16, (fam,first)
        assert first["ci8_entropy_bits"]>=2.0, (fam,first)
    return out

if __name__=="__main__":evaluate()
