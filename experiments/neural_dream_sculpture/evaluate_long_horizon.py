#!/usr/bin/env python3
"""CPU-only, fixed-Q8 evaluation of checkpoint-anchored neural art dynamics.

The anchor is an actual inference-produced recurrent state after 20 steps,
not target pixels or a stored photographic reference. Each step still uses
the trained 144-int8-weight NCA. Never label host output physical N64 timing.
"""
from pathlib import Path
import json
import numpy as np
from train_image_nca import FAMILIES, samples
from evaluate_families import PHASES
from validate_fixed_nca import simulate, load_header

HERE=Path(__file__).resolve().parent
ALPHAS=(0.,.005,.015,.035,.075)
CHECKPOINTS=(20,40,80,160,320)
RESUME_AT=20

def step_with_anchor(state,weights,anchor,alpha,frame=0,drift=False):
    """Single quantized update + deterministic tiny perturbation + anchor."""
    work=state.copy()
    if drift:
        ys,xs=np.mgrid[0:32,0:32]
        wave=np.sin(2*np.pi*(frame+xs*9+ys*5)/256).astype(np.float32)
        work[...,0]=np.clip(work[...,0]+.0027*wave,0,1)
    updated=simulate(work,weights,steps=1,integer=True)
    if alpha:
        updated=np.clip(updated*(1-alpha)+anchor*alpha,0,1).astype(np.float32)
    return updated

def rollout(start,weights,alpha,steps=320,drift=True):
    # Reserve one 20-step warm-up pass to generate the learned keyframe.
    anchor=simulate(start,weights,steps=RESUME_AT,integer=True)
    state=anchor.copy()
    records={RESUME_AT:state.copy()}
    movement=[]
    for t in range(RESUME_AT+1,steps+1):
        old=state[...,1].copy()
        state=step_with_anchor(state,weights,anchor,alpha,frame=t*3,drift=drift)
        if t>=32:
            movement.append(float(np.mean(np.abs(state[...,1]-old))))
        if t in CHECKPOINTS:records[t]=state.copy()
    return records,float(np.mean(movement))

def metrics():
    result={"schema":"tensor64_neural_dream_long_horizon_anchor_v1",
            "evidence":"HOST-NUMERICAL-NOT-PHYSICAL",
            "configuration":{"warmup_steps":RESUME_AT,"steps":max(CHECKPOINTS),
               "checkpoint_steps":CHECKPOINTS,"alpha_candidates":ALPHAS,
               "drift_amplitude":.0027,"drift_frequency":"1 per recurrent update",
               "q8_weight_parameters":144},"families":{}}
    for fam in FAMILIES:
        path=HERE/("image_nca_weights.h" if fam=="marble" else f"image_nca_{fam}_weights.h")
        weights=load_header(path)
        starts,targets=samples(PHASES,fam)
        rows=[]
        for alpha in ALPHAS:
            states,motion=rollout(starts,weights,alpha)
            errs={str(t):round(float(np.mean((states[t][...,1]-targets)**2)),8) for t in CHECKPOINTS}
            contrast={str(t):round(float(np.mean(np.std(states[t][...,1],axis=(1,2)))),8) for t in CHECKPOINTS}
            rows.append({"anchor_alpha":alpha,"mse_by_step":errs,
                         "spatial_std_by_step":contrast,"mean_motion_per_step":round(motion,9)})
        baseline=next(x for x in rows if x["anchor_alpha"]==0)
        # Rank by retained texture fidelity, while requiring nonzero motion and
        # 80% of baseline 20-step contrast. Result remains a HOST-only candidate.
        base_contrast=baseline["spatial_std_by_step"]["20"]
        feasible=[x for x in rows if x["mean_motion_per_step"]>.00004
                  and min(x["spatial_std_by_step"].values())>=.8*base_contrast]
        best=min(feasible,key=lambda x:np.mean([
            x["mse_by_step"]["80"],x["mse_by_step"]["160"],x["mse_by_step"]["320"]])) if feasible else None
        result["families"][fam]={"baseline_unanchored":baseline,"candidates":rows,
            "selected_alpha":best["anchor_alpha"] if best else None}
        print(f"{fam}: baseline mse320={baseline['mse_by_step']['320']:.6f}, "
              f"selection={best['anchor_alpha'] if best else None}, "
              f"selected mse320={best['mse_by_step']['320'] if best else None}",flush=True)
    path=HERE/"image_nca_anchor_long_horizon.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    return result

if __name__=="__main__":metrics()
