#!/usr/bin/env python3
"""CPU-only experimental long-horizon continuation training for 144-Q8 NCA.

Warm-start from an existing quantized checkpoint; alternate BPTT horizon.
Never overwrite v2 weights and never promote a model without held-out gates.
No GPU/ML cloud/provider inference and no third-party texture assets.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from train_image_nca import FAMILIES,SEED,gradients,samples,qpack
from validate_fixed_nca import load_header,simulate

HERE=Path(__file__).resolve().parent
TRAIN_PHASES=np.linspace(.08,5.91,12,dtype=np.float32)
TEST_PHASES=np.array([.29,1.13,2.57,4.48,5.66],dtype=np.float32)
HORIZONS=(20,40,64,96)

def test_mse(starts,targets,weights):
    return {str(steps):float(np.mean((simulate(starts,weights,steps=steps,integer=True)[...,1]-targets)**2))
            for steps in (20,40,80,160)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--family",choices=FAMILIES,default="coral")
    ap.add_argument("--iterations",type=int,default=180)
    ap.add_argument("--shortguard",action="store_true",
                    help="Increase short-horizon training coverage without changing heldout gates")
    args=ap.parse_args()
    if not 10<=args.iterations<=600:ap.error("iterations must be 10..600")
    family=args.family
    schedule=(20,20,40,64,96) if args.shortguard else HORIZONS
    name_suffix="_shortguard" if args.shortguard else ""
    orig=HERE/("image_nca_weights.h" if family=="marble" else f"image_nca_{family}_weights.h")
    w1,w2,b1,b2,s1,s2=load_header(orig)
    params=[(w1*s1).astype(np.float32),b1.astype(np.float32),
            (w2*s2).astype(np.float32),b2.astype(np.float32)]
    start,targets=samples(TRAIN_PHASES,family)
    heldout,h_target=samples(TEST_PHASES,family)
    base=test_mse(heldout,h_target,(w1,w2,b1,b2,s1,s2))
    rng=np.random.default_rng(SEED+27)
    momentum=[np.zeros_like(p) for p in params]
    variance=[np.zeros_like(p) for p in params]
    checkpoints=[]
    for t in range(1,args.iterations+1):
        batch=rng.choice(len(TRAIN_PHASES),size=2,replace=False)
        horizon=schedule[t%len(schedule)]
        loss,grads,_=gradients(start[batch],targets[batch],params,steps=horizon)
        norm=float(np.sqrt(sum(np.sum(g*g) for g in grads)))
        if norm>1.:
            grads=[g/norm for g in grads]
        lr=.0016 if t<args.iterations*.65 else .0005
        for k,(weight,g) in enumerate(zip(params,grads)):
            momentum[k]=.9*momentum[k]+.1*g
            variance[k]=.999*variance[k]+.001*g*g
            weight-=lr*(momentum[k]/(1-.9**t))/(np.sqrt(variance[k]/(1-.999**t))+1e-7)
        if t%40==0 or t==args.iterations:
            print(f"step={t}, horizon={horizon}, training_objective={loss:.6f}",flush=True)
            checkpoints.append({"step":t,"horizon":horizon,"training_loss":loss})
    q1,a=qpack(params[0])
    q2,b=qpack(params[2])
    candidate=(q1.astype(np.int32),q2.astype(np.int32),params[1],params[3],a,b)
    tested=test_mse(heldout,h_target,candidate)
    accepted=(tested["160"]<base["160"]*.8 and tested["20"]<=base["20"]*1.50)
    metrics={
        "schema":"neural_dream_longtrain_probe_v1","evidence":"HOST-TRAINING/NUMERICAL",
        "family":family,"iterations":args.iterations,"horizons":schedule,
        "warmstart":str(orig),"holdout_seed_phases":list(map(float,TEST_PHASES)),
        "original_heldout_mse":base,"candidate_heldout_mse":tested,
        "promotion_gate_passed":bool(accepted),
        "note":"Warm-started longer-horizon candidate. Rejected/accepted gate checks only image MSE; visual quality and hardware performance remain untested.",
        "training_trace":checkpoints}
    output=HERE/f"image_nca_{family}_longtrain{name_suffix}_probe.json"
    output.write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps({k:v for k,v in metrics.items() if k!="training_trace"},indent=2),flush=True)
    if accepted:
        output_h=HERE/f"image_nca_{family}_longtrain{name_suffix}_candidate.h"
        def rows(array):return ",\n".join("    {"+", ".join(str(int(c)) for c in row)+"}" for row in array)
        output_h.write_text(f"""/* Host-trained experimental NCA, NOT admitted to physical build. */
#pragma once
#include <stdint.h>
#define NCA_HIDDEN 24
#define NCA_W1_SCALE {a:.10g}f
#define NCA_W2_SCALE {b:.10g}f
static const int8_t NCA_W1[4][24] = {{
{rows(q1)}
}};
static const int8_t NCA_W2[24][2] = {{
{rows(q2)}
}};
static const float NCA_B1[24] = {{{', '.join(f'{float(v):.10g}f' for v in params[1])}}};
static const float NCA_B2[2] = {{{', '.join(f'{float(v):.10g}f' for v in params[3])}}};
""")
        print("CANDIDATE generated; still requires aesthetic and physical validation",output_h)
    else:
        print("REJECTED: preserves original published weight files.")

if __name__=="__main__":main()
