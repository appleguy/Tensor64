#!/usr/bin/env python3
"""CPU-only image-target NCA. Train a tiny recurrent local neural rule on
procedural psychedelic target IMAGES, not local Gray-Scott equation labels.

Portable NumPy unrolled backprop; no Torch, pretrained assets, downloads, or
GPU access. Target images can be replaced with rights-cleared user art later.
"""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SIZE=32
HIDDEN=24
STEPS=20
SEED=20261020
DT=.2

def roll_lap(a):
    return np.roll(a,1,axis=-2)+np.roll(a,-1,axis=-2)+np.roll(a,1,axis=-1)+np.roll(a,-1,axis=-1)-4*a

def latent(phase):
    y,x=np.mgrid[0:SIZE,0:SIZE].astype(np.float32)
    v=(.5 + .19*np.sin(2*np.pi*(x+.7*y)/32+phase)
          +.13*np.sin(2*np.pi*(2.3*x-1.3*y)/32+.7*phase)
          +.13*np.cos(2*np.pi*(.3*x+2.7*y)/32-phase))
    return np.clip(v,.06,.94).astype(np.float32)

FAMILIES=("marble","coral","caustic")

def image_target(u,family="marble"):
    """Three independently trained self-authored pattern families.
    Targets are actual 2D images, not local PDE update derivatives."""
    l=roll_lap(u)
    if family=="marble":
        return (.5+.42*np.sin(14*(u-.5)+1.3*l)).astype(np.float32)
    if family=="coral":
        return (.5+.41*np.tanh(1.6*np.sin(21*(u-.5)+1.8*l)
                         +.8*np.sin(9*(u-.5)-2.2*l))).astype(np.float32)
    if family=="caustic":
        return (.50+.26*np.sin(10*(u-.5)+2.1*l)
                    +.16*np.cos(21*(u-.5)-1.3*l)).astype(np.float32)
    raise ValueError(f"unknown family {family}")

def samples(phases,family="marble"):
    xs=np.stack([latent(p) for p in phases])
    return np.stack([xs,np.full_like(xs,.5)],axis=-1), np.stack([image_target(a,family) for a in xs])

def init_params():
    rng=np.random.default_rng(SEED)
    w1=(rng.normal(0,.28,(4,HIDDEN))).astype(np.float32)
    b1=np.zeros(HIDDEN,dtype=np.float32)
    w2=(rng.normal(0,.025,(HIDDEN,2))).astype(np.float32)
    b2=np.zeros(2,dtype=np.float32)
    return [w1,b1,w2,b2]

def forward(start,params,steps=STEPS,need_tape=False):
    w1,b1,w2,b2=params
    state=start.copy()
    tape=[]
    for _ in range(steps):
        features=np.concatenate((state,roll_lap(state)),axis=-1)
        z=features@w1+b1
        h=np.maximum(z,0)
        delta=h@w2+b2
        unclipped=state+DT*delta
        next_state=np.clip(unclipped,0.,1.)
        if need_tape:tape.append((features,z,h,unclipped))
        state=next_state
    return state,tape

def gradients(start,targets,params,steps=STEPS):
    w1,b1,w2,b2=params
    result,tape=forward(start,params,steps=steps,need_tape=True)
    n=targets.size
    # Actual full-image reconstruction objective, plus morphology stability.
    mismatch=result[...,1]-targets
    loss=float(np.mean(mismatch*mismatch)+.04*np.mean((result[...,0]-start[...,0])**2))
    gs=np.zeros_like(result)
    gs[...,1]=2*mismatch/n
    gs[...,0]=.08*(result[...,0]-start[...,0])/n
    deriv=[np.zeros_like(a) for a in params]
    for f,z,h,raw in reversed(tape):
        gs=gs*((raw>0)&(raw<1))
        # Residual bypass feeds identity gradient to the preceding state.
        previous=gs.copy()
        dout=(DT*gs).reshape(-1,2)
        flat_h=h.reshape(-1,HIDDEN)
        deriv[2]+=flat_h.T@dout
        deriv[3]+=np.sum(dout,axis=0)
        dh=(dout@w2.T)*(z.reshape(-1,HIDDEN)>0)
        deriv[0]+=f.reshape(-1,4).T@dh
        deriv[1]+=np.sum(dh,axis=0)
        df=(dh@w1.T).reshape(f.shape)
        previous+=df[...,:2]+roll_lap(df[...,2:])
        gs=previous
    return loss,deriv,result

def qpack(w):
    scale=max(float(np.max(np.abs(w)))/127.,1e-8)
    return np.rint(w/scale).clip(-127,127).astype(np.int8),scale

def run(train_steps=340,family="marble",stabilize=False):
    if family not in FAMILIES: raise ValueError(family)
    rng=np.random.default_rng(SEED+1)
    train_phases=np.linspace(.08,5.91,12)
    test_phases=np.array([.29,1.13,2.57,4.48,5.66],dtype=np.float32)
    start,tar=samples(train_phases,family)
    hold,h_tar=samples(test_phases,family)
    params=init_params()
    momentum=[np.zeros_like(v) for v in params]
    var=[np.zeros_like(v) for v in params]
    logs=[]
    for t in range(1,train_steps+1):
        ix=rng.choice(len(train_phases),size=3,replace=False)
        horizon=(20,32,48)[t%3] if stabilize else STEPS
        loss,grads,_=gradients(start[ix],tar[ix],params,steps=horizon)
        norm=float(np.sqrt(sum(np.sum(g*g) for g in grads)))
        if norm>1.:grads=[g/norm for g in grads]
        lr=.018 if t<220 else .008
        for k,(p,g) in enumerate(zip(params,grads)):
            momentum[k]=.9*momentum[k]+.1*g
            var[k]=.999*var[k]+.001*g*g
            p-=lr*(momentum[k]/(1-.9**t))/(np.sqrt(var[k]/(1-.999**t))+1e-7)
        if t==1 or t%50==0 or t==train_steps:
            check,_=forward(hold,params)
            val=float(np.mean((check[...,1]-h_tar)**2))
            print(f"STEP {t} train_mse={loss:.6f} heldout_mse={val:.6f}",flush=True)
            logs.append(dict(step=t,train_loss=loss,heldout_mse=val))
    q1,s1=qpack(params[0])
    q2,s2=qpack(params[2])
    qparams=[q1.astype(np.float32)*s1,params[1].copy(),
             q2.astype(np.float32)*s2,params[3].copy()]
    fp,_=forward(hold,params)
    qp,_=forward(hold,qparams)
    reference=float(np.mean((hold[...,1]-h_tar)**2))
    mse_fp=float(np.mean((fp[...,1]-h_tar)**2))
    mse_q=float(np.mean((qp[...,1]-h_tar)**2))
    difference=float(np.mean((fp[...,1]-qp[...,1])**2))
    contrast=float(np.mean(np.std(qp[...,1],axis=(1,2))))
    metrics=dict(schema="tensor64_image_target_nca_v2",seed=SEED,
                family=family,temporal_training=bool(stabilize),
                target=f"image-space {family} targets",
                source="synthetic original mathematical patterns; no external artwork",
                train_images=len(train_phases),heldout_images=len(test_phases),updates=train_steps,
                unroll_steps=STEPS,hidden=HIDDEN,q8_weight_params=int(q1.size+q2.size),
                learned_biases=int(params[1].size+params[3].size),
                untrained_mse=reference,float_mse=mse_fp,q8_mse=mse_q,
                q8_div_float_mse=difference,spatial_std=contrast,steps=logs)
    stem="image_nca" if family=="marble" else f"image_nca_{family}"
    if stabilize:stem+="_stable"
    metrics_path=HERE/f"{stem}_metrics.json"
    metrics_path.write_text(json.dumps(metrics,indent=2)+"\n")
    def rowfmt(v):
        return ",\n".join("    {"+", ".join(str(int(c)) for c in row)+"}" for row in v)
    header=f"""/* Auto-generated by train_image_nca.py, seed={SEED}.
     Image-target trained 4 -> 24 ReLU -> 2 NCA with Q8 weights.
     Target: synthetic psychedelic {family} image, not a PDE.
     Long horizon and physical N64 still require separate qualification. */
#pragma once
#include <stdint.h>
#define NCA_HIDDEN {HIDDEN}
#define NCA_W1_SCALE {s1:.10g}f
#define NCA_W2_SCALE {s2:.10g}f
static const int8_t NCA_W1[4][{HIDDEN}] = {{
{rowfmt(q1)}
}};
static const int8_t NCA_W2[{HIDDEN}][2] = {{
{rowfmt(q2)}
}};
static const float NCA_B1[{HIDDEN}] = {{{", ".join(f"{float(v):.10g}f" for v in params[1])}}};
static const float NCA_B2[2] = {{{", ".join(f"{float(v):.10g}f" for v in params[3])}}};
"""
    weights_path=HERE/f"{stem}_weights.h"
    weights_path.write_text(header)
    # PPM contact sheet: independently held-out target vs Q8 output.
    def to_rgb(a):
        t=np.clip(a,0,1)
        return np.stack([.10+.90*t, .08+.9*(1-np.abs(t-.5)*2), .20+.8*(1-t)],axis=-1)
    imgs=[]
    for i in range(len(hold)):
        imgs.extend((to_rgb(h_tar[i]),to_rgb(qp[i,...,1])))
    up=np.concatenate(imgs,axis=1)
    up=np.repeat(np.repeat(np.uint8(np.clip(up,0,1)*255),6,axis=0),6,axis=1)
    preview_path=HERE/(f"{stem}_host_preview.ppm" if family=="marble" and not stabilize else f"{stem}_preview.ppm")
    with preview_path.open("wb") as f:
        f.write(f"P6\n{up.shape[1]} {up.shape[0]}\n255\n".encode())
        f.write(up.tobytes())
    print(json.dumps({k:v for k,v in metrics.items() if k!="steps"},indent=2),flush=True)
    if mse_q>reference*.65 or contrast<.14 or not np.isfinite(mse_q):
        raise SystemExit("FAIL: Q8 image reconstruction or image contrast gate")
    return metrics

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=340)
    p.add_argument("--family",choices=FAMILIES,default="marble")
    p.add_argument("--stabilize",action="store_true",help="Train across recurrent horizons 20/32/48")
    args=p.parse_args()
    run(args.steps,args.family,args.stabilize)
