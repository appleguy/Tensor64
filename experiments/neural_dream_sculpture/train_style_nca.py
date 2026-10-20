#!/usr/bin/env python3
"""Matched CPU-only pixel vs handcrafted Gram-style + temporal NCA training.

Uses the exact same 144 learned Q8 weights, starting checkpoint, 12 procedural
training images, five independent held-out phases, optimization steps and CPU
budget for each arm. Style loss is a differentiable four-channel Gram matrix
of luminance/gradients/Laplacian. It is NOT VGG, LPIPS, CLIP or a human-rated
perceptual loss; all source images are self-authored procedural targets.
No candidate is installed in the N64 runtime without separate gates.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import train_image_nca as nca
from validate_fixed_nca import load_header, simulate

HERE=Path(__file__).resolve().parent
FAMILIES=nca.FAMILIES
TRAIN=np.linspace(.08,5.91,12,dtype=np.float32)
TEST=np.array([.29,1.13,2.57,4.48,5.66],dtype=np.float32)
HORIZONS=(20,40,64)

def features(image):
    a=image-image.mean(axis=(1,2),keepdims=True)
    dx=np.roll(image,-1,axis=2)-image
    dy=np.roll(image,-1,axis=1)-image
    lap=nca.roll_lap(image)
    return np.stack((a,dx,dy,lap),axis=-1)

def gram(image):
    f=features(image)
    n=image.shape[1]*image.shape[2]
    return np.einsum("bhwc,bhwd->bcd",f,f)/n

def gram_style_loss_and_gradient(image,target):
    """Gradient of mean squared Gram-feature differences w.r.t image."""
    f=features(image)
    diff=gram(image)-gram(target)
    b,h,w,nfeatures=f.shape
    loss=float(np.mean(diff**2))
    df=np.einsum("bhwc,bcd->bhwd",f,diff+diff.transpose(0,2,1))
    df *= 2.0/(b*nfeatures*nfeatures*h*w)
    direct=df[...,0]-df[...,0].mean(axis=(1,2),keepdims=True)
    direct+=np.roll(df[...,1],1,axis=2)-df[...,1]
    direct+=np.roll(df[...,2],1,axis=1)-df[...,2]
    direct+=nca.roll_lap(df[...,3])
    return loss,direct

def backprop_full(start,target,params,steps,style_weight):
    w1,b1,w2,b2=params
    result,tape=nca.forward(start,params,steps=steps,need_tape=True)
    mismatch=result[...,1]-target
    npix=target.size
    pixel=float(np.mean(mismatch**2))
    style,style_grad=gram_style_loss_and_gradient(result[...,1],target)
    morph=float(np.mean((result[...,0]-start[...,0])**2))
    # Fixed pixel loss coefficient 1, morphology stability 0.04; Gram style
    # coefficient 8 makes its scale measurable, not a learned metric.
    loss=pixel+style_weight*style+.04*morph
    gs=np.zeros_like(result)
    gs[...,1]=2*mismatch/npix+style_weight*style_grad
    gs[...,0]=.08*(result[...,0]-start[...,0])/npix
    grads=[np.zeros_like(a) for a in params]
    for f,z,h,raw in reversed(tape):
        gs=gs*((raw>0)&(raw<1))
        prev=gs.copy()
        dout=(nca.DT*gs).reshape(-1,2)
        flat_h=h.reshape(-1,nca.HIDDEN)
        grads[2]+=flat_h.T@dout
        grads[3]+=np.sum(dout,axis=0)
        dh=(dout@w2.T)*(z.reshape(-1,nca.HIDDEN)>0)
        grads[0]+=f.reshape(-1,4).T@dh
        grads[1]+=np.sum(dh,axis=0)
        df=(dh@w1.T).reshape(f.shape)
        prev+=df[...,:2]+nca.roll_lap(df[...,2:])
        gs=prev
    return float(loss),grads

def objective_metrics(start,target,weights):
    result={}
    for steps in (20,40,80,160):
        x=simulate(start,weights,steps,integer=True)[...,1]
        s,_=gram_style_loss_and_gradient(x,target)
        mse=float(np.mean((x-target)**2))
        std=float(np.mean(np.std(x,axis=(1,2))))
        result[str(steps)]={"image_mse":round(mse,8),
                            "gram_style_error":round(s,8),
                            "spatial_std":round(std,8)}
    return result

def train(family="coral",iterations=160,style_weight=8.,temporal=True):
    header=HERE/("image_nca_weights.h" if family=="marble" else f"image_nca_{family}_weights.h")
    q1,q2,b1,b2,a,b=load_header(header)
    init=[(q1*a).astype(np.float32),b1.astype(np.float32),
          (q2*b).astype(np.float32),b2.astype(np.float32)]
    starts,targets=nca.samples(TRAIN,family)
    heldout,htarget=nca.samples(TEST,family)
    rng=np.random.default_rng(nca.SEED+606)
    params=[v.copy() for v in init]
    momentum=[np.zeros_like(v) for v in params]
    var=[np.zeros_like(v) for v in params]
    for t in range(1,iterations+1):
        ix=rng.choice(len(TRAIN),size=2,replace=False)
        horizon=HORIZONS[t%len(HORIZONS)] if temporal else 20
        loss,grads=backprop_full(starts[ix],targets[ix],params,horizon,style_weight)
        norm=float(np.sqrt(sum(np.sum(g*g) for g in grads)))
        if norm>1.:grads=[g/norm for g in grads]
        lr=.0016 if t<iterations*.65 else .0005
        for k,(weight,g) in enumerate(zip(params,grads)):
            momentum[k]=.9*momentum[k]+.1*g
            var[k]=.999*var[k]+.001*g*g
            weight-=lr*(momentum[k]/(1-.9**t))/(np.sqrt(var[k]/(1-.999**t))+1e-7)
        if t%80==0 or t==iterations:
            print(f"family={family} style={style_weight} temporal={temporal} "
                  f"step={t}/{iterations} horizon={horizon} loss={loss:.6f}",flush=True)
    qa,sa=nca.qpack(params[0])
    qb,sb=nca.qpack(params[2])
    q=(qa.astype(np.int32),qb.astype(np.int32),params[1],params[3],sa,sb)
    return objective_metrics(heldout,htarget,q)

def compare(family="coral",iterations=160,style_weight=8.):
    header=HERE/("image_nca_weights.h" if family=="marble" else f"image_nca_{family}_weights.h")
    original=load_header(header)
    starts,targets=nca.samples(TEST,family)
    results={
        "original_q8":objective_metrics(starts,targets,original),
        "pixel_only_20":train(family,iterations,0.,False),
        "gram_style_temporal":train(family,iterations,style_weight,True),
    }
    output={"schema":"neural_dream_matched_style_temporal_v1",
            "evidence":"HOST-TRAINING-AND-NUMERICAL-NOT-PHYSICAL",
            "family":family,"iterations_per_arm":iterations,"style_weight":style_weight,
            "same_seed":nca.SEED+606,"train_count":12,"holdout_count":5,
            "temporal_horizons":[20,40,64],
            "style_metric":"handcrafted four-channel Gram on centered image, dx,dy,4-neighbor Laplacian",
            "comparison":"matched warmstart/seed/samples/Adam schedule; different losses/horizons",
            "note":"Neither candidate is automatically promoted. Gram statistics measure texture structure, not human aesthetic preference.",
            "results":results}
    suffix="" if style_weight==8. else f"_w{style_weight:g}"
    path=HERE/f"image_nca_{family}_style_objectives{suffix}.json"
    path.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(results,indent=2),flush=True)
    return output

def factorial(family="coral",iterations=160,style_weight=2.):
    """Fully matched 2x2 table: pixel/style × snapshot/temporal horizons.

    Fixed seed, update budget, optimizer and starting quantized weights.
    No subjective artistic superiority claim from Gram loss alone.
    """
    baseline_path=HERE/("image_nca_weights.h" if family=="marble" else f"image_nca_{family}_weights.h")
    starts,targets=nca.samples(TEST,family)
    original=objective_metrics(starts,targets,load_header(baseline_path))
    configs=(("pixel_single",0.,False),
             ("pixel_temporal",0.,True),
             ("style_single",style_weight,False),
             ("style_temporal",style_weight,True))
    outcomes={"original_q8":original}
    for label,w,temporal in configs:
        outcomes[label]=train(family,iterations,w,temporal)
    payload={"schema":"neural_dream_2x2_objectives_v1",
             "evidence":"HOST-TRAINING-AND-NUMERICAL-NOT-PHYSICAL",
             "family":family,"iterations_per_arm":iterations,
             "seed":nca.SEED+606,"train_count":12,"heldout_count":5,
             "gram_style_weight":style_weight,
             "temporal_horizons":[20,40,64],
             "note":"Factorial comparison, no candidate weights promoted or exported. Gram features are handcrafted, not VGG/LPIPS or human preference.",
             "results":outcomes}
    path=HERE/f"image_nca_{family}_factorial_objectives.json"
    path.write_text(json.dumps(payload,indent=2)+"\n")
    return payload

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--family",choices=FAMILIES,default="coral")
    a.add_argument("--iterations",type=int,default=160)
    a.add_argument("--style-weight",type=float,default=8.)
    a.add_argument("--factorial",action="store_true")
    args=a.parse_args()
    if not 10<=args.iterations<=600:a.error("iterations must be 10..600")
    if not 0<=args.style_weight<=20:a.error("style-weight out of bounds")
    if args.factorial:
        result=factorial(args.family,args.iterations,args.style_weight)
        for n,row in result["results"].items():
            print(n, "mse20",row["20"]["image_mse"],
                  "mse160",row["160"]["image_mse"],
                  "gram160",row["160"]["gram_style_error"],
                  "std160",row["160"]["spatial_std"],flush=True)
    else:
        compare(args.family,args.iterations,args.style_weight)
