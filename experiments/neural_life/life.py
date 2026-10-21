#!/usr/bin/env python3
"""Neural Life: CPU-only, reproducible 8-state NCA / procedural controls / art.
No network, GPU, downloaded weights or paid services. Separate from Dream lane.
Host films are artistic simulations, never evidence of physical N64 performance.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
N = 32
C = 8
IN = C * 2 + 2
H = 40
SEED = 6452026
# Gray-Scott families. These parameters are creative candidates, not trained.
MODES = {"coral": (.0545, .062), "bloom": (.0367, .0649),
         "aurora": (.024, .0545)}
PALETTES = {"coral": (0.05, .43, .83), "bloom": (.77, .10, .40),
            "aurora": (.50, .78, .06)}


def lap(a):
    return (np.roll(a, 1, 0) + np.roll(a, -1, 0) +
            np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a)


def features(state, mode):
    f, k = MODES[mode]
    centered = state.reshape(-1, C)
    ls = np.stack([lap(state[:, :, c]) for c in range(C)], axis=-1)
    return np.column_stack((centered, ls.reshape(-1, C),
                            np.full(N * N, f), np.full(N * N, k))).astype(np.float32)


def teacher(x):
    # Eight coupled local differential rules. The last six drive memories,
    # pigmentation, nutrients and environmental inertia, not an artist model.
    s, l = x[:, :8].T, x[:, 8:16].T
    u, v, glow, scar, food, temp, memory, age = s
    lu, lv, lg, ls, lf, lt, lm, la = l
    f, k = x[:, 16], x[:, 17]
    uvv = u * v * v
    return np.stack((
        .16 * lu - uvv + f * (1-u),
        .08 * lv + uvv - (f+k) * v,
        .09 * (v-glow) + .035 * lg,
        .035 * (np.abs(lv) - scar) + .025 * ls,
        .016 * (1-food) - .022 * v*food + .055 * lf,
        .016 * (.5-temp) + .05 * lt,
        .027 * (v-memory) + .02 * lm,
        .009 * (v-age) + .012 * la,
    ), axis=1).astype(np.float32)


def initial(mode, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros((N, N, C), dtype=np.float32)
    a[:, :, 0] = 1
    a[:, :, 4] = 1
    a[:, :, 5] = .5
    yy, xx = np.mgrid[:N, :N]
    centers = {"coral": [(16,16),(9,23),(25,8)],
               "bloom": [(16,16),(15,21),(21,17)],
               "aurora": [(5,5),(25,25),(25,5),(5,25)]}[mode]
    for cy, cx in centers:
        radius = 2.8 if mode != "aurora" else 2
        mask = (xx-cx)**2 + (yy-cy)**2 < radius**2
        a[:, :, 0][mask] = .40 + rng.uniform(-.04,.04,mask.sum())
        a[:, :, 1][mask] = .26 + rng.uniform(-.04,.04,mask.sum())
    a[:, :, 6] = .08 * rng.random((N,N))
    return a


def weights_path():
    return HERE / "weights.npz"


def train(steps=1300, seed=SEED):
    rng = np.random.default_rng(seed)
    count = 24576
    # Train on local state and spatial gradients, plus a broad synthetic
    # distribution. This is 1-step imitation, NOT BPTT or learned ecology.
    s = rng.uniform(0,1,(count, C)).astype(np.float32)
    s[:,0] = rng.beta(3,1.5,count)
    s[:,1] = rng.beta(.9,3,count)
    s[:,2:4] *= .45
    s[:,6:8] *= .45
    l = rng.normal(0,.28,(count,C)).astype(np.float32)
    fks = np.array(list(MODES.values()),np.float32)
    mode_ids = rng.integers(0,len(MODES),count)
    x = np.column_stack((s,l,fks[mode_ids])).astype(np.float32)
    y = teacher(x)
    order = rng.permutation(count)
    x,y = x[order],y[order]
    split = 22000
    x_train, y_train = x[:split], y[:split]
    x_val, y_val = x[split:], y[split:]
    # Scale input so mode params are distinguishable within a 40-neuron layer.
    scale = np.array([1]*8+[2]*8+[20,20],np.float32)
    x_train = x_train*scale
    x_val = x_val*scale
    y_train = y_train * 5
    y_val = y_val * 5
    w1 = rng.normal(0,.22,(IN,H)).astype(np.float32)
    b1 = np.zeros(H,np.float32)
    w2 = rng.normal(0,.055,(H,C)).astype(np.float32)
    b2 = np.zeros(C,np.float32)
    params=[w1,b1,w2,b2]
    m=[np.zeros_like(t) for t in params]
    v=[np.zeros_like(t) for t in params]
    for step in range(1,steps+1):
        ids = rng.integers(0,split,384)
        a,t = x_train[ids],y_train[ids]
        pre = a@w1+b1
        h = np.maximum(pre,0)
        delta = (h@w2+b2-t)/len(a)
        gradients = [None]*4
        gradients[2] = h.T@delta
        gradients[3] = delta.sum(0)
        dh = (delta@w2.T)*(pre>0)
        gradients[0] = a.T@dh
        gradients[1] = dh.sum(0)
        rate = .008 if step < int(.7*steps) else .002
        for j,(param,grad) in enumerate(zip(params,gradients)):
            m[j] = .9*m[j]+.1*grad
            v[j] = .999*v[j]+.001*grad*grad
            param -= rate*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-6)
    q1_scale = max(float(np.max(abs(w1)))/127,1e-9)
    q2_scale = max(float(np.max(abs(w2)))/127,1e-9)
    q1 = np.rint(w1/q1_scale).clip(-127,127).astype(np.int8)
    q2 = np.rint(w2/q2_scale).clip(-127,127).astype(np.int8)
    def pred(a,q):
        aw1 = q1.astype(np.float32)*q1_scale if q else w1
        aw2 = q2.astype(np.float32)*q2_scale if q else w2
        return (np.maximum(a@aw1+b1,0)@aw2+b2)
    mse_q = float(np.mean(((pred(x_val,True)-y_val)/5)**2))
    mse_fp = float(np.mean(((pred(x_val,False)-y_val)/5)**2))
    null = float(np.mean((y_val/5)**2))
    np.savez(weights_path(),w1=q1,w2=q2,b1=b1,b2=b2,
             s1=np.float32(q1_scale),s2=np.float32(q2_scale),scale=scale)
    # Export C header with exact Q8 data for the independent native prototype.
    def crows(array):
        return ",\n".join("  {"+",".join(str(int(x)) for x in row)+"}" for row in array)
    header = "#pragma once\n#include <stdint.h>\n"
    header += "/* CPU-learned one-step Gray-Scott 8-state hybrid, no GPU. */\n"
    header += f"#define LIFE_IN {IN}\n#define LIFE_H {H}\n#define LIFE_C {C}\n"
    header += f"#define LIFE_S1 {q1_scale:.9g}f\n#define LIFE_S2 {q2_scale:.9g}f\n"
    header += f"static const int8_t life_w1[{IN}][{H}] = {{\n{crows(q1)}\n}};\n"
    header += f"static const int8_t life_w2[{H}][{C}] = {{\n{crows(q2)}\n}};\n"
    for name,a in (("b1",b1),("b2",b2),("scale",scale)):
        header += f"static const float life_{name}[{len(a)}] = {{"+",".join(f"{float(z):.9e}f" for z in a)+"};\n"
    (HERE/"weights.h").write_text(header)
    result = {"training_method":"CPU NumPy one-step supervised teacher distillation",
              "teacher":"coupled Gray-Scott + pigment/nutrient/memory differential rules",
              "train_count":split,"heldout_count":count-split,"steps":steps,
              "learned_int8_weights":int(q1.size+q2.size),
              "learned_float_biases":int(b1.size+b2.size),
              "heldout_mse_float":mse_fp,"heldout_mse_q8":mse_q,
              "heldout_zero_delta_mse":null,
              "quantized_ratio_to_zero":mse_q/null}
    (HERE/"training_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    if not np.isfinite(mse_q) or mse_q>0.35*null:
        raise RuntimeError("NCA heldout MSE gate failed; no model promotion")
    print(json.dumps(result,indent=2))
    return result


class World:
    def __init__(self, mode, seed, learned=True, hybrid=False):
        self.mode=mode
        self.seed=seed
        self.learned=learned
        self.hybrid=hybrid
        self.state=initial(mode,seed)
        self.t=0
        self.rng=np.random.default_rng(seed+151)
        if learned:
            with np.load(weights_path()) as w:
                self.w1=w["w1"].astype(np.float32)*float(w["s1"])
                self.w2=w["w2"].astype(np.float32)*float(w["s2"])
                self.b1=w["b1"]
                self.b2=w["b2"]
                self.scale=w["scale"]

    def disturb(self, typ, x=16,y=16,radius=5):
        yy,xx=np.mgrid[:N,:N]
        # Wrapped distance supports toroidal behavior and edge interactions.
        dx=np.minimum(abs(xx-x),N-abs(xx-x))
        dy=np.minimum(abs(yy-y),N-abs(yy-y))
        m=(dx*dx+dy*dy)<=radius*radius
        if typ=="damage":
            self.state[m,0]=1; self.state[m,1]=0; self.state[m,2]=0
        elif typ=="nutrient":
            self.state[m,0]=.35;self.state[m,1]=.55;self.state[m,4]=1
        elif typ=="heat":
            self.state[m,5]=1; self.state[m,1]*=.65
        else:raise ValueError(typ)

    def step(self):
        x=features(self.state,self.mode)
        if self.learned:
            a=x*self.scale
            delta=(np.maximum(a@self.w1+self.b1,0)@self.w2+self.b2)/5
            if self.hybrid:
                # Controlled stabilizer: make the procedural share explicit.
                # A visually good result here is not a learned-only NCA win.
                alpha = .12 if self.mode=='bloom' else .02
                delta=alpha*delta+(1-alpha)*teacher(x)
        else:
            delta=teacher(x)
        self.state=np.clip(self.state+delta.reshape(N,N,C),0,1.25)
        # Control: interventions affect ecology; periodic bounded stimuli
        # prevent the neutral gray fixed point from posing as "living".
        if self.t%109==0 and self.t>0:
            self.disturb("nutrient",int(self.rng.integers(0,32)),
                         int(self.rng.integers(0,32)),3)
        self.t+=1


def bilinear(a, xx, yy):
    x0=np.floor(xx).astype(np.int32)%N
    y0=np.floor(yy).astype(np.int32)%N
    fx=(xx-np.floor(xx)).astype(np.float32)
    fy=(yy-np.floor(yy)).astype(np.float32)
    return (a[y0,x0]*(1-fx)*(1-fy)+a[y0,(x0+1)%N]*fx*(1-fy)+
            a[(y0+1)%N,x0]*(1-fx)*fy+a[(y0+1)%N,(x0+1)%N]*fx*fy)


def render(world, frame, side=320):
    # Procedural optics are deliberately separate from the trained simulation.
    # Multi-scale phase, faux refraction, interference, bioluminescent ribbons.
    yy,xx=np.mgrid[:side,:side].astype(np.float32)
    x=(xx+.5)/side*32
    y=(yy+.5)/side*32
    s=world.state
    ang=.021*frame
    twist=.39*np.sin(y*.29+ang)+.24*np.cos(x*.31-ang*.8)
    xw=x+twist+.28*np.sin(y*.83+ang)
    yw=y+.35*np.cos(x*.52-ang)+.14*np.sin(x*.8+y*.33)
    v=bilinear(s[:,:,1],xw,yw)
    u=bilinear(s[:,:,0],xw,yw)
    glow=bilinear(s[:,:,2],xw,yw)
    scar=bilinear(s[:,:,3],xw,yw)
    mem=bilinear(s[:,:,6],xw,yw)
    dx=np.abs(v-bilinear(s[:,:,1],xw+.65,yw))
    dy=np.abs(v-bilinear(s[:,:,1],xw,yw+.65))
    edges=np.minimum(1,(dx+dy)*4.3)
    phase=8*v+2.4*glow+2.1*mem+.045*frame+.25*np.sin(x+y)
    micro=np.sin(phase*3.4+np.sin(xw*1.9-yw*1.7)+ang*2)**2
    intensity=np.clip(.06+1.75*v+1.4*edges+.38*glow+.14*micro*edges+
                      .18*scar,0,1.65)
    base=PALETTES[world.mode]
    hues=np.array(base,np.float32)
    wave=np.stack([np.sin(phase*1.31+hues[j]*6.283+.4*np.sin(xw*.3+yw*.4))
                   for j in range(3)],axis=-1)
    light=(.18+.82*(.5+.5*wave)**1.5)
    rgb=255*np.clip((light*intensity[:,:,None])**.85,0,1)
    # Dark high-contrast deep space provides shape and avoids grid imagery.
    return rgb.astype(np.uint8)


def png_bytes(rgb):
    h,w,_=rgb.shape
    def chunk(tag,data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
    raw=b"".join(b"\0"+rgb[y].tobytes() for y in range(h))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">2I5B",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw,6))+chunk(b"IEND",b"")


def summary(world):
    s=world.state
    return {"t":world.t,"v_std":float(s[:,:,1].std()),
            "v_mean":float(s[:,:,1].mean()),
            "active_cells":int((s[:,:,1]>.12).sum()),
            "spatial_contrast":float(np.abs(lap(s[:,:,1])).mean()),
            "sha256":hashlib.sha256(s.tobytes()).hexdigest()}


def preview(mode="coral", seed=17, seconds=8, fps=12, side=320, learned=True, hybrid=False, warmup=160):
    out=HERE/"artifacts"
    out.mkdir(exist_ok=True)
    name=f"{mode}_{'hybrid' if hybrid else ('nca' if learned else 'teacher')}_s{seed}"
    world=World(mode,seed,learned,hybrid)
    for _ in range(warmup): world.step()
    first=render(world,0,side)
    (out/f"{name}_start.png").write_bytes(png_bytes(first))
    mp4=out/f"{name}.mp4"
    cmd=["ffmpeg","-y","-v","error","-f","rawvideo","-pixel_format","rgb24",
         "-video_size",f"{side}x{side}","-framerate",str(fps),"-i","-",
         "-an","-c:v","libx264","-preset","ultrafast","-crf","20",
         "-pix_fmt","yuv420p",str(mp4)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    frames=seconds*fps
    try:
        for frame in range(frames):
            # 8 Hz evolution, independent render cadence. At 12 FPS:
            # every third frame advances two neural steps.
            target=((frame+1)*8)//fps
            while world.t < warmup+target:
                world.step()
            rgb=render(world,frame,side)
            proc.stdin.write(rgb.tobytes())
            if frame==frames//2:
                (out/f"{name}_mid.png").write_bytes(png_bytes(rgb))
            if frame==frames-1:
                (out/f"{name}_end.png").write_bytes(png_bytes(rgb))
    finally:
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError(f"ffmpeg failed: {proc.returncode}")
    return {"name":name,"path":str(mp4),"sha256":hashlib.sha256(mp4.read_bytes()).hexdigest(),
            "frames":frames,"fps":fps,"simulation_hz":8,"warmup":warmup,
            "world":summary(world)}


def evaluate():
    evidence={}
    for mode in MODES:
        evidence[mode]={}
        for arm in ('nca','hybrid','teacher'):
            learned = arm != 'teacher'
            w=World(mode,17,learned,arm=='hybrid')
            snapshots={}
            # 8 updates/s: 30 s, 2 min, 10 min checkpoints.
            for t in (240,960,4800):
                while w.t<t:w.step()
                snapshots[str(t)]=summary(w)
                if t==960:
                    before=w.state.copy()
                    w.disturb("damage")
                    snapshots["damage_affected"]=int(np.sum(abs(before-w.state)>.01))
            evidence[mode][arm]=snapshots
    (HERE/"artifacts").mkdir(exist_ok=True)
    (HERE/"artifacts/evaluation.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence,indent=2))
    return evidence


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["train","preview","evaluate"])
    ap.add_argument("--mode",choices=list(MODES),default="coral")
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--seconds",type=int,default=8)
    ap.add_argument("--steps",type=int,default=1300)
    ap.add_argument("--teacher",action="store_true")
    ap.add_argument("--hybrid",action="store_true")
    args=ap.parse_args()
    if args.action=="train":train(args.steps)
    if args.action=="preview":print(json.dumps(preview(args.mode,args.seed,args.seconds,learned=not args.teacher,hybrid=args.hybrid),indent=2))
    if args.action=="evaluate":evaluate()
