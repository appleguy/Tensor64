#!/usr/bin/env python3
"""Host-only NCA rollout and RGB preview. Not a screenshot of the N64 ROM."""
from pathlib import Path
import re, sys
import numpy as np

ROOT=Path(__file__).resolve().parent
s=(ROOT/"nca_weights.h").read_text()
def coeff(name,shape,dtype):
    data=re.search(r"static const (?:int8_t|float) "+name+r"\[[^;]+?= \{(.*?)\};",s,re.S).group(1)
    return np.array(re.findall(r"(?<![a-zA-Z])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?",data),dtype=dtype).reshape(shape)
q1=coeff("NCA_W1",(4,12),np.float32)
q2=coeff("NCA_W2",(12,2),np.float32)
b1=coeff("NCA_B1",(12,),np.float32)
b2=coeff("NCA_B2",(2,),np.float32)
m1=float(re.search(r"#define NCA_W1_SCALE ([0-9e.+-]+)",s).group(1))
m2=float(re.search(r"#define NCA_W2_SCALE ([0-9e.+-]+)",s).group(1))

def evolve(steps=250):
    n=32
    y,x=np.mgrid[0:n,0:n]
    mask=((x-15.5)**2+(y-15.5)**2<20)|((x-8)**2+(y-9)**2<9)|((x-25)**2+(y-23)**2<11)
    u=np.where(mask,.3,1.).astype(np.float32)
    v=np.where(mask,.61,0.).astype(np.float32)
    snaps={}
    for step in range(steps+1):
        if step in [0,25,75,150,250,500,1000]: snaps[step]=(u.copy(),v.copy())
        if step==steps:break
        if step!=0 and step%72==0:
            n=step//72
            cx=(7+n*11)&31; cy=(19+n*7)&31
            for dy in range(-3,4):
                for dx in range(-3,4):
                    if dx*dx+dy*dy<=9:
                        u[(cy+dy)&31,(cx+dx)&31]=.24
                        v[(cy+dy)&31,(cx+dx)&31]=.74
        lu=np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-4*u
        lv=np.roll(v,1,0)+np.roll(v,-1,0)+np.roll(v,1,1)+np.roll(v,-1,1)-4*v
        inp=np.stack([u,v,lu,lv],axis=-1)
        h=np.maximum(inp@(q1*m1)+b1,0)
        update=(h@(q2*m2)+b2)/5
        u=np.clip(u+update[...,0]*.2,0,1)
        v=np.clip(v+update[...,1]*.2,0,1)
        if not np.isfinite(v).all(): raise RuntimeError("NCA diverged")
    print("NCA host Q8 rollout:",steps,"steps; v_mean",round(float(v.mean()),5),"v_std",round(float(v.std()),5),
          "min",round(float(v.min()),5),"max",round(float(v.max()),5))
    if steps>=150 and not (v.std()>.004):
        raise RuntimeError("NCA lost spatial texture contrast")
    return snaps

def save_ppm(snaps):
    scenes=list(snaps.items())
    sc=16
    h=32*sc
    w=len(scenes)*32*sc
    canvas=np.zeros((h,w,3),dtype=np.uint8)
    y,x=np.mgrid[0:32,0:32]
    waves=np.sin(np.arange(256)*2*np.pi/256)
    for i,(step,(u,v)) in enumerate(scenes):
        frame=step*3
        nx=(v*205).astype(np.int32)
        ny=(u*130).astype(np.int32)
        p0=x*13+y*8+frame*3+nx
        p1=y*17-x*9-frame*2+ny
        p2=((x-16)**2+(y-16)**2)+frame*2+nx
        p3=x*11-y*9-frame*4+nx-ny
        idx=np.clip(128+(41*waves[p0&255]).astype(np.int32)+
                           (43*waves[p1&255]).astype(np.int32)+
                           (30*waves[p2&255]).astype(np.int32)+
                           (30*waves[p3&255]).astype(np.int32),0,255)
        phase=(np.arange(256)*2+frame*2)&255
        rgb=np.stack([255*(.11+.89*(.5+.5*waves[(phase+sh)&255])**2)
                      for sh in (0,85,171)],axis=1).astype(np.uint8)
        canvas[:,i*32*sc:(i+1)*32*sc]=np.repeat(np.repeat(rgb[idx],sc,0),sc,1)
    path=ROOT/"host_neural_rollout.ppm"
    with path.open("wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode());f.write(canvas.tobytes())
    print("Wrote",path,"(host simulation only)")

if __name__=="__main__":
    d=evolve(int(sys.argv[1]) if len(sys.argv)>1 else 250)
    save_ppm(d)
