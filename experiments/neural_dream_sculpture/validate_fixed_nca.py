#!/usr/bin/env python3
"""N64 fixed-point inference numerical acceptance vs frozen image NCA Q8 float."""
import re,json
from pathlib import Path
import numpy as np
import train_image_nca as t

HERE=Path(__file__).resolve().parent
def load_header(path=None):
    src=(Path(path) if path is not None else HERE/"image_nca_weights.h").read_text()
    def arr(name,shape):
        raw=re.search(r"static const (?:int8_t|float) "+name+r"\[[^;]+?= \{(.*?)\};",src,re.S).group(1)
        nums=np.array(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?",raw),dtype=np.float64)
        return nums.reshape(shape)
    s1=float(re.search(r"#define NCA_W1_SCALE ([0-9.e+-]+)",src).group(1))
    s2=float(re.search(r"#define NCA_W2_SCALE ([0-9.e+-]+)",src).group(1))
    return arr("NCA_W1",(4,24)).astype(np.int32),arr("NCA_W2",(24,2)).astype(np.int32),arr("NCA_B1",(24,)),arr("NCA_B2",(2,)),s1,s2

def simulate(start,weights,steps=20,integer=False):
    w1,w2,b1,b2,s1,s2=weights
    state=start.copy()
    if integer:
        bias1=np.rint(b1*(256/s1)).astype(np.int32)
        bias2=np.rint(b2*(256/(s1*s2))).astype(np.int32)
    for _ in range(steps):
        feature=np.concatenate((state,t.roll_lap(state)),axis=-1)
        if integer:
            fx=np.rint(feature*256).astype(np.int32)
            h=np.clip(fx@w1+bias1,0,32767)
            delta=(h@w2+bias2)*float(s1*s2/256)
        else:
            h=np.maximum(feature@(w1*s1)+b1,0)
            delta=h@(w2*s2)+b2
        state=np.clip(state+.2*delta,0,1).astype(np.float32)
    return state

def test():
    ws=load_header()
    starts,targets=t.samples(np.array([.29,1.13,2.57,4.48,5.66],dtype=np.float32))
    fp=simulate(starts,ws,20,False)
    fixed=simulate(starts,ws,20,True)
    err=float(np.mean((fixed[...,1]-fp[...,1])**2))
    maxe=float(np.max(np.abs(fixed[...,1]-fp[...,1])))
    loss=float(np.mean((fixed[...,1]-targets)**2))
    baseline=float(np.mean((fp[...,1]-targets)**2))
    out={"fixed_div_float_mse":err,"max_abs_delta":maxe,
         "fixed_image_mse":loss,"float_image_mse":baseline,
         "fixed_l2_degradation_pct":100*(loss/baseline-1)}
    print(json.dumps(out,indent=2))
    assert err < .0006, "fixed numerical drift too large"
    assert loss < baseline*1.08, "fixed visual reconstruction deteriorated"
    return out
if __name__=="__main__":test()
