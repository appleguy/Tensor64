#!/usr/bin/env python3
"""Host-only catalog of trained neural indices under N64-inspired TLUTs.

This is not a Nintendo 64, RDP, Tiny3D, VI or HDMI screenshot. It is a
deterministic image-space contact sheet to choose palette direction.
"""
from pathlib import Path
import numpy as np
from train_image_nca import FAMILIES,samples
from validate_fixed_nca import load_header,simulate
HERE=Path(__file__).resolve().parent
KEYS=np.array([
    [[20,5,54],[138,24,238],[3,229,245],[251,48,188]],
    [[1,19,40],[7,177,177],[255,224,127],[255,43,91]],
    [[13,4,38],[193,30,67],[255,170,30],[99,22,182]],
],dtype=np.float64)
PALETTES=("rainbow","ultraviolet","bioluminescent","molten")
def lut(style,frame=120):
    idx=np.arange(256)
    phase=(idx*(2 if style==0 else 1)+frame*2)&255
    if style==0:
        w=np.sin(2*np.pi*np.arange(256)/256)
        return np.asarray([[int(255*(.23+.77*(.5+.5*w[(p+shift)&255])**2))
            for shift in (0,85,171)] for p in phase],dtype=np.uint8)
    a=phase//64
    b=(a+1)&3
    blend=((phase%64)/64.)[:,None]
    return np.clip(KEYS[style-1,a]*(1-blend)+KEYS[style-1,b]*blend,0,255).astype(np.uint8)

def build():
    out=np.zeros((len(FAMILIES)*160,len(PALETTES)*160,3),dtype=np.uint8)
    for row,family in enumerate(FAMILIES):
        w=HERE/("image_nca_weights.h" if family=="marble" else f"image_nca_{family}_weights.h")
        start,_=samples(np.array([.29],dtype=np.float32),family)
        plane=simulate(start,load_header(w),steps=20,integer=True)[0,...,1]
        indices=np.clip((plane*255).astype(np.int32),0,255)
        for col in range(len(PALETTES)):
            rgb=lut(col)[indices]
            block=np.repeat(np.repeat(rgb,5,axis=0),5,axis=1)
            out[row*160:(row+1)*160,col*160:(col+1)*160,:]=block
    path=HERE/"host_palette_family_contact_sheet.ppm"
    with path.open("wb") as f:
        f.write(f"P6\n{out.shape[1]} {out.shape[0]}\n255\n".encode())
        f.write(out.tobytes())
    print("HOST SIMULATION ONLY",path)
if __name__=="__main__":build()
