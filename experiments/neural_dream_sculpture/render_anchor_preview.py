#!/usr/bin/env python3
"""Host-only texture longevity contact sheet for art review.

Rows: marble/coral/caustic. Columns: learned target, NCA at t=20,
NCA at t=320 unanchored, same trained NCA t=320 checkpoint-anchored.
Same per-row color palette for every cell. No physical-console claim.
"""
from pathlib import Path
import json
import numpy as np
from evaluate_long_horizon import rollout, PHASES
from validate_fixed_nca import load_header
from train_image_nca import FAMILIES, samples
from preview_palette_families import lut

HERE=Path(__file__).resolve().parent
def main():
    tiles=[]
    stats=[]
    phase=np.array([PHASES[2]],dtype=np.float32)
    for i,fam in enumerate(FAMILIES):
        model=HERE/("image_nca_weights.h" if fam=="marble" else f"image_nca_{fam}_weights.h")
        weights=load_header(model)
        start,target=samples(phase,fam)
        raw,m0=rollout(start,weights,0.,320,drift=True)
        anchored,m1=rollout(start,weights,19/256,320,drift=True)
        palette=lut([1,2,3][i],frame=150)
        frames=[target[0],raw[20][0,...,1],raw[320][0,...,1],anchored[320][0,...,1]]
        rendered=[]
        for item in frames:
            idx=np.clip(np.rint(item*255),0,255).astype(np.uint8)
            img=palette[idx]
            rendered.append(np.repeat(np.repeat(img,6,axis=0),6,axis=1))
        tiles.append(np.concatenate(rendered,axis=1))
        stats.append({"family":fam,"unanchored_320_mse":float(np.mean((raw[320][...,1]-target)**2)),
                      "anchored_320_mse":float(np.mean((anchored[320][...,1]-target)**2)),
                      "anchored_mean_motion":m1})
    image=np.concatenate(tiles,axis=0)
    out=HERE/"image_nca_long_horizon_contact_sheet.ppm"
    with out.open("wb") as f:
        f.write(f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode())
        f.write(image.tobytes())
    print(json.dumps({"evidence":"HOST PREVIEW ONLY",
                      "columns":["target","t20","unanchored_t320","anchored_t320"],
                      "rows":stats,"preview":str(out)},indent=2))

if __name__=="__main__":main()
