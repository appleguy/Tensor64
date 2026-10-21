#!/usr/bin/env python3
"""Neural Life fusion: chemical NCA world drives non-neural advected motes.
Prototype comparison only. Native ROM still uses neural/teacher 2D texture.
"""
import argparse
import hashlib
import json
import subprocess
import numpy as np
import life
from baselines import Particles


class Fusion:
    def __init__(self, mode="bloom", seed=17):
        self.mode=mode
        self.chem=life.World(mode,seed,True,True)
        self.motes=Particles(seed+91)
        self.t=0
        self.state=np.zeros((32,32,8),np.float32)
        for _ in range(160):
            self.chem.step()
        self._compose()

    def _compose(self):
        c=self.chem.state
        p=self.motes.state
        # Chemistry controls large-scale opacity/membranes, motes supply detail.
        self.state[:]=c
        self.state[:,:,1]=np.clip(.7*c[:,:,1]+.85*p[:,:,1],0,1.25)
        self.state[:,:,2]=np.clip(.45*c[:,:,2]+1.25*p[:,:,2],0,1)
        self.state[:,:,3]=np.clip(.6*c[:,:,3]+1.1*p[:,:,3],0,1)
        self.state[:,:,6]=np.clip(.5*c[:,:,6]+.75*p[:,:,6],0,1)

    def step(self):
        self.chem.step()
        # Chemotactic turn toward membrane tangents, not an arbitrary
        # disconnected particle effect.
        v=self.chem.state[:,:,1]
        gy=(np.roll(v,-1,0)-np.roll(v,1,0))*.5
        gx=(np.roll(v,-1,1)-np.roll(v,1,1))*.5
        ix=self.motes.x.astype(np.int32)%32
        iy=self.motes.y.astype(np.int32)%32
        self.motes.x=(self.motes.x-1.3*gy[iy,ix])%32
        self.motes.y=(self.motes.y+1.3*gx[iy,ix])%32
        self.motes.step()
        # Conservatively nudge the chemical field where motes accumulate;
        # this is a genuinely two-way visual coupling, not audio integration.
        self.chem.state[:,:,4]=np.clip(
            self.chem.state[:,:,4] + .0004*self.motes.state[:,:,2],0,1.25)
        self._compose()
        self.t+=1

    def disturb(self, kind,x=16,y=16,radius=5):
        self.chem.disturb(kind,x,y,radius)


def preview(mode, seconds=12, fps=12):
    w=Fusion(mode)
    folder=life.HERE/"artifacts";folder.mkdir(exist_ok=True)
    path=folder/f"{mode}_fusion_s17.mp4"
    cmd=["ffmpeg","-y","-v","error","-f","rawvideo","-pixel_format","rgb24",
         "-video_size","320x320","-framerate",str(fps),"-i","-",
         "-an","-c:v","libx264","-preset","ultrafast","-crf","20",
         "-pix_fmt","yuv420p",str(path)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(seconds*fps):
            target=(i+1)*8//fps
            while w.t<target:w.step()
            rgb=life.render(w,i)
            proc.stdin.write(rgb.tobytes())
            if i==seconds*fps//2:
                (folder/f"{mode}_fusion_s17_mid.png").write_bytes(life.png_bytes(rgb))
            if i==seconds*fps-1:
                (folder/f"{mode}_fusion_s17_end.png").write_bytes(life.png_bytes(rgb))
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError("ffmpeg failed")
    return {"mode":mode,"frames":seconds*fps,"fps":fps,"simulation_hz":8,
            "world_t":w.t,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "path":str(path),"contrast":float(w.state[:,:,1].std())}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=list(life.MODES),default="bloom")
    a=ap.parse_args()
    print(json.dumps(preview(a.mode),indent=2))
