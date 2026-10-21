#!/usr/bin/env python3
"""Non-neural visual controls for Neural Life: cyclic CA and advected particles.
Same palette/optical renderer as the NCA; no extra dependencies or GPU."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
import life


class Cyclic:
    def __init__(self, seed=17):
        self.mode="bloom"
        self.rng=np.random.default_rng(seed)
        y,x=np.mgrid[:32,:32]
        self.phase=(np.floor(np.arctan2(y-15.5,x-15.5)*12/(2*np.pi)).astype(np.int32)
                    +((x*x+y*y)//75))%12
        self.t=0
        self.state=np.zeros((32,32,8),np.float32)
        self._present()

    def _present(self):
        theta=self.phase*(2*np.pi/12)
        self.state[:,:,1]=.5+.42*np.cos(theta)
        self.state[:,:,2]=.5+.42*np.sin(theta)
        self.state[:,:,6]=.5+.4*np.sin(theta*2)
        self.state[:,:,3]=np.abs(life.lap(self.state[:,:,1]))*.15

    def step(self):
        p=self.phase
        nxt=(p+1)%12
        n=(np.roll(p,1,0)==nxt).astype(np.int16)
        n+=(np.roll(p,-1,0)==nxt)
        n+=(np.roll(p,1,1)==nxt)
        n+=(np.roll(p,-1,1)==nxt)
        n+=(np.roll(np.roll(p,1,0),1,1)==nxt)
        n+=(np.roll(np.roll(p,1,0),-1,1)==nxt)
        n+=(np.roll(np.roll(p,-1,0),1,1)==nxt)
        n+=(np.roll(np.roll(p,-1,0),-1,1)==nxt)
        self.phase=np.where(n>=2,nxt,p)
        if self.t%75==0:
            cx=int(self.rng.integers(0,32))
            cy=int(self.rng.integers(0,32))
            self.phase[cy-2:cy+2,cx-2:cx+2]=int(self.rng.integers(0,12))
        self._present()
        self.t+=1


class Particles:
    def __init__(self, seed=17):
        self.mode="aurora"
        self.rng=np.random.default_rng(seed)
        self.x=self.rng.uniform(0,32,2200).astype(np.float32)
        self.y=self.rng.uniform(0,32,2200).astype(np.float32)
        self.phase=self.rng.uniform(0,6.283,2200).astype(np.float32)
        self.state=np.zeros((32,32,8),np.float32)
        self.t=0

    def step(self):
        cx=self.x-16;cy=self.y-16
        a=np.arctan2(cy,cx)
        field=np.sin(self.y*.29+self.t*.031)+np.cos(self.x*.21-self.t*.026)
        self.x=(self.x+.33*np.cos(a+1.58)+.18*np.sin(field+self.phase))%32
        self.y=(self.y+.33*np.sin(a+1.58)+.18*np.cos(field-self.phase))%32
        yi=self.y.astype(np.int32)%32;xi=self.x.astype(np.int32)%32
        density=np.zeros((32,32),np.float32)
        np.add.at(density,(yi,xi),1.)
        density=np.clip(density/10,0,1.0)
        trail=self.state[:,:,1]
        trail[:]=np.clip(.82*trail+.13*density+.03*(np.roll(trail,1,0)+
                                np.roll(trail,-1,0)+np.roll(trail,1,1)+
                                np.roll(trail,-1,1))/4,0,1)
        self.state[:,:,2]=np.clip(.9*self.state[:,:,2]+.1*density,0,1)
        self.state[:,:,6]=np.clip(.9*self.state[:,:,6]+.1*np.roll(density,1,0),0,1)
        self.state[:,:,3]=np.clip(abs(life.lap(trail))*.4,0,1)
        self.t+=1


def preview(kind, seconds=12, fps=12):
    world=Cyclic() if kind=="cyclic" else Particles()
    folder=life.HERE/"artifacts";folder.mkdir(exist_ok=True)
    path=folder/(kind+"_baseline.mp4")
    cmd=["ffmpeg","-y","-v","error","-f","rawvideo","-pixel_format","rgb24",
         "-video_size","320x320","-framerate",str(fps),"-i","-",
         "-an","-c:v","libx264","-preset","ultrafast","-crf","20",
         "-pix_fmt","yuv420p",str(path)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for f in range(seconds*fps):
            target=(f+1)*8//fps
            while world.t<target:world.step()
            rgb=life.render(world,f,320)
            proc.stdin.write(rgb.tobytes())
            if f==(seconds*fps)//2:
                (folder/(kind+"_baseline_mid.png")).write_bytes(life.png_bytes(rgb))
    finally:
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("ffmpeg failure")
    return {"kind":kind,"path":str(path),
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "frames":seconds*fps,"fps":fps,"simulation_hz":8,
            "state_std":float(world.state[:,:,1].std())}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("kind",choices=["cyclic","particles"])
    a=ap.parse_args()
    print(json.dumps(preview(a.kind),indent=2))
