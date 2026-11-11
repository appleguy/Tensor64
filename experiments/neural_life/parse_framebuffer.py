#!/usr/bin/env python3
"""Verify and render synchronized N64 framebuffer telemetry.
This validates rendered RGBA16 memory, NOT analog/video/HDMI correctness.
No console access. Raw log and private capture must stay outside Git.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import numpy as np

HDR=re.compile(r"LIFE,PIX_BEGIN,width=(\d+),height=(\d+),stride=(\d+),format=RGBA16,frame=(\d+)")
ROW=re.compile(r"LIFE,PIX,row=(\d+),half=(\d+),data=([a-f0-9]+)")
END=re.compile(r"LIFE,PIX_END,frame=(\d+),xor=([a-f0-9]{8})")
FRAME=re.compile(r"LIFE,FRAME,frames=(\d+),ci=(\d+),nca_us=(\d+),submit_us=(\d+),triangle_count=(\d+)")

def parse(text):
    headers=[x for x in HDR.finditer(text)]
    if len(headers)!=1: raise ValueError(f"expected one complete framebuffer header; got {len(headers)}")
    w,h,stride,frame=map(int,headers[0].groups())
    if (w,h,stride) not in ((80,60,4),(64,60,8),(128,120,4)): raise ValueError("framebuffer schema mismatch")
    tail=text[headers[0].end():]
    ends=list(END.finditer(tail))
    if len(ends)!=1: raise ValueError("missing or duplicated framebuffer terminator")
    if int(ends[0].group(1))!=frame: raise ValueError("frame index mismatch")
    payload=tail[:ends[0].start()]
    words=np.zeros((h,w),dtype=np.uint16)
    rows=set()
    for match in ROW.finditer(payload):
        row=int(match.group(1))
        half=int(match.group(2))
        hexd=match.group(3)
        if row<0 or row>=h or half not in (0,1) or (row,half) in rows or len(hexd)!=4*(w//2):
            raise ValueError(f"invalid or duplicate half row: {row},{half}")
        rows.add((row,half))
        words[row,half*(w//2):(half+1)*(w//2)]=np.array([int(hexd[i*4:i*4+4],16) for i in range(w//2)],dtype=np.uint16)
    if rows!={(y,half) for y in range(h) for half in (0,1)}: raise ValueError("missing framebuffer half rows")
    xor=0
    for y in range(h):
        for x in range(w):
            xor^=int(words[y,x])+(x*257+y*13)
    if (xor & 0xffffffff)!=int(ends[0].group(2),16):
        raise ValueError("pixel signature does not match")
    rgb=np.stack(((words>>11)&31,(words>>6)&31,(words>>1)&31),axis=-1).astype(np.uint8)
    rgb=(rgb.astype(np.uint16)*255//31).astype(np.uint8)
    expanded=np.repeat(np.repeat(rgb,stride,axis=0),stride,axis=1)
    samples=[dict(frames=int(f),ci=int(ci),nca_us=int(n),submit_us=int(s),triangles=int(t)) for f,ci,n,s,t in FRAME.findall(text)]
    metrics={
        "schema":"t64_life_framebuffer_capture_v1","frame":frame,
        "sample_width":w,"sample_height":h,"sample_spacing_px":stride,
        "unique_colors":int(np.unique(words).size),
        "rgb_std":list(map(float,rgb.reshape(-1,3).std(axis=0))),
        "black_fraction":float(np.mean(np.all(rgb<16,axis=-1))),
        "white_fraction":float(np.mean(np.all(rgb>239,axis=-1))),
        "frame_telemetry":samples,
        "meaning":"N64 framebuffer memory sampling; not external video capture",
    }
    if metrics["unique_colors"]<24 or max(metrics["rgb_std"])<20:
        raise ValueError("rendered framebuffer lacks color diversity")
    return expanded,metrics

def save_ppm(path,arr):
    with path.open("wb") as f:
        f.write(f"P6\n{arr.shape[1]} {arr.shape[0]}\n255\n".encode())
        f.write(arr.tobytes())

def main():
    a=argparse.ArgumentParser()
    a.add_argument("raw_usb_log",type=Path)
    a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args()
    rgb,m=parse(opt.raw_usb_log.read_text(errors="replace"))
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    save_ppm(opt.out,rgb)
    (opt.out.parent/(opt.out.stem+"_metrics.json")).write_text(json.dumps(m,indent=2)+"\n")
    print(json.dumps(m,indent=2))
if __name__=="__main__":main()
