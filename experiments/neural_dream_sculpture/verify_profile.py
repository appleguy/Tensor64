#!/usr/bin/env python3
"""Validate one physical N64 dream capture and summarize profile bounds.

No console actions. Checks hashes against build matrix manifest and rejects
silent/no-progress captures. CPU phase times are CP0 intervals; sync fences
are blocking tails, not isolated RSP or RDP engine utilization.
"""
import argparse
import datetime
import json
import re
from pathlib import Path
from statistics import mean

FR=re.compile(r"DREAM,FRAME,frames=(\d+),ci=(\d+),nca_us=(\d+),submit_us=(\d+),triangle_count=(\d+)")
PR=re.compile(r"DREAM,PROFILE,frames=(\d+),scene=(\d+),family=(\d+),upscale=(\d+),bgtex=(\d+),nca=(\d+),palette=(\d+),fence=(\d+),staged=(\d+),palette_style=(\d+),nca_period=(\d+),tex_period=(\d+),bg_fast=(\d+),anchor_q8=(\d+),model_us=(\d+),cpu_mesh_us=(\d+),fb_wait_us=(\d+),rdpq_record_us=(\d+),rsp_tail_us=(\d+),detach_us=(\d+),frame_us=(\d+)")

def analyze(cap,rom_sha=None,min_blocks=2):
    meta=json.loads((cap/"meta.json").read_text())
    usb=(cap/"usb_log.txt").read_text(errors="replace")
    if meta.get("status")!="captured":raise ValueError(f"capture not complete: {meta.get('status')}")
    if "T64BENCH,CRASH" in usb or "RSP CRASH" in usb or "DREAM,ERROR" in usb:
        raise ValueError("crash/error in raw USB")
    if rom_sha and meta.get("rom_sha256")!=rom_sha:raise ValueError("unexpected ROM SHA")
    frames=[]
    profiles=[]
    for line in usb.splitlines():
        f=FR.search(line)
        if f:
            stamp=line.split(" ",1)[0]
            frames.append((datetime.datetime.fromisoformat(stamp),tuple(map(int,f.groups()))))
        p=PR.search(line)
        if p:profiles.append(tuple(map(int,p.groups())))
    if len(frames)<min_blocks or len(profiles)<min_blocks:
        raise ValueError(f"missing telemetry blocks: {len(frames)} FRAME, {len(profiles)} PROFILE")
    expected=[f[1][0] for f in frames]
    if expected!=[p[0] for p in profiles] or any(b-a!=120 for a,b in zip(expected,expected[1:])):
        raise ValueError("mismatched or non-monotonic 120-frame intervals")
    configs={p[1:14] for p in profiles}
    if len(configs)!=1:raise ValueError("configuration changed mid-run")
    dt=(frames[-1][0]-frames[0][0]).total_seconds()
    if dt<=0:raise ValueError("invalid frame timestamps")
    fps=(expected[-1]-expected[0])/dt
    names=("frames","scene","family","upscale","bgtex","nca","palette","fence",
           "staged","palette_style","nca_period","tex_period","bg_fast","anchor_q8","model_us","cpu_mesh_us","fb_wait_us","rdpq_record_us",
           "rsp_tail_us","detach_us","frame_us")
    profile={name:round(mean(p[i] for p in profiles),2) for i,name in enumerate(names) if name.endswith("_us")}
    flags=dict(zip(names[1:14],profiles[0][1:14]))
    return dict(schema="tensor64_neural_dream_physical_profile_v3",
                evidence="MEASURED-PHYS: CPU CP0 intervals + HOST-USB FPS",
                qualifier="CPU critical-path waits, not dedicated hardware engine utilization",
                capture=str(cap),rom_sha256=meta["rom_sha256"],sample_blocks=len(profiles),
                timestamp_frame_fps=round(fps,2),config=flags,interval_us=profile,
                triangles_per_frame=frames[0][1][4])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("--sha256")
    p.add_argument("--min-blocks",type=int,default=2)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    result=analyze(a.capture,a.sha256,a.min_blocks)
    out=json.dumps(result,indent=2)+"\n"
    print(out,end="")
    if a.output:
        a.output.write_text(out)
if __name__=="__main__":main()
