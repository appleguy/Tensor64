#!/usr/bin/env python3
"""Verify all independently sampled N64 RDP frames from a long physical run.
This is a time-lapse of actual 80x60 framebuffer samples, not video/HDMI.
"""
from pathlib import Path
import argparse
import json
import re
import numpy as np
from parse_framebuffer import parse as parse_one, save_ppm

SERIES_HEAD=re.compile(r"LIFE,SERIES_BEGIN,count=(\d+),format=RGBA16,stride=4")
SERIES_END=re.compile(r"LIFE,SERIES_END,count=(\d+)")
HEAD=re.compile(r"LIFE,PIX_BEGIN,width=80,height=60,stride=4,format=RGBA16,frame=(\d+),slot=(\d+),steps=(\d+),mode=(\d+)")
END=re.compile(r"LIFE,PIX_END,frame=(\d+),xor=([0-9a-f]{8}),slot=(\d+)")
SNAP=re.compile(r"LIFE,SNAPSHOT,slot=(\d+),frame=(\d+),steps=(\d+),mode=(\d+)")


def parse_series(log):
    heads=list(SERIES_HEAD.finditer(log))
    ends=list(SERIES_END.finditer(log))
    if len(heads)!=1 or len(ends)!=1: raise ValueError("expected one bounded completed series")
    count=int(heads[0].group(1))
    if count!=4 or int(ends[0].group(1))!=count or heads[0].start()>=ends[0].start():
        raise ValueError("series count/order invalid")
    if log.count("LIFE,PIX_CAPTURE_DONE")!=1 or "T64BENCH,CRASH" in log:
        raise ValueError("capture completion or guest health invalid")
    snapshot_markers=[tuple(map(int,m.groups())) for m in SNAP.finditer(log)]
    if len(snapshot_markers)!=count or [x[0] for x in snapshot_markers]!=list(range(count)):
        raise ValueError("invalid snapshot markers")
    payload=log[heads[0].end():ends[0].start()]
    found=list(HEAD.finditer(payload))
    if len(found)!=count: raise ValueError("expected four complete RDP frame headers")
    images=[];metadata=[];past_frame=-1;past_steps=-1
    for slot,head in enumerate(found):
        frame,k,steps,mode=map(int,head.groups())
        if k!=slot or (k,frame,steps,mode)!=snapshot_markers[k]:
            raise ValueError("snapshot frame metadata mismatch")
        if frame<=past_frame or steps<=past_steps:
            raise ValueError("nonmonotonic frame/simulation progression")
        past_frame, past_steps=frame,steps
        start=head.end()
        end=found[slot+1].start() if slot+1<count else len(payload)
        section=payload[start:end]
        matches=list(END.finditer(section))
        if len(matches)!=1:raise ValueError("bad frame footer")
        endframe,digest,end_slot=matches[0].groups()
        if int(endframe)!=frame or int(end_slot)!=slot:raise ValueError("frame footer mismatch")
        extra=section[matches[0].end():]
        if extra.strip():raise ValueError("unexpected records following frame")
        # Reuse the rigorously checked RGB5551 half-row and XOR decoder.
        standalone=(f"LIFE,PIX_BEGIN,width=80,height=60,stride=4,format=RGBA16,frame={frame}\n"
                    +section[:matches[0].start()]
                    +f"LIFE,PIX_END,frame={frame},xor={digest}\n")
        img, m=parse_one(standalone)
        m.update(slot=slot,guest_frame=frame,simulation_steps=steps,mode=mode,
                 provenance="PHYSICAL_RDP_BUFFER_SAMPLED_NEAREST_NEIGHBOR")
        images.append(img);metadata.append(m)
    # No legacy formatting masquerading as a complete 4-frame capture.
    return images,metadata


def main():
    p=argparse.ArgumentParser()
    p.add_argument("usb_log",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    raw=a.usb_log.read_text(errors="replace")
    imgs,records=parse_series(raw)
    a.out.mkdir(parents=True,exist_ok=True)
    for image,rec in zip(imgs,records):
        save_ppm(a.out/f"physical_{rec['slot']:02d}_frame{rec['guest_frame']}.ppm",image)
    (a.out/"series_verified.json").write_text(json.dumps(records,indent=2)+"\n")
    # Contact sheet is frame samples only, not interpolated or HDMI video.
    contact=np.concatenate(imgs,axis=1)
    save_ppm(a.out/"physical_contact.ppm",contact)
    print(json.dumps({"frames":len(imgs),"guest_frames":[v["guest_frame"] for v in records],
                      "unique_colors":[v["unique_colors"] for v in records]},indent=2))


if __name__=="__main__":
    main()
