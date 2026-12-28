"""Decode the c128 combine experiment with explicit PI observation brackets."""
from collections import deque
from functools import partial

import q8_pipe_log as pipe
import q8_sd_engine as engine
import sc64_joint_log as joint
import sc64_wide_log as wide
from sc64_trace import MASK

read = partial(wide.read, family="COMB")
PLAN = ("COMB,PLAN,cases=64,row=0x0005d760,q0=0x00063000,"
        "row_bytes=22560,q_bytes=27648,gap=128,guard=2048,target=194")
END = "COMB,END,cases=64,errors=0"
HALF = [(layout,mode,width) for mode,width in (
    ("pi",4096), ("pi",23552), ("pi",27648), ("cpu",0),
    ("serial",23552), ("overlap",23552), ("serial",27648), ("overlap",27648))
        for layout in ("orig","shift")]
ORDER = (HALF + HALF[::-1])*2
LOCATIONS = {0:(0,0), 4096:(0x1009f000,0x63000),
             23552:(0x100a0000,0x64000), 27648:(0x100a0000,0x63000)}


def verify(lines):
    rows = deque(lines)
    image = read(rows, "IMAGE", "mode boot tuned fast_raw trace_raw ok")
    if ((image["mode"], image["boot"], image["tuned"], image["fast_raw"] >> 16,
         image["trace_raw"] >> 16, image["ok"]) !=
            ("image_c", 0x03071240, 0x000f0028, 0x5b00, 0x0800, 1)
            or engine._pop(rows) != PLAN):
        raise ValueError("unsupported image or combine plan")
    cases = []
    for i, (layout, mode, size) in enumerate(ORDER):
        name = f"c{i}"
        cart, dram = LOCATIONS[size]
        arm = read(rows, "ARM", "pass layout mode bytes cart dram", name)
        if arm != {"pass":i,"layout":layout,"mode":mode,"bytes":size,"cart":cart,"dram":dram}:
            raise ValueError(f"{name}: wrong mode or placement")
        vi = read(rows,"VI","control origin width v_sync v_start x_scale y_scale target",name)
        if vi != dict(control=0x3202, origin=0x2dda40, width=640, v_sync=525,
                      v_start=0x002501ff, x_scale=1024, y_scale=1024, target=194):
            raise ValueError(f"{name}: VI geometry changed")
        t = read(rows,"TIME","pre_lo pre_line pre_hi post_lo post_line post_hi origin_end v_start_end",name)
        span = read(rows,"SPAN","start combine_lo combine_hi end",name)
        origin = t["pre_lo"]
        for k in ("pre_lo","pre_hi","post_lo","post_hi"):
            t[k] = (t[k]-origin)&MASK
        for k in ("start","end"):
            span[k] = (span[k]-origin)&MASK
        if not (t["pre_hi"]<=span["start"]<span["end"]<=t["post_lo"]<=t["post_hi"]<1<<31
                and t["pre_line"]==vi["target"] and t["post_line"]<=vi["v_sync"]
                and t["origin_end"]==vi["origin"] and t["v_start_end"]==vi["v_start"]):
            raise ValueError(f"{name}: inconsistent display or total interval")
        if mode=="pi":
            if span["combine_lo"] or span["combine_hi"]:
                raise ValueError(f"{name}: unexpected combine")
        else:
            for k in ("combine_lo","combine_hi"):
                span[k] = (span[k]-origin)&MASK
            if not span["start"]<=span["combine_lo"]<span["combine_hi"]<=span["end"]:
                raise ValueError(f"{name}: invalid combine interval")
        raw = read(rows,"PI","launch_lo len_lo launch_hi poll_lo status busy_lo idle_hi final join_hi",name)
        pi = None
        if size:
            anchor = dict(case=name,origin_count=origin,post_count=span["start"],first_poll=span["end"])
            pi = next(joint.fragments([dict(raw,id=0)],anchor,size,dram))
            pi["cart"] = cart
            if mode=="serial" and pi["join_hi"]>span["combine_lo"]:
                raise ValueError(f"{name}: serial compute before PI join")
            if mode=="overlap" and (pi["launch_hi"]>span["combine_lo"]
                                    or pi["poll_lo"]<span["combine_hi"]):
                raise ValueError(f"{name}: observation inside compute")
        elif any(raw.values()):
            raise ValueError(f"{name}: CPU-only arm issued PI")
        check = read(rows,"CHECK","pi_bytes pi_bad pi_guard row_bad row_guard output_bad frame_bad frame_guard ok",name)
        if check!=dict(pi_bytes=size,pi_bad=0,pi_guard=0,row_bad=0,row_guard=0,output_bad=0,
                       frame_bad=0,frame_guard=0,ok=1):
            raise ValueError(f"{name}: failed bytes, output or guards")
        p = read(rows,"PROFILE","pass boot data restored fast_on fast_end fast_off ok")
        profile = pipe.check_profile(dict(p,mode="image_c"),image,i)
        cases.append(dict(case=name,arm=arm,origin_count=origin,stamps=t,view=vi,
                          span=span,pi=pi,check=check,profile=profile))
    if list(rows)!=[END]:
        raise ValueError("unexpected combine records or missing terminal")
    return dict(mode="image_c",image=image,cases=cases,timing_usable=True,
                units="Count relative to pre_lo. PI completion interval includes observation lag.")

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
