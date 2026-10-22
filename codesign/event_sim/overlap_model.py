"""Pre-console source-driven CPU/RSP overlap for opt-in X5V6_OVERLAP.

One RSP FIFO; attention is W7 P1 key/softmax/value per head; FFN is
14 gate/up commands (7x192 tiles) and 7 chunk CPU epilogue/SwiGLU consumers.

Duration inputs ONLY from pre-overlap B calibration. No overlap-ROM captures.
The command-splitting setup cost is unmeasured; explicit sensitivity bands
are necessary. This model does NOT apply legacy W7 wins as wall-time offsets.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from .calibration import Instruction,Calibration

ATTN_HEADS=8
FFN_CHUNKS=7

@dataclass
class PipelineSpec:
    kind:str
    ids:list[int]
    cpu_pre:int
    cpu_finish:int
    cpu_chunks:list[int]
    issue_overhead:int
    rsp_ticks:list[int]
    baseline_cpu:int
    original_ids:list[int]

def _chunks(total,n):
    return [total//n+(i<total%n) for i in range(n)]

def _stage_cpu(seq,stages):
    stage=None;tot=0
    for x in seq:
        if x.kind=="STAGE_BEG":stage=x.arg
        if stage in stages:
            tot+=x.delay
        if x.kind=="STAGE_END":stage=None
    return tot

def _gemv(seq):
    return [z for z in seq if z.kind=="RSP_SUBMIT" and z.arg<4096]

def _window_for_pass(seq):
    def stage_beg_before(i,stage):
        for j in range(i,-1,-1):
            if seq[j].kind=="STAGE_BEG" and seq[j].arg==stage:return j
        raise ValueError("missing overlap stage")
    def stage_end_after(i,stage):
        for j in range(i,len(seq)):
            if seq[j].kind=="STAGE_END" and seq[j].arg==stage:return j
        raise ValueError("missing overlap stage end")
    key=next(i for i,z in enumerate(seq) if z.kind=="RSP_SUBMIT" and 4096<=z.arg<8192)
    val=next(i for i,z in enumerate(seq) if z.kind=="RSP_SUBMIT" and 8192<=z.arg<12288)
    attn=(stage_beg_before(key,8),stage_end_after(val,11))
    cmds=[(i,z.arg) for i,z in enumerate(seq) if z.kind=="RSP_SUBMIT" and z.arg<4096]
    if len(cmds)<5:raise ValueError("expected at least 5 GEMVs in a dense pass")
    gate,up=cmds[-3:-1]
    ffn=(stage_beg_before(gate[0],3),stage_end_after(up[0],12))
    if not attn[1]<ffn[0]:raise ValueError("overlap regions intersect")
    return attn,ffn, (next(x.arg for x in seq if x.kind=="RSP_SUBMIT" and 4096<=x.arg<8192),
                     next(x.arg for x in seq if x.kind=="RSP_SUBMIT" and 8192<=x.arg<12288),
                     gate[1],up[1])

def _spec(kind,part,ids,cal,first_id,setup_multiplier):
    ticks=[cal.rsp_ticks[a] for a in ids]
    original=sum(x.delay for x in part)
    issue=[x.delay for x in part if x.kind=="RSP_SUBMIT"]
    overhead=round(sum(issue)/len(issue)) if issue else 0
    pre=0;finish=0
    if kind=="attention":
        # W7 P1: asoft and akey/aval CPU work split across E_NH=8
        # heads. Unpack/softmax are CPU; resident data is per-head.
        work=_stage_cpu(part,{8,9,10})
        pre=max(0,original-work-part[0].delay)
        chunks=_chunks(work,ATTN_HEADS)
        durations=[round(v/ATTN_HEADS) for v in ticks]
        idsnew=[first_id+i for i in range(16)]
        ticksnew=[round(d*setup_multiplier) for d in (durations*8)]
        return PipelineSpec(kind,idsnew,pre,finish,chunks,overhead,ticksnew,original,ids)
    if kind=="ffn":
        # Keep normalization between gate and up as CPU-prep. Chunk
        # epilogue and SwiGLU work comes from S_EPI(4)+S_ACT(12).
        work=_stage_cpu(part,{4,12})
        pre=max(0,original-work-part[0].delay)
        chunks=_chunks(work,FFN_CHUNKS)
        idsnew=[first_id+i for i in range(14)]
        rsp=[round(v/FFN_CHUNKS*setup_multiplier) for v in ticks]
        ticksnew=[rsp[j] for i in range(FFN_CHUNKS) for j in (0,1)]
        return PipelineSpec(kind,idsnew,pre,finish,chunks,overhead,ticksnew,original,ids)
    raise ValueError(kind)

def make_overlap(cal:Calibration,setup_multiplier=1.0):
    if cal.case not in ("p5_steady","p5_sd8_hold_steady"):
        raise ValueError("only permitted pre-overlap calibrations")
    # x5v6_main.c source is compiled with E_F=1344, G5R2,
    # X5V6_OVERLAP; only streamed first-loop passes (RSP+CPU).
    seq=cal.program
    transformed=[];specs={};ticks=dict(cal.rsp_ticks)
    begin=None;count=0;nextarg=1_000_000
    def patch(part):
        nonlocal count,nextarg
        attn,ffn,ids=_window_for_pass(part)
        locations={attn[0]:("attention",attn,ids[:2]),
                   ffn[0]:("ffn",ffn,ids[2:])}
        skip=set()
        for b,(kind,(start,end),cmds) in locations.items():
            window=part[start:end+1]
            sp=_spec(kind,window,list(cmds),cal,nextarg,setup_multiplier)
            nextarg+=len(sp.ids)
            key=10000+count
            count+=1
            specs[key]=sp
            for new,argdur in zip(sp.ids,sp.rsp_ticks):ticks[new]=argdur
            # Stage-opening delay occurs before its stage starts, not
            # within that stage; retain it at the synthesized call.
            skip.update(range(start,end+1))
        # sorted insertion needed (attention before FFN)
        out=[]
        for i,x in enumerate(part):
            if i in locations:
                kind,(start,end),cmds=locations[i]
                key=10000+count-2 if kind=="attention" else 10000+count-1
                out.append(Instruction("OVL_"+kind.upper(),key,part[i].delay,
                          kind,len(out),"stage_cpu"))
            elif i not in skip:out.append(x)
        return out
    idx=0
    while idx<len(seq):
        x=seq[idx]
        if x.kind!="PASS_BEG":
            transformed.append(x);idx+=1;continue
        end=idx+1
        while end<len(seq) and seq[end].kind!="PASS_END":end+=1
        if end==len(seq):raise ValueError("unterminated pass")
        part=seq[idx:end+1]
        patched=patch(part)
        transformed.extend(patched)
        idx=end+1
    out=replace(cal,program=transformed,rsp_ticks=ticks)
    assert len(specs)==160,(len(specs),"80 passes * attention/ffn")
    return out,specs

def attach_model(cal,rate,setup_multiplier=1.0):
    from .freeze_pifast import scaled
    scaled_cal=scaled(cal,rate) if rate!=1 else cal
    # Splitting calibrated RSP ticks AFTER applying the PI rate changes
    # only cart transfer ticks, not CPU/RSP work.
    return make_overlap(scaled_cal,setup_multiplier)
