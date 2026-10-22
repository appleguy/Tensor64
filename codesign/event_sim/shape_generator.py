"""Shape-general structural generator from ROM group/loop/layer program rules.

Calibration source: CDB3 real g5l2 p5_steady/p5_sd8_hold_steady only.
Reference program supplies *operation microcode templates and durations*,
never timestamps or a trace of an unbuilt shape. Shapes change loop/passes,
fence load IDs and the per-RSP-kind sequential command IDs.
"""
from __future__ import annotations
from dataclasses import replace
from collections import defaultdict
from pathlib import Path
from .calibration import Instruction,Calibration
from .resim import ResimError

PREFIX_STEP=124  # 128-token guest, four measured tokens starting at model position 124

def _parts(program):
    tokens=[i for i,x in enumerate(program) if x.kind=="TOKEN_BEG"]
    if len(tokens)!=4:raise ResimError("template must contain four steady tokens")
    result=[]
    for token,start in enumerate(tokens):
        stop=tokens[token+1] if token<3 else len(program)
        rec=program[start:stop]
        began=[i for i,x in enumerate(rec) if x.kind=="PASS_BEG"]
        ended=[i for i,x in enumerate(rec) if x.kind=="PASS_END"]
        if len(began)!=20 or len(ended)!=20:raise ResimError("g5l2 calibration program should have 20 passes/token")
        prefix=rec[:began[0]]
        bodies=[rec[a:b+1] for a,b in zip(began,ended)]
        bridges=[rec[b+1:a] for b,a in zip(ended[:-1],began[1:])]
        tail=rec[ended[-1]+1:]
        result.append((prefix,bodies,bridges,tail))
    return result

def generate(calibration:Calibration,groups:int,loops:int):
    if not (1<=groups<=6 and 1<=loops<=4):
        raise ResimError("shape outside template-calibrated range G<=6 and R<=4")
    if len(calibration.program)==0:raise ResimError("no calibration program")
    if groups==5 and loops==2:
        # Generate from templates too; this conditional is NOT a fast path.
        pass
    original=_parts(calibration.program)
    new=[]
    rsp_times={}
    rsp_id={0:0,1:0,2:0,3:0}
    rsp_active={}  # template old arg -> generated replacement, cleared after wait end
    fallback=[]
    for token,(prefix,bodies,bridges,tail) in enumerate(original):
        # Pass templates in g5l2, with r>=2 taking r=1 body (non-first pass).
        passages=[(g,r,l) for g in range(groups) for r in range(loops) for l in range(2)]
        seq=list(prefix)
        for pos,(g,r,l) in enumerate(passages):
            # For G6, source emits five generic middle groups and one
            # token-final group. The g5l2 reference's group 4 is
            # token-final, group 3 is generic. This is structural
            # extrapolation from the unchanged group-loop source rules.
            template_group=(4 if g==groups-1 and groups>=5 else min(g,3))
            template_idx=template_group*4+min(r,1)*2+l
            # First-loop pass: same source code and op kinds, 2nd & subsequent
            # loop never reloads weights / key,val GEMV branch r==0.
            seq+=bodies[template_idx]
            if pos+1<len(passages):
                ng,nr,nl=passages[pos+1]
                if nr==0 and nl==0 and ng>g:
                    bi=g*4+3  # source group transition
                elif nl==1 and nr==0:
                    bi=g*4     # between first two layers of first loop
                elif nl==0:
                    bi=g*4+1   # previous loop last -> next loop first
                else:
                    bi=g*4+2   # within subsequent loop
                # The middle-group bridge is identical to group 3,
                # whereas group 4 in the g5l2 reference is last.
                if groups>=6 and bi>=16:
                    bi=(16 if g==groups-1 else 12)+(bi%4)
                seq+=bridges[bi]
        seq+=tail
        for x in seq:
            new.append(replace(x,ordinal=len(new)))
    # Rebase pass-local indices; fence IDs map by encounter order (first-use
    # of a new load) and each RSP kind has independent monotonically-growing id.
    out=[]
    current_token=-1
    passno=0
    fence_seen=0
    rsp_old_to_new={}
    rsp_counter={0:0,1:0,2:0,3:0}
    for x in new:
        k,a,detail=x.kind,x.arg,x.detail
        if k=="TOKEN_BEG":
            current_token+=1;passno=0;fence_seen=0
        elif k=="PASS_BEG":
            a=passno
        elif k=="PASS_END":
            a=passno;passno+=1
        elif k in ("FENCE_BEG","FENCE_END"):
            a=(PREFIX_STEP+current_token)*2*groups+fence_seen
            if k=="FENCE_END":fence_seen+=1
        elif k=="RSP_SUBMIT":
            orig=a
            kind=orig>>12
            if kind not in rsp_counter:raise ResimError("unknown RSP kind")
            a=(kind<<12)|rsp_counter[kind]
            rsp_counter[kind]+=1
            rsp_old_to_new[orig]=a
            if orig not in calibration.rsp_ticks:raise ResimError(f"RSP reference duration missing: {orig}")
            rsp_times[a]=calibration.rsp_ticks[orig]
            detail=f"{['gemv','key','val','engram'][kind]}#{a&4095}"
        elif k in ("RSP_WAIT_BEG","RSP_WAIT_END"):
            if a not in rsp_old_to_new:
                raise ResimError(f"RSP wait without submit: {a}")
            a=rsp_old_to_new[a]
        out.append(replace(x,arg=a,detail=detail,ordinal=len(out)))
    if sum(z.kind=="FENCE_BEG" for z in out)!=4*2*groups:
        raise ResimError("shape fences not equal token loads")
    if sum(z.kind=="PASS_BEG" for z in out)!=4*2*groups*loops:
        raise ResimError("shape passes count wrong")
    # Transfer extra G6 load geometry by same layer index: expert
    # record sizes and DMA strobe count have no group-index dependence.
    pi_ticks=dict(calibration.pi_ticks)
    if groups==6:
        pi_ticks[10]=pi_ticks[8]
        pi_ticks[11]=pi_ticks[9]
    c=replace(calibration,program=out,rsp_ticks=rsp_times,pi_ticks=pi_ticks)
    return c

def signature(program):
    """Program op-for-op signature includes all source event types and args."""
    return [(x.kind,x.arg,x.detail) for x in program]

def expected_pi_loads(groups, tokens=4):
    """In-window PI issue order; k0, k1 ready and k2 already in-flight at TOKEN_BEG."""
    start=PREFIX_STEP*2*groups
    return list(range(start+3,start+tokens*2*groups))
