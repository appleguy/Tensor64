"""Validate V6QO receipt, reusing V6QT's native cuts and lifetime checks."""
import argparse
import json
from pathlib import Path

from emit import ARMS, HERE, TRAIN_PIN, once, pinned


def parser():
    donor = HERE.parent / "v6_qkv_train"
    src = pinned("check_receipt.py",donor,TRAIN_PIN)
    src = src[:src.index('if __name__=="__main__":')]
    src = src.replace('V6QT,','V6QO,').replace('v6qt28','v6qo28')
    src = once(src,'ARMS = "lttltlltlt"',f"ARMS = {ARMS!r}")
    src = once(src,'    cases = []',"""    lease = read("LEASE",land_lines=14872,scratch_lines=1536)
    lease_start = n(lease,"start")
    land = (n(lease,"land_end")-lease_start)&0xffffffff
    scratch = (n(lease,"scratch_end")-lease_start)&0xffffffff
    order(0,land,scratch)
    read("PREFLIGHT",raw_words=384,raw_bad=0,guard_bad=0,ok=1)
    cases = []""")
    src = once(src,'        case=read("CASE",',"""        pre=read("PRE",id=i,seed=1 if i>=8 else i//4,q_lines=48,
                 v_lines=3264 if arm=="f" else 512)
        v0 = n(pre,"v_lo")
        v_hi,q_lo,q_hi,pi_lo,pi_hi = ((n(pre,k)-v0)&0xffffffff
                                      for k in ("v_hi","q_lo","q_hi","pi_lo","pi_hi"))
        order(0,v_hi,q_lo,q_hi,pi_lo,pi_hi)
        if (n(pre,"q_status")|n(pre,"v_status"))&4:
            raise ValueError("prelanding PI error")
        case=read("CASE",""")
    src = once(src,'v_mask="0xf",o_ready=1)',"""v_mask="0xf",o_ready=1,out_ready=1,
                  weight_lines=10560 if arm=="f" else 0)""")
    src = once(src,'        end=at(case,"end")',"""        if ((origin-v0)&0xffffffff)<pi_hi:
            raise ValueError("CASE opened before prelanding settled")
        end=at(case,"end")""")
    src = once(src,"enumerate(expected(arm))","enumerate(expected('t'))")
    old = src.index('        read("CHECK",')
    src = src[:old] + """
        read("CHECK",id=i,raw_bad=0,qk_bad=0,v_bad=0,bytes_bad=0,guard_bad=0,
             dmem_bad=0,o_meta_bad=0,ok=1)
        item=dict(id=i,arm=arm,diag=i>=8,total=end,seed=n(pre,"seed"),
                  q_maintenance=q_hi-q_lo,v_maintenance=v_hi,
                  pre_pi=pi_hi-pi_lo,weight_lines=n(case,"weight_lines"))
        if diagnostics:
            item.update(v_work=values,qk_work=[hi-lo for lo,hi in qk.values()],pi=diagnostics)
        cases.append(item)
    read("END",mode=mode,cases=10,errors=0,restored=1)
    if next(rows,None):
        raise ValueError("extra receipt rows")
    metrics=("total","q_maintenance","v_maintenance","pre_pi")
    pairs=[]
    for a,b in zip(cases[:8:2],cases[1:8:2]):
        full,reduced=(a,b) if a["arm"]=="f" else (b,a)
        pairs.append({key:reduced[key]-full[key] for key in metrics})
    return dict(mode=mode,rows=134,land_claim=land,scratch_claim=scratch-land,
                cases=cases,paired_reduced_minus_full=pairs)
"""
    namespace={}
    exec(compile(src,str(donor / "check_receipt.py"),"exec"),namespace)
    return namespace["parse"]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--mode",default="fallback",choices=("fallback","image_c"))
    args=cli.parse_args()
    print(json.dumps(parser()(args.receipt.read_text(errors="replace").splitlines(),args.mode),indent=2))
