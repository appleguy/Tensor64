"""Validate the V6QL geometry plus every new raw-worker lifetime."""
import argparse
import json
from pathlib import Path

from emit import ARM_ORDER, layer, once, pinned_layer


def base_checker():
    src=pinned_layer("check_receipt.py")
    src=once(src,"from emit import RELOC, TRAIN, cuts, pinned","")
    src=once(src,'ARMS="frrfrffrfr"',f'ARMS="{ARM_ORDER}"')
    src=src.replace("V6QL,","V6QC,").replace("v6ql28","v6qc28")
    scope={name:getattr(layer,name) for name in ("RELOC","TRAIN","cuts","pinned")}
    scope["__name__"]="matched_receipt"
    exec(src,scope)
    return scope["parse"]


def fields(line):
    return {key:int(value,0) for key,value in
            (item.split("=",1) for item in line.strip().split(",")[2:])}


def validate(lines,mode):
    extra=("V6QC,UCODE,","V6QC,ASYNC,")
    ucode,=map(fields,(line for line in lines if line.startswith(extra[0])))
    if not (512<ucode["bytes"]<=4096 and not ucode["bytes"]%8):
        raise ValueError("IMEM footprint")
    parsed=base_checker()([line for line in lines if not line.startswith(extra)],mode)
    diagnosis=parsed["cases"][9]
    pi=diagnosis["pi"]
    case,=(line for line in lines if line.startswith("V6QC,CASE,id=9,"))
    start=int(next(item[6:] for item in case.split(",") if item.startswith("start=")))
    rows=list(map(fields,(line for line in lines if line.startswith(extra[1]))))
    if [(row["id"],row["band"]) for row in rows]!=[(9,b) for b in range(16)]:
        raise ValueError("missing or duplicate raw job")
    # A cut is fully ready only after its last piece closes in ordered receipt.
    last={p["band"]:j for j,p in enumerate(pi[:24])}
    total=0
    concurrent_pi=0
    for row in rows:
        b=row["band"]
        seg=0 if b==0 else last[b]+1
        incoming=pi[seg]
        same_slot=incoming["slot"]==0
        if (row["seg"],row["head_groups"])!=(seg,2 if same_slot else 8):
            raise ValueError("wrong V segment or same-slot fence")
        stamps=[(row[key]-start)&0xffffffff for key in
                ("start","kick","work_lo","work_hi","join","done","reduce_end")]
        previous=0 if b==0 else pi[last[b]]["clear"]
        opened,kick,v0,v1,join,done,reduced=stamps
        if not previous<=opened<=kick<=v0<=v1<=join<=done<=reduced<=diagnosis["qkv"]:
            raise ValueError("worker chronology or use before publication")
        if reduced!=diagnosis["retired"][b]:
            raise ValueError("raw live after Q/K retirement")
        if same_slot:
            if reduced>incoming["lo"]:
                raise ValueError("overwrite while dot or scale reader holds the lease")
            total+=1
        elif not incoming["len"]<=opened<=reduced<=incoming["join"]:
            raise ValueError("disjoint PI was issued late or joined prematurely")
        else:
            concurrent_pi+=1
        # A busy sample is censored: done is the first endpoint after
        # waiting, not a precise hardware halt timestamp.
        row.update(zip(("start","kick","work_lo","work_hi","join","done","reduce_end"),stamps))
    return dict(parsed,rows=len([line for line in lines if line.startswith("V6QC,")]),
                ucode=ucode,async_jobs=rows,same_slot=total,disjoint_pi=concurrent_pi)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--mode",choices=("fallback","image_c"),default="fallback")
    args=cli.parse_args()
    lines=args.receipt.read_text(errors="replace").splitlines()
    print(json.dumps(validate(lines,args.mode),indent=2))
