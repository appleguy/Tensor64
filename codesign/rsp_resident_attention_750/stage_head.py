#!/usr/bin/env python3
"""Stage only-on RSP single-command attention overlay, without touching the base."""
from __future__ import annotations
from pathlib import Path
import math
import re
import sys

LANE=Path(__file__).resolve().parent
ROOT=LANE.parents[1]
SOURCE=ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S"
BODY=LANE/"rsp_head_body.S.inc"

def stage(out:Path) -> None:
    source=SOURCE.read_text()
    def once(anchor,rep):
        nonlocal source
        assert source.count(anchor)==1,(anchor,source.count(anchor))
        source=source.replace(anchor,rep,1)
    once(" RSPQ_DefineCommand ValueDot_Run,16\n",
         " RSPQ_DefineCommand ValueDot_Run,16\n RSPQ_DefineCommand Softmax_Run,16\n RSPQ_DefineCommand Head_Run,16\n")
    lut=[min(32767,int(math.floor(math.exp(-i/16)*32767+0.5))) for i in range(257)]
    rows=[" .half "+",".join(str(x) for x in lut[i:i+12])
          for i in range(0,len(lut),12)]
    extra="\n".join([" .align 4", "KV_HEAD_DESC: .ds.b 64",
         "KV_HEAD_RA: .word 0", "KV_HEAD_HELPRA: .word 0",
         "KV_HEAD_EXP:", *rows])+"\n"
    once(".text\nKeyDot_Run:",extra+".text\n"+
         BODY.read_text()+"\nKeyDot_Run:")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(source)

if __name__=="__main__":
    stage(Path(sys.argv[1]))
