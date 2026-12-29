"""Build one read-only Image C transaction bound to the released host extent."""
import argparse
import json
import subprocess

import dependent as dep
from run import BASE, HERE, donor

BAND = "3fa4a83810c44d89cef73b3d54e7d0aaad56da1571ebe6facf8bee2fea76d01b"
dep.NAME = "tinybrain_staged_gate"
dep.BUILD = "/Volumes/NVM/T64-build/tinybrain-staged-gate-20261228"
dep.END = "TBLP,NO_CART,issued=0"
dep.LENGTH = 0


def extent(raw):
    r = json.loads(raw[raw.index("{"):])
    if (r["released"] is not True or r["zhash"] != BAND or r["bytes"] != 28672 or
            r["sector"] != 0 or len(r["runs"]) != 1):
        raise ValueError("expected released single-band receipt")
    lba,n = r["runs"][0]
    if type(lba) is not int or not 0 < lba <= 2**32-56 or n != 56:
        raise ValueError("invalid physical span")
    return lba


def guest(base, lba):
    words = json.loads(subprocess.check_output(
        ["fleet-ssh","-C","/mnt/d/t64/packed-v8-20261228","flux","python3","-B","-"],
        input=(HERE/"stage_oracle.py").read_bytes()))
    if len(words)!=64:
        raise ValueError("expected a full band")
    src = "#define TB_PK_N64_CHECK\n"+base.source(BASE/"check.c").split("static shape current;")[0]
    timing = (HERE/"timed.inc").read_text()
    src += timing[timing.index("static inline unsigned tbpt_count"):timing.index("static void finish_guest")]
    src += f"\n#define BAND_LBA {lba}u\n"
    src += "static const uint32_t reference_bits[64]={"+",".join(f"0x{int(w,16):08x}u" for w in words)+"};\n"
    return src+(HERE/"staged_gate.inc").read_text()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("build","ares","check"))
    args=p.parse_args()
    if args.action=="ares":
        dep.ares(donor())
    else:
        if args.action=="check":
            dep.BUILD+="-no-media"
            lba=0
        else:
            import sys
            lba=extent(sys.stdin.read())
        dep.fixture=lambda base,host:guest(base,lba)
        print("bound lba",lba,flush=True)
        dep.build(donor(),compute_only=True)
