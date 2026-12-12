"""Check data movement and required PI readbacks. No emulator time calibration."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from gen_cases import (ARENA, CPU, HOT_WORDS, PI, SP, TILE, build)

PROFILES = {"E3fix-ceea59df": 0x000f0305, "stock": 0x000f0405, "control": 0x010f0505}
SMOKE = (0, 1, 2, 3, 6, 26, 37, 44, 60)


CACHE_SMOKE = SMOKE + (61, 64, 93, 96, 125, 128, 156)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=12)
def checksum(words, cache=False):
    return sum((((0x9723e1a5 + (i % HOT_WORDS if cache else i)*0xa876d2b3) & 0xffffffff) ^ 0x5ac1f0a3)
               for i in range(words)) & 0xffffffff


def require(ok, note):
    if not ok:
        raise ValueError(note)


def check(lines, smoke=False, profile="E3fix-ceea59df"):
    rows = [l.strip().split(',') for l in lines if l.startswith("PANEL,")]
    require(len(rows)>1 and rows[1][0:2]==['PANEL','START'] and len(rows[1])==9, "start")
    version = rows[1][2]
    require(version in ('2', '3'), "unknown panel")
    cache = version=='3'
    tasks, asset = build(cache) if cache else build()
    smoke_ids = CACHE_SMOKE if cache else SMOKE
    n = len(tasks)
    expect = [(0, i) for i in smoke_ids] if smoke else [
        (t, (i+17*t) % n) for t in range(5)
        for i in (range(n-1, -1, -1) if t % 2 else range(n))]
    require(len(rows) == len(expect)+4, "extra or missing records")
    mmap, start, pre, *records, end = rows
    require(len(pre)==3 and pre[:2]==['PANEL','PRE'] and (int(pre[2],16)&3)==0, "preflight")
    require(mmap[:3] == ['PANEL','MAP','8388608'] and len(mmap) == 5, "arena")
    a = int(mmap[3], 16)
    require(0 < a <= ARENA[0] and ARENA[1] <= a + 0x610000 <= 0x800000, "bounds")
    require(int(mmap[4]) == len(asset), "payload")
    require(len(start)==9 and start[:5] == ['PANEL','START',version,profile,digest(asset)[:8]]
            and start[-3:]==[str(int(smoke)), str(n), '1'], "source or profile")
    cart = int(start[5],16)
    require(0x10000000 <= cart <= 0x14000000-len(asset) and cart % 8 == 0, "cart")
    require(end == ['PANEL','DONE',version,'1',str(len(records))], "completion")
    overlap = 0
    triples = 0
    pi_runs = 0
    boot = None
    for (trial, idx), parts in zip(expect, records, strict=True):
        require(parts[:2] == ['PANEL','R'] and len(parts)==24, "record shape")
        vals = [int(v,16 if j in (5,17,18,19,20,21,22) else 10) for j,v in enumerate(parts) if j>=2]
        (i,r,m,p,n,other,d,ep,es,ec,count,sp_bytes,words,sp_pi,cpu_both,
         crc,cpu_sum,before,phase,restored,status,ok) = vals
        info = tasks[idx]
        require((i,r,m,p,n,other) == (idx,trial,info["mask"],info["pi"],info["n"],info["other"]),
                f"case or order {idx}")
        require(ok==1 and 0<d<=46875000 and status & 13 == 1, "status or timeout")
        if boot is None:
            boot = before
        require(boot==before==restored and phase==PROFILES[profile], "profile")
        require(all(0<=t<=d and bool(t)==bool(m&bit) for t,bit in ((ep,PI),(es,SP),(ec,CPU))),
                "completion stamps")
        require(crc==(info['crc'] if m&PI else 0), "CRC")
        require(sp_bytes==(other if m&SP else 0) and count==(sp_bytes+TILE-1)//TILE, "SP tail")
        require((words,cpu_sum)==((other//4,checksum(other//4,cache)) if m&CPU else (0,0)), "CPU load")
        require(0<=sp_pi<=(count if m&PI else 0) and 0<=cpu_both<=(words+31)//32,
                "busy samples")
        if m&7==7:
            triples+=1
            overlap+=int(cpu_both!=0)
        else:
            require(cpu_both==0,"three-way busy in a control")
        if m&PI:
            pi_runs+=1
    return dict(**({'panel_version':3} if cache else {}), cases=len(records),profile=profile,smoke=smoke,asset_sha256=digest(asset),
                initial_pi=pre[2],pi_crc=pi_runs,three_way=triples,three_way_with_sample=overlap,
                boot=f'{boot:08x}',phase=f'{PROFILES[profile]:08x}',restored=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("log",type=Path)
    p.add_argument("--rom",required=True,type=Path)
    p.add_argument("--full",type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--profile",choices=PROFILES,default="E3fix-ceea59df")
    args=p.parse_args()
    lines=args.log.read_text().splitlines()
    result=check(lines,args.smoke,args.profile)
    rom=digest(args.rom.read_bytes())
    require([x for x in lines if x.startswith('ROM_SHA256=')]==['ROM_SHA256='+rom],"wrong ROM")
    result.update(rom=rom,log=digest(args.log.read_bytes()),evidence="EMU-functional")
    if args.full:
        other=digest(args.full.read_bytes())
        require(args.smoke and other!=rom,"separate full and smoke builds")
        result['full_crossbuild']=other
    print(json.dumps(result))


if __name__ == "__main__":
    main()
