"""Check one HVS fallback receipt and the linked Mac Pro image in place."""
import argparse
import inspect
import json
from pathlib import Path
import re
import subprocess
from offline import MAC, PIN, ROM
from generate import checked

CONTROL = "e20c1ce08df73407ffe0f62abbc2189d6cffbf6d1b18d9c2715d7510bd8e6f06"
MASK = (1 << 32) - 1
ORDER = "prtptrtrprpt"


def require(ok, evidence):
    if not ok:
        raise ValueError(evidence)


def link():
    obj = Path("obj")
    control = Path("../haidass-vocab-pipeline-boot-audit-20261228")
    old = control / "haidass_vocab_pipeline.z64"
    for file, pin in ((old, CONTROL), (Path(ROM), PIN)):
        require(subprocess.check_output(["zhash", str(file)], text=True).split()[0] == pin, file.name)
    image = Path(ROM).read_bytes()
    start = 561760
    end = start + 66048*10
    require(len(image)==1228800 and image[start:end]==old.read_bytes()[start:end], "HVP payload")
    require(image.find(b"".join(payload()))==528384, "carrier oracle")
    sym = {w[-1]: int(w[0],16) for ln in (obj/"cpu.nm").read_text().splitlines()
           if len(w:=ln.split())>=3 and re.fullmatch("[a-f0-9]{8}",w[0])
           and (w[-2] in ("t","T") or w[-1].startswith(("rsp_gemv_w8_","__bss_end")))}
    names = ("main","submit","finish","join_w","pump","issue","observe","ready","__bss_end")
    proof = dict(rom_bytes=len(image),payload=[start,end],symbols={n:hex(sym[n]) for n in names})
    require(sym["__bss_end"]<0x80060000, "memory budget")
    for section in ("text","data"):
        blob = (obj/("w8."+section)).read_bytes()
        original = (control/"obj"/("w8."+section)).read_bytes()
        key = "rsp_gemv_w8_"+section
        lo,hi = sym[key+"_start"],sym[key+"_end"]
        require(len(blob)==hi-lo<=4096 and image.count(blob)==1, key)
        if section=="text":
            require(len(original)==976 and blob.startswith(original), "original command changed")
            proof["control_prefix"] = len(original)
        else:
            require(blob[0x200:0x204]==bytes.fromhex("02200abf"), "state range")
            require(blob[0x210:0x216]==bytes.fromhex("10a210f410f6"), "dispatch")
            require(len(blob)==0x220+0xac0 and len(original)==len(blob)-512, "state growth")
        proof[section]=dict(bytes=len(blob),free=4096-len(blob),rom=image.index(blob),
                            start=hex(lo),end=hex(hi))
    cpu = (obj/"cpu-full.lst").read_text()
    counters = {}
    for name in names[:-1]:
        section = cpu.split("<"+name+">:\n",1)[1].split("\n\n",1)[0].splitlines()
        counters[name] = 0
        for i,line in enumerate(section):
            if "mfc0" in line and "c0_count" in line:
                require(all(section[i+j].rstrip().endswith("nop") for j in range(1,5)), name)
                counters[name] += 1
        if name == "pump":
            require(all(any("<"+callee+">" in s for s in section)
                        for callee in ("issue","observe")), "PI service calls")
        else:
            require(counters[name]>0, "no Count in "+name)
    proof["four_nops"]=counters
    return proof


def verify_receipt(text, frozen):
    lines = [line for line in text.splitlines() if line.startswith("HVS,")]
    rows = iter(lines)
    proof = {}
    def accept(tag, **fields):
        parts = next(rows).split(",")
        data = dict(p.split("=",1) for p in parts[2:])
        require(parts[1]==tag and len(data)==len(parts)-2, tag)
        for key,value in fields.items():
            require((int(data[key],0) if type(value) is int else data[key])==value, tag+" "+key)
        return data
    boot = accept("IMAGE",mode="fallback",ok=1,fast_raw=0,trace_raw=0,tuned=0xf0028)["boot"]
    accept("BOOT",build="hvs28r1",memory=8388608,schema=1,cases=12)
    accept("PLAN",arms=ORDER,bands=9,ready=10,rows=128,k=512,band=66048,cart_delta=38666240)
    pieces = []
    require(frozen[0]==[39228000,7284912,0], "preload")
    for band,(cart,dest,release) in enumerate(frozen[1:10],1):
        cart -= 38666240
        offset = 0
        while offset<66048:
            size = min(66048-offset,131072-(cart+offset)%131072)
            accept("CUT",piece=len(pieces),band=band,cart=cart+offset,dest=dest+offset,bytes=size)
            pieces.append((band,release))
            offset += size
    require(len(pieces)==14, "cut count")
    passed = dict(raw_bad=0,score_bad=0,band_bad=0,act_bad=0,guard_bad=0,winner=1138,ok=1)
    for i,arm in enumerate(ORDER):
        profile = accept("PROFILE",id=i,mode="fallback",boot=boot,restored=boot,data=boot,
                         fast_on=0,fast_end=0,fast_off=0,ok=1)
        row = accept("CASE",id=i,arm=arm,warmup=int(i<3))
        origin = int(row["wall0"])
        wall = int(row["wall"])
        require(0<wall<=int(profile["window"]) and (int(row["wall1"])-origin)&MASK==wall,"wall")
        def stamps(r,keys):
            fields = [(int(r[k])-origin)&MASK for k in keys.split()]
            require(fields==sorted(fields) and fields[-1]<=wall, keys)
            return fields
        pi = []
        for j in range(14):
            w = accept("PI",id=i,piece=j)
            begin,_,issued,idle = stamps(w,"begin len0 len1 idle")
            require(not (int(w["first"],0)&4 or int(w["last"],0)&7),"PI status")
            if int(w["busy_lo"]):
                require(issued<=(int(w["busy_lo"])-origin)&MASK<=idle,"PI observation")
            require(not pi or pi[-1][1]<=begin,"PI double issue")
            pi.append((begin,idle))
        bands = []
        for j in range(9):
            b = accept("BAND",id=i,band=j)
            bands.append(stamps(b,"ready0 ready1 submit queued flush wait done inv f0 f1"))
            if j:
                prev,cur = bands[-2:]
                require(prev[7]<=cur[0] and cur[4]<=prev[8]<=prev[9]<=cur[5],"nested F")
        tail = stamps(accept("TAIL",id=i),"ready0 ready1")
        require(bands[-1][9]<=tail[0] and pi[-1][1]<=tail[1],"final handoff")
        for j,((band,retired),(begin,idle)) in enumerate(zip(pieces,pi)):
            if retired:
                require(bands[retired-1][9]<=begin,"scale overwritten")
            if not j or pieces[j-1][0]!=band:
                require(bands[band-1][1]<=begin<=bands[band-1][2],"initial issue")
            require(idle<=(bands[band][1] if band<9 else tail[1]),"read sampled early")
        accept("CHECK",id=i,dots=0 if arm=="t" else 4096,sums=256 if arm=="t" else 0,
               scores=256,**passed)
    for arm in "prt":
        r = accept("AUDIT_RESTORE",arm=arm,mode="boot",tuple=boot,armed=0,fast=0,trace=0,ok=1)
        require(not ((int(r["pi_before"],0)|int(r["pi_after"],0))&15),"boot PI")
        require(r["pi_irq_before"]==r["pi_irq_after"] in ("0","1"),"IRQ")
        accept("AUDIT",arm=arm,bands=9,dots=0 if arm=="t" else 18432,
               sums=1152 if arm=="t" else 0,scores=1152,**passed)
    accept("EDGE",raw=2048,sums=128,scores=128,tie=0,raw_bad=0,sum_bad=0,score_bad=0,guard_bad=0,ok=1)
    accept("END",mode="fallback",cases=12,errors=0,restored=1)
    require(next(rows,None) is None,"extra records")
    proof.update(lines=len(lines),max_chars=max(map(len,lines)),cases=len(ORDER),order=ORDER,
                 PI_per_case=len(pieces),audits=3,checked_raw=8*4096+2*18432+2048,
                 checked_sums=4*256+1152+128,checked_scores=12*256+3*1152+128,winner=1138)
    return proof


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("held",type=Path)
    args = cli.parse_args()
    plan = json.loads(args.held.read_text())["plans"]["held"]["bands"]
    records = verify_receipt(args.receipt.read_text(),plan)
    carrier = checked("carrier.py").partition('if __name__ == "__main__"')[0]
    script = ("import re,json,subprocess\nfrom pathlib import Path\n" + carrier +
              f"\nCONTROL={CONTROL!r}\nROM={ROM!r}\nPIN={PIN!r}\n" +
              inspect.getsource(require) + "\n" + inspect.getsource(link) + "\nprint(json.dumps(link()))")
    result = subprocess.check_output(["fleet-ssh","-C",MAC,"mac.local","python3 -B -"],
                                     input=script.encode())
    print(json.dumps(dict(pin=PIN,link=json.loads(result),receipt=records),indent=2))


if __name__=="__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
