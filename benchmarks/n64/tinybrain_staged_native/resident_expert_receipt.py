"""TBRX. Stream after same-pin TBRQ. Reconcile masks and actual I/O."""
import re
try:
    from tinybrain_staged_resident_attention_log import validate as attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    attention=run_path(str(Path(__file__).with_name("resident_attention_receipt.py")))["validate"]

HALF=(0,3,6,9,10,11)
FIELDS="fills hits bypass fill_bytes hit_bytes bypass_bytes".split()


def validate(lines, *, physical=True, prompt=23):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBRX,")]
    if not physical or not rows or not rows[0].startswith("TBRX,MEDIA,build=tbrx28,"):
        raise ValueError("TBRX missing physical media")
    base=[]
    phases=[]
    for j,row in enumerate(rows):
        if row.startswith("TBRX,EXP,"):
            i=len(phases)
            if not j or not rows[j-1].startswith(f"TBRX,QKV,i={i},"):
                raise ValueError("TBRX expert phase order")
            parts=row.split(",")
            if parts[2]!=f"i={i}" or [a.partition("=")[0] for a in parts[3:]]!=FIELDS:
                raise ValueError("TBRX EXP fields")
            x={k:int(a.split("=")[1]) for k,a in zip(FIELDS,parts[3:])}
            if min(x.values())<0 or max(x.values())>2**32-1:
                raise ValueError("TBRX invalid counters")
            x.update(pin=[],used=[])
            phases.append(x)
        elif row.startswith("TBRX,USED,"):
            i=len(phases)-1
            if i<1 or not rows[j-1].startswith(("TBRX,EXP,","TBRX,USED,")):
                raise ValueError("TBRX unbound layer mask")
            x=phases[i]
            l=len(x["pin"])
            m=re.fullmatch(rf"TBRX,USED,i={i},layer={l},pin=(\d+),used=(\d+)",row)
            if not m or l>=12:
                raise ValueError("TBRX layer order")
            pin,used=map(int,m.groups())
            if (max(pin,used)>=1<<24 or pin.bit_count()!=2+(l in HALF) or
                    used.bit_count() not in (range(4,25) if i==1 and l<11 else (4,)) or
                    (i==1 and pin&used!=pin) or
                    (i>1 and pin!=phases[1]["pin"][l])):
                raise ValueError("TBRX stale or unselected expert mask")
            x["pin"].append(pin)
            x["used"].append(used)
        else:
            base.append(row.replace("TBRX,","TBRQ,",1).replace("build=tbrx28,","build=tbrq28,"))
        if row.startswith("TBRX,OP,") and ",op=0," in row and (
            not phases or len(phases[-1]["used"])!=(12 if len(phases)>1 else 0)):
            raise ValueError("TBRX incomplete layer masks")
    result=attention(base, prompt=prompt, extra_hits=sum(x["hits"] for x in phases))
    for i,(p,x) in enumerate(zip(result["phases"],phases,strict=True)):
        expected=dict.fromkeys(FIELDS,0)
        d4=d6=0
        for layer,(pin,used) in enumerate(zip(x["pin"],x["used"],strict=True)):
            n=used.bit_count()
            matched=(pin&used).bit_count()
            if layer in HALF:
                d6+=12*n
            else:
                d4+=12*n
            size=784384 if layer in HALF else 686080
            expected["fills" if i==1 else "hits"]+=28*matched
            expected["fill_bytes" if i==1 else "hit_bytes"]+=size*matched
            expected["bypass"]+=28*(n-matched)
            expected["bypass_bytes"]+=size*(n-matched)
        if (any(x[k]!=v for k,v in expected.items()) or
                (d4,d6)!=(p["projection"]["d4"],p["projection"]["d6"]) or
                sum(x[k] for k in FIELDS[:3])!=28*p["mix"]["batches"]):
            raise ValueError("TBRX expert mask/traffic disagreement")
        p["resident_expert"]=x
        p["sd_bytes"]-=x["hit_bytes"]
        p["sd_calls"]-=x["hits"]
    result["media"]["build"]="tbrx28"
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
