"""Reconcile TBEL physical L1 E2 gate/up service on guarded Image C."""
import re

ARMS = (0,1,2,2,1,0)
BAND = "i j lba slot early head busy start ready post clean issue claim idle restored enter leave"
LIST = "i posted joined hints closed setup publish wait off settle close"
END = "TBEL,END,runs=6,words=6144,bad=0,drain=1,release=1"
NO_CART = "TBEL,NO_CART,issued=0"


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5]==","]
    if not physical and rows==[NO_CART]:
        return dict(terminal=NO_CART,issued=0)
    if (not physical or len(rows)!=113 or rows[:2]!=["TBEL,READY,aux=5442454c",
            "TBEL,START,aux=5442454c"] or rows[-1]!=END):
        raise ValueError("TBEL requires a fresh start and six complete physical runs")
    def row(n,kind,names):
        keys=names.split()
        m=re.fullmatch("TBEL,"+kind+"".join(f",{k}=([0-9]+)" for k in keys),rows[n])
        if not m or max(map(int,m.groups()))>=2**32:
            raise ValueError(f"TBEL invalid {kind} row at {n}")
        return dict(zip(keys,map(int,m.groups())))
    media=row(2,"MEDIA,build=tbel29","lba flags c1 init after setup finish total")
    if (media["lba"]!=16136448 or media["flags"]&7!=7 or media["c1"]!=media["after"]
            or not media["setup"] or not media["finish"]):
        raise ValueError("TBEL mapping or handback mismatch")
    runs=[]
    for i,arm in enumerate(ARMS):
        n=3+18*i
        r=row(n,"RUN","i arm setup drain wall checked bad")
        if (r["i"]!=i or r["arm"]!=arm or r["bad"] or
                not 0<r["setup"]<r["drain"]<r["wall"]<r["checked"]):
            raise ValueError("TBEL incomplete arm or output mismatch")
        m=row(n+1,"LIST",LIST)
        if m.pop("i")!=i or (not arm and any(m.values())):
            raise ValueError("TBEL unexpected list")
        if arm and ((m["posted"],m["joined"],m["hints"],m["closed"])!=(16,16,8,1)
                    or not min(m.values()) or m["settle"]<234375
                    or not m["off"]+m["settle"]<=m["close"]<=r["wall"]-r["drain"]):
            raise ValueError("TBEL descriptor count or paid close")
        bands=[]
        prefix=0
        for j in range(16):
            p=row(n+2+j,"BAND",BAND)
            d=(j&12)+2*(j&1)+((j>>1)&1)
            lba=16136448+(104226 if j&1 else 93324)+56*(j//2)
            if (p["i"]!=i or p["j"]!=j or p["lba"]!=lba or p["busy"]>1
                    or p["slot"]!=(j%2 if arm==2 else 0)
                    or p["early"]>int(arm==2 and j%4!=0)
                    or (arm==2 and j%4==2 and not p["early"])
                    or (not arm and p["head"])
                    or (arm and not max(prefix,d+1)<=p["head"]<=(j&12)+4)):
                raise ValueError("TBEL source, landing or released prefix mismatch")
            prefix=p["head"]
            times=[p[k] for k in BAND.split()[7:]]
            if not (times==sorted(times) and r["setup"]<=times[0]<times[-1]<=r["drain"]
                    and p["issue"]<p["idle"] and p["enter"]<p["leave"]):
                raise ValueError("TBEL clock order")
            if j:
                prev=bands[-1]
                if p["early"]:
                    if not (prev["restored"]<=p["start"] and p["issue"]<=prev["enter"]
                            and prev["leave"]<=p["claim"]):
                        raise ValueError("TBEL claimed overlap outside PI lease")
                elif p["start"]<prev["leave"]:
                    raise ValueError("TBEL early landing reuse")
            bands.append(p)
        if m["setup"]+m["publish"]+m["wait"]>sum(b["ready"]-b["start"] for b in bands):
            raise ValueError("TBEL list costs exceed readiness windows")
        r.update(bands=bands,service=m)
        runs.append(r)
    state=row(-2,"STATE","calls stages arms restores sectors boot aux")
    if (tuple(state.values())!=(96,96,96,96,5376,0x03071240,1) or
            media["total"]<media["setup"]+media["finish"]+sum(r["checked"] for r in runs)):
        raise ValueError("TBEL unmatched PI or elapsed service")
    return dict(media=media,state=state,runs=runs,hz=46875000,terminal=END)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
