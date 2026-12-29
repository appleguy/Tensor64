"""Reconcile TBEL service and TBW8 ring reuse on guarded Image C."""
import re

ARMS = (0,1,2,2,1,0)
BAND = "i j lba slot early head busy start ready post clean issue claim idle restored enter leave"
LIST = "i posted joined hints closed setup publish wait off settle close"
END = "TBEL,END,runs=6,words=6144,bad=0,drain=1,release=1"
NO_CART = "TBEL,NO_CART,issued=0"
WRAP_END = "TBW8,END,runs=2,words=10240,bad=0,drain=1,release=1"
RING = "i j seq slot raw drained post"


def _ring(ring, i, j, d, head):
    # Each publication follows the prior quartet's final fold and an exact
    # drained read. HEAD is absolute in BAND but six bits in the status word.
    start = (j & ~3) & 63
    drained = 0x80000000 | (start << 16) | start
    tail = (start + 4) & 63
    raw = ring["raw"]
    if ((ring["i"], ring["j"], ring["seq"], ring["slot"]) != (i, j, d, d & 63)
            or ring["drained"] != drained or ring["post"] != tail
            or (raw & 0xf0ff7fff) != (0x80000000 | ((head & 63) << 16) | tail)
            or (j % 4 == 3 and raw != (0x80000000 | (tail << 16) | tail))):
        raise ValueError("TBW8 descriptor, raw status or quartet handback mismatch")


def validate(lines, *, physical=True, wrap=False):
    tag, aux, build, arms, jobs, end = (
        ("TBW8", "54425738", "tbw829", (2, 2), 80, WRAP_END) if wrap else
        ("TBEL", "5442454c", "tbel29", ARMS, 16, END))
    stride = 2 + jobs * (2 if wrap else 1)
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5]==","]
    if not physical and rows==[f"{tag},NO_CART,issued=0"]:
        return dict(terminal=rows[0],issued=0)
    if (not physical or len(rows)!=5+stride*len(arms) or rows[:2]!=[
            f"{tag},READY,aux={aux}",f"{tag},START,aux={aux}"] or rows[-1]!=end):
        raise ValueError(f"{tag} requires a fresh start and complete physical runs")
    def row(n,kind,names):
        keys=names.split()
        m=re.fullmatch(tag+","+kind+"".join(f",{k}=([0-9]+)" for k in keys),rows[n])
        if not m or max(map(int,m.groups()))>=2**32:
            raise ValueError(f"{tag} invalid {kind} row at {n}")
        return dict(zip(keys,map(int,m.groups())))
    media=row(2,"MEDIA,build="+build,"lba flags c1 init after setup finish total")
    if (media["lba"]!=16136448 or media["flags"]&7!=7 or media["c1"]!=media["after"]
            or not media["setup"] or not media["finish"]):
        raise ValueError(f"{tag} mapping or handback mismatch")
    runs=[]
    for i,arm in enumerate(arms):
        n=3+stride*i
        r=row(n,"RUN","i arm setup drain wall checked bad")
        if (r["i"]!=i or r["arm"]!=arm or r["bad"] or
                not 0<r["setup"]<r["drain"]<r["wall"]<r["checked"]):
            raise ValueError(f"{tag} incomplete arm or output mismatch")
        m=row(n+1,"LIST",LIST)
        if m.pop("i")!=i or (not arm and any(m.values())):
            raise ValueError(f"{tag} unexpected list")
        hints=40*i if wrap else 8
        if arm and ((m["posted"],m["joined"],m["hints"],m["closed"])!=(jobs,jobs,hints,1)
                    or not all(v for k,v in m.items() if k!="hints") or m["settle"]<234375
                    or not m["off"]+m["settle"]<=m["close"]<=r["wall"]-r["drain"]):
            raise ValueError(f"{tag} descriptor count or paid close")
        bands=[]
        prefix=0
        for j in range(jobs):
            pos=n+2+(2*j+1 if wrap else j)
            p=row(pos,"BAND",BAND)
            d=(j&~3)+2*(j&1)+((j>>1)&1)
            packet=(j%16)^(4 if j>=64 else 0)
            lba=16136448+(104226 if j&1 else 93324)+56*(packet//2)
            if wrap:
                p["ring"]=row(pos-1,"RING",RING)
                _ring(p["ring"],i,j,d,p["head"])
            if (p["i"]!=i or p["j"]!=j or p["lba"]!=lba or p["busy"]>1
                    or p["slot"]!=(j%2 if arm==2 else 0)
                    or p["early"]>int(arm==2 and j%4!=0)
                    or (arm==2 and j%4==2 and not p["early"])
                    or (not arm and p["head"])
                    or (arm and not max(prefix,d+1)<=p["head"]<=(j&~3)+4)):
                raise ValueError(f"{tag} source, landing or released prefix mismatch")
            prefix=p["head"]
            times=[p[k] for k in BAND.split()[7:]]
            if not (times==sorted(times) and r["setup"]<=times[0]<times[-1]<=r["drain"]
                    and p["issue"]<p["idle"] and p["enter"]<p["leave"]):
                raise ValueError(f"{tag} clock order")
            if j:
                prev=bands[-1]
                if p["early"]:
                    if not (prev["restored"]<=p["start"] and p["issue"]<=prev["enter"]
                            and prev["leave"]<=p["claim"]):
                        raise ValueError(f"{tag} claimed overlap outside PI lease")
                elif p["start"]<prev["leave"]:
                    raise ValueError(f"{tag} early landing reuse")
            bands.append(p)
        if m["setup"]+m["publish"]+m["wait"]>sum(b["ready"]-b["start"] for b in bands):
            raise ValueError(f"{tag} list costs exceed readiness windows")
        r.update(bands=bands,service=m)
        runs.append(r)
    state=row(-2,"STATE","calls stages arms restores sectors boot aux")
    count=jobs*len(arms)
    if (tuple(state.values())!=(count,count,count,count,56*count,0x03071240,1) or
            media["total"]<media["setup"]+media["finish"]+sum(r["checked"] for r in runs)):
        raise ValueError(f"{tag} unmatched PI or elapsed service")
    return dict(media=media,state=state,runs=runs,hz=46875000,terminal=end)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
