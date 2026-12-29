"""Reconcile TBEL service and TBW8 ring reuse on guarded Image C."""
import re

ARMS = (0,1,2,2,1,0)
BAND = "i j lba slot early head busy start ready post clean issue claim idle restored enter leave"
LIST = "i posted joined hints closed setup publish wait off settle close"
END = "TBEL,END,runs=6,words=6144,bad=0,drain=1,release=1"
NO_CART = "TBEL,NO_CART,issued=0"
WRAP_END = "TBW8,END,runs=2,words=10240,bad=0,drain=1,release=1"
ROLL_END = "TBW4,END,runs=2,words=10240,bad=0,drain=1,release=1"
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


def _roll(record, i, j, head, bands):
    # Four initially published, then one per joined PI. Last three
    # descriptors share the final publication's witness.
    tail = min(80,j+4)
    before = record["before"]
    prior = bands[-1]["head"] if bands else 0
    if not j:
        if before != 0x80000000:
            raise ValueError("TBW4 initial ON mismatch")
    elif j <= 76:
        prefix = prior+(((before >> 16)-prior)&63)
        if (not max(prior,j)<=prefix<=min(tail-1,head) or
                before & ~0x0f008000 != 0x80000000 | ((prefix&63)<<16) | ((tail-1)&63)):
            raise ValueError("TBW4 rolling TAIL evidence mismatch")
    elif before != bands[76]["ring"]["before"]:
        raise ValueError("TBW4 extra publication")
    cart = (0x11000800 if j&1 else 0x12000800) + ((j>>1)&1)*28672
    if (tuple(record[k] for k in ("i","j","seq","slot","post","cart")) != (i,j,j,j&63,tail&63,cart)
            or (record["raw"] & ~0x0f008000) != 0x80000000 | ((head&63)<<16) | (tail&63)
            or (j==79 and record["raw"] != 0x80100010)):
        raise ValueError("TBW4 descriptor or status mismatch")


def validate(lines, *, physical=True, wrap=False, roll=False):
    if roll and wrap:
        raise ValueError("ambiguous ring mode")
    tag, aux, build, arms, jobs, end = (
        ("TBW4", "54425734", "tbw429", (2, 2), 80, ROLL_END) if roll else
        ("TBW8", "54425738", "tbw829", (2, 2), 80, WRAP_END) if wrap else
        ("TBEL", "5442454c", "tbel29", ARMS, 16, END))
    stride = 2 + jobs * (2 if wrap or roll else 1)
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
        hints=40*i if wrap or roll else 8
        if arm and ((m["posted"],m["joined"],m["hints"],m["closed"])!=(jobs,jobs,hints,1)
                    or not all(v for k,v in m.items() if k!="hints") or m["settle"]<234375
                    or not m["off"]+m["settle"]<=m["close"]<=r["wall"]-r["drain"]):
            raise ValueError(f"{tag} descriptor count or paid close")
        bands=[]
        prefix=0
        for j in range(jobs):
            pos=n+2+(2*j+1 if wrap or roll else j)
            p=row(pos,"BAND",BAND)
            d=(j&~3)+2*(j&1)+((j>>1)&1)
            packet=(j%16)^(4 if j>=64 else 0)
            lba=16136448+(104226 if j&1 else 93324)+56*(packet//2)
            limit=(j&~3)+4
            if roll:
                d,limit=j,min(j+4,jobs)
                packet ^= 8*i
                lba=16136448+(104226 if packet&2 else 93324)+56*((packet//4)*2+(packet&1))
                p["ring"]=row(pos-1,"ROLL","i j seq slot raw before post cart")
                _roll(p["ring"],i,j,p["head"],bands)
            if wrap:
                p["ring"]=row(pos-1,"RING",RING)
                _ring(p["ring"],i,j,d,p["head"])
            if (p["i"]!=i or p["j"]!=j or p["lba"]!=lba or p["busy"]>1
                    or p["slot"]!=(j%2 if arm==2 else 0)
                    or p["early"]>int(arm==2 and (j>0 if roll else j%4!=0))
                    or (not roll and arm==2 and j%4==2 and not p["early"])
                    or (not arm and p["head"])
                    or (arm and not max(prefix,d+1)<=p["head"]<=limit)):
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
        windows=sum(b["ready"]-b["start"] for b in bands)
        if roll:
            windows+=sum(bands[k+1]["start"]-bands[k]["restored"] for k in range(76))
            r["busy_refills"]=sum(bool(b["ring"]["before"]&0x8000) for b in bands[1:77])
            r["pending_refills"]=sum((b["ring"]["before"]>>16)&63 != (b["j"]+3)&63
                                     for b in bands[1:77])
        if m["setup"]+m["publish"]+m["wait"]>windows:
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
