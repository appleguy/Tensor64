"""Byte-neutral, exact greedy W8 split. HVS is measured, the new schedule is a sensitivity."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys

from .pi_cuts import pi_cuts
from .projection_tick import PI_SETUP_US, PI_MB_S, TICK_HZ

WORK = "trial-dlq.12.45.24.279"
PIN = "a707b0efe92cbf5b75d52cd0e6c82eeeb0810a375c6ebf9fca3ddbb571de1b9b"
CART = 39228000
BAND = 66048
N = 288
ROWS = 128
SEED = 10
BASE = CART + SEED*BAND
FIRST = SEED*ROWS
LEFT = (N-SEED)*ROWS
PAGE = 131072
RING = 6962928
END = RING+524288
PER_MS = TICK_HZ/1000
VU = {4:6, 5:9.5, 6:8}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def upper_word(weights,bits):
    """One lane in a four-row, K32 quartet. Extra bits occupy a side vector."""
    a,b,c,d = ((128 + w) >> (8-bits) for w in weights)
    if bits == 4:
        return a | b<<4 | c<<8 | d<<12,0
    if bits == 5:
        return a | b<<5 | c<<10 | (d>>4)<<15,d&15
    return a | b<<6 | (c&15)<<12,d<<2 | (c>>4)


def decode_hi(word,side,bits):
    if bits==4:
        return tuple((word>>k)&15 for k in (0,4,8,12))
    if bits==5:
        return word&31,(word>>5)&31,(word>>10)&31,((word>>11)&16)|side
    return word&63,(word>>6)&63,(word>>12)|((side&3)<<4),side>>2


def workspace(bits,origin):
    """Do not touch band nine at entry. Band ten uses slot zero, then rotate."""
    high = 8192*bits+512
    row = 64*(8-bits)
    low = BASE+(N-SEED)*high
    require(low+LEFT*row==CART+N*BAND, "changed cart allocation")
    state = RING + LEFT*8
    slots = [state+i*high for i in range(3)]
    lobase = END-65536
    require(state+2*high<=origin and state+3*high<=lobase and origin+BAND<=END,
            "ring footprint")
    # Slot 2 and low buffers are allocated only after the old band 9 retires.
    require((origin|state|high|low|row|lobase)%16==0,"misaligned")
    return dict(bits=bits,high=high,row=row,low=low,slots=slots,records=LEFT*8,
                low_buffers=[lobase,lobase+32768],unused=lobase-state-3*high,ring=[RING,END],
                packed_chunk=128*bits,dm_free=800,im_free=2192)


def cuts(start,n):
    return tuple(pi_cuts(start,n,PAGE,cap=65536))


def high_leases(w,origin):
    """Enumerate every new PI cut and check the active three-band lifetime."""
    live={SEED-1:(origin,BAND)}
    ledger=[]
    for b in range(SEED,N):
        # Issue high b before submitting b-1 and retiring the old b-2.
        j=b-SEED
        addr=w["slots"][j%3]
        require(all(addr+w["high"]<=p or p+n<=addr for p,n in live.values()),"high overwrite")
        live[b]=(addr,w["high"])
        start=BASE+j*w["high"]
        ledger.append([(p,addr+p-start,n) for p,n in cuts(start,w["high"])])
        live.pop(b-2,None)
        if b>=SEED+2:
            require(all(p+n<=w["low_buffers"][0] for p,n in live.values()),"low overwrite")
    return ledger


def clocks(n,curve):
    """Use the .220 wire curve where measured. Outside, retain its prior fallback."""
    a,b=curve
    if a[0]<=n<=b[0]:
        return round(a[2]+(b[2]-a[2])*(n-a[0])/(b[0]-a[0]))
    return ceil(n*PER_MS/1000/PI_MB_S)


def lookup(w,token):
    """A token lookup in the tied head with a separate aligned scale read."""
    band,row=divmod(token,ROWS)
    require(0<=token<ROWS*N,"token")
    if band<SEED:
        base=CART+band*BAND
        blocks=[(base+(i*ROWS+row)*32,32) for i in range(16)]
        metadata=base+65536
    else:
        base=BASE+(band-SEED)*w["high"]
        span=16*w["bits"]
        blocks=[(base+(i*32+row//4)*span,span) for i in range(16)]
        blocks.append((w["low"]+(token-FIRST)*w["row"],w["row"]))
        metadata=base+w["high"]-512
    blocks.append((metadata+16*(row//4),16))
    pieces=[p for addr,n in blocks for p in cuts(addr,n)]
    require(all(addr>=CART and addr+n<=CART+N*BAND and not (addr|n)&15
                for addr,n in pieces),"embedding cuts")
    return pieces


def packets(w,spans):
    """A refinement barrier every band, no coalescing across an unseen decision."""
    result={}
    last=FIRST
    for start,count in spans:
        require(last<=start and 0<count and start+count<=ROWS*N,"unordered candidates")
        last=start+count
        while start<last:
            band = start//ROWS
            length = min(last-start,ROWS-start%ROWS)
            addr = w["low"]+(start-FIRST)*w["row"]
            slot = result.setdefault(band,[0,[]])
            slot[0]+=length
            slot[1].extend(cuts(addr,length*w["row"]))
            start+=length
    return result


@dataclass(frozen=True)
class Price:
    unpack:float=1.0       # multiples of the static vector expansion bill
    mac:int=5577           # measured scalar int8 x int16, 356934 / 64 rows
    bound:int=16           # extra Count per coarse row over observed HVS finish
    wire_pct:int=100
    serial:bool=False


def donor(c):
    """One physical t profile, with issue, fence, cache and final drain retained."""
    require(c["arm"]=="t" and not c["warmup"], "wrong donor")
    elapsed=lambda e,b:(e-b)&0xffffffff
    waves=[]
    for j,b in enumerate(c["bands"]):
        if not j:
            continue
        waves.append(dict(w=elapsed(b["inv"],b["submit"]),inv=b["invalidate"],
                          submit=elapsed(b["submit"],b["ready1"]),
                          start=elapsed(c["bands"][j-1]["f0"],b["ready1"]),
                          f=c["bands"][j-1]["fold"]))
    probe=round(median(elapsed(t["idle"],t["busy_lo"]) for t in c["pi"] if t["saw_busy"]))
    rearm=round(median(elapsed(t["len1"],prev["idle"])
                     for t,prev in zip(c["pi"][1:],c["pi"]) if t["band"]==prev["band"]))
    return dict(id=c["id"],opening=c["wall"],waves=waves,probe=probe,
                issue=max(ceil(PI_SETUP_US*PER_MS/1000),rearm),drain=c["bands"][-1]["fold"],
                clear=c["clear"])


def make_work(w,spans,curve,policy):
    raw=packets(w,spans)
    coarse=[cuts(BASE+i*w["high"],w["high"]) for i in range(N-SEED)]
    fine={j:(count,tuple(clocks(n,curve) for _,n in parts))
          for j,(count,parts) in raw.items()}
    rows=sum(c for c,_ in fine.values())
    sizes = [n for _,parts in raw.values() for _,n in parts]
    require(sum(sizes)==rows*w["row"] and max([0]+[c*w["row"] for c,_ in fine.values()])<=32768,
            "refinement scratch")
    high=[tuple(clocks(n,curve) for _,n in parts) for parts in coarse]
    return dict(policy=policy,rows=rows,coarse=high,fine=fine,bytes_high=SEED*BAND+(N-SEED)*w["high"],
                bytes_low=sum(sizes),fragments_high=15+sum(map(len,high)),fragments_low=len(sizes),
                small=sum(n<16384 for n in sizes),small_high=sum(n<16384 for group in coarse for _,n in group),
                fine_bands=len(fine),max_low=max(sizes or [0]))


def geometry(job):
    return {k:v for k,v in job.items() if k not in ("coarse","fine")}


def rates(w,d,price):
    # 2,048 row/group visits, one vector issue per RSP cycle at best.
    # Retain the complete HVS measured command, no saved DMA/shift credit.
    extra=ceil(2048*VU[w["bits"]]*0.75*price.unpack)
    # Each packed field costs 3 scalar cycles per code for address,
    # shift and mask, plus touched cache lines, final scaling and rank.
    cost=price.mac+768+ceil(w["row"]*46.875/38.70)+ceil(w["row"]*175/512)+96
    return dict(extra=extra,refine=cost,guard=price.bound*ROWS,
                record=ceil(1024*46.875/38.70),probe=d["probe"],issue=d["issue"])


def transfer(parts,price):
    return sum((n*price.wire_pct+99)//100 for n in parts)


def schedule(w,job,d,base,gather,price=Price(),details=False):
    """PI first, then CPU screens the previous band under this high command.

    One foreground thread spins during PI joins and same-band low reissues.
    It finishes all refinements before the next decision. The alternative
    second pass cannot start until the last global lower bound exists.
    """
    timed=Counter()
    trace=[]
    a=rates(w,d,price)
    two=job["policy"]=="two_pass"
    probe,setup=a["probe"],a["issue"]
    # Include an extra complete tied fetch and unpack. Never credit the
    # earlier body for any reduction relative to its 4,104-byte allowance.
    embedding=gather["wire"]+gather["pieces"]*(setup+probe)+4219
    paid=d["opening"]+3072+embedding
    def low(j):
        rows,parts=job["fine"].get(j,(0,()))
        service=transfer(parts,price)
        timed.update(low_wire=service,low_issues=len(parts),refine=rows*a["refine"])
        return service+len(parts)*(setup+probe)+rows*a["refine"]
    for i in range(SEED-1,N):
        prev=i-1
        wave=d["waves"][(i-1)%8]
        high=job["coarse"][i+1-SEED] if i+1<N else ()
        start=max(wave["submit"],setup) if high else 0
        compute=wave["w"]+(a["extra"] if i>=SEED else 0)
        completion=start+compute-wave["inv"]
        screen=0
        if prev>=SEED-1:
            screen=wave["f"]
            if prev>=SEED:
                screen+=a["guard"]+4*probe+(a["record"] if two else 0)
        cpu=start+wave["start"]-wave["submit"]+screen
        wire=transfer(high,price)
        # If the first piece ends while scoring, permit polls only at
        # quarter-band boundaries. Each probe and successor launch costs.
        gate=setup if high else 0
        for k,cycles in enumerate(high):
            end=gate+(cycles*price.wire_pct+99)//100
            if screen and end<cpu:
                sites=4 if prev>=SEED else 1
                end=next(cpu-screen+n*screen//sites for n in range(sites+1)
                         if cpu-screen+n*screen//sites>=end)
            gate=end+probe
            if k+1<len(high):
                gate+=setup
                if gate<=cpu+setup:
                    cpu+=setup
        ready=max(cpu,gate)
        fine=low(prev) if prev>=SEED and not two else 0
        # All low costs are serial on the host. The RSP may still be working.
        if price.serial and fine:
            ready=max(completion,ready)
        join=max(completion,ready+fine)
        total=join+wave["inv"]+probe
        paid+=total
        timed.update(command=compute,screen=screen,high_wire=wire,high_issues=len(high),
                     late=max(0,ready-completion),
                     exposed_refine=join-max(completion,ready),waves=1)
        if details:
            trace.append([i,start,compute,screen,wire,gate,fine,total])
    final=d["drain"]+a["guard"]+(a["record"] if two else 0)
    paid+=final
    timed.update(screen=final,guard=(N-SEED)*a["guard"],record=(N-SEED)*a["record"] if two else 0,
                 unpack=(N-SEED)*a["extra"],probes=(N-SEED-1)*4*probe)
    if two:
        # Replay the upper test from retained sums and coefficients, then
        # refine in rank order. No reads across a new 32 KiB buffer limit.
        for j in range(SEED,N):
            charge=d["waves"][j%8]["f"]+a["guard"]+a["record"]
            bill=low(j)
            paid+=charge+bill
            timed.update(second=charge,exposed_refine=bill)
    else:
        bill=low(N-1)
        paid+=bill
        timed.update(exposed_refine=bill)
    # Components of the first pass. These costs overlap and must not be
    # added to wall a second time.
    timed["fold"]=timed["screen"]-timed["guard"]-timed["record"]-timed["probes"]
    paid+=d["clear"]+base["sample"]
    require(timed["high_issues"]+15==job["fragments_high"]
            and timed["low_issues"]==job["fragments_low"]
            and timed["waves"]==N-SEED+1 and base["entry"]==d["opening"],
            "transfer count or closed opening")
    return dict(wall=paid,gain=base["wall"]-paid,embedding=embedding,
                saved_wire=base["wired"]-timed["high_wire"]-timed["low_wire"],
                **timed,**({"trace":trace} if details else {}))

def gather(w,curve):
    # 16 high quartets, 16 scale B, and one low row. At most one page
    # seam per plane. Also cover any lookup in the native prefix.
    size=16*(16*w["bits"])+16+w["row"]
    return dict(bytes=size,pieces=20,wire=clocks(size,curve)+20,
                first=lookup(w,FIRST),last=lookup(w,N*ROWS-1))


def midpoint(job,w,donors,bases,emb,price=Price()):
    cases=[schedule(w,job,d,bases[d["id"]],emb,price) for d in donors]
    return {k:median(c.get(k,0) for c in cases) for k in sorted(set().union(*cases))}


def ceiling(job,w,donor,base,emb):
    """Unhidden RSP cycles per K32 row affordable at the given mask."""
    def plan(extra):
        return schedule(w,job,donor,base,emb,Price(unpack=extra/VU[w["bits"]]))["gain"]
    if plan(0)<0:
        return -1
    lo,hi=0,32
    for _ in range(13):
        m=(lo+hi)/2
        if plan(m)>=0: lo=m
        else: hi=m
    return lo


def examine(key,w,source,donors,bases,curve,emb,policy):
    candidate=source[policy]
    job=make_work(w,candidate["runs"],curve,policy)
    direct=candidate["clusters"]["1"]
    require(job["rows"]==candidate["rows"] and job["bytes_high"]==direct["coarse_bytes"]
            and job["bytes_low"]==direct["fine_bytes"]
            and job["fragments_high"]==direct["coarse_fragments"], "partner geometry")
    extra=job["fragments_low"]-direct["causal_fine_fragments"]
    require(extra==0 if policy=="online_band" else extra>=0, "lost decision boundary")
    require(job["fragments_high"]+job["fragments_low"]==direct["causal_total_fragments"]+extra
            and job["bytes_high"]+job["bytes_low"]==direct["total_bytes"]
            and w["low"]==direct["low_base"], "partner addresses or causal count")
    prices = dict(no_extra=Price(unpack=0),stall25=Price(unpack=1.25),stall50=Price(unpack=1.5),
                  slow_row=Price(mac=11154),fast_row=Price(mac=2789),slow_bound=Price(bound=64),
                  serial=Price(serial=True),wire10=Price(wire_pct=110))
    d=donors[0]
    samples = [schedule(w,job,row,bases[row["id"]],emb) for row in donors]
    proof=schedule(w,job,d,bases[d["id"]],emb,details=True)
    representative=proof.pop("trace")
    require(proof==samples[0],"trace mismatch")
    headline=midpoint(job,w,donors,bases,emb)
    sensitive={tag:midpoint(job,w,donors,bases,emb,p)["gain"] for tag,p in prices.items()}
    low=packets(w,candidate["runs"])
    # Record compact addresses, never the codes themselves. Each run list
    # has an implicit contiguous destination starting at the low buffer base.
    ledger={band:[list(part) for part in pieces] for band,(_,pieces) in low.items()}
    return dict(case=key,bits=w["bits"],plan=geometry(job),extra_buffer_cuts=extra,low_pi=ledger,
                median=headline,gains=[r["gain"] for r in samples],sensitivity=sensitive,
                ceiling_cycles=ceiling(job,w,d,bases[d["id"]],emb),
                first=representative[:3],last=representative[-1],
                **({"trace":representative} if key=="b39_13" and policy=="online_band" else {}))


def spread(n,consecutive):
    if not n: return []
    if consecutive or n==LEFT: return [(FIRST,n)]
    runs=[]
    for i in range(n):
        j=FIRST+i*LEFT//n
        if runs and sum(runs[-1])==j:
            runs[-1][1]+=1
        else:
            runs.append([j,1])
    return runs


def evaluate(data,workers,check):
    calendar,actual,bounds=data["calendar"],data["actual"],data["bounds"]
    require(calendar["rom_zhash"]==actual["rom_zhash"]==PIN and actual["hz"]==TICK_HZ
            and actual["target"]=="haidass-vocab-sum", "wrong HVS")
    donor_rows=[donor(v) for v in actual["cases"] if v["arm"]=="t" and not v["warmup"]]
    bases={s["id"]:s["modes"]["main"] for s in calendar["programs"]["held"]["cases"] if s["arm"]=="t"}
    require([t["id"] for t in donor_rows]==[4,6,11] and all(v["wires"]==418
            and v["commands"]==279 for v in bases.values()), "changed donor")
    require(len(bounds["cases"])==4 and bounds["baseline"]["bytes"]==N*BAND, "pilot scope")
    curve = data["curve"]
    origin=actual["cuts"][-2]["dest"]
    require(origin==7359216 and actual["cuts"][-2]["band"]==9, "band 9 handoff")
    metrics=dict(pilot_samples=4,rows=LEFT,head_bytes=N*BAND,seed_rows=FIRST,
                 reference=median(v["wall"] for v in bases.values()),measured_t=actual["clocks"]["t"]["wall"])
    outcome=[]
    designs={}
    sweeps={}
    for bits in (4,5,6):
        w=workspace(bits,origin)
        emb=gather(w,curve)
        designs[bits]=dict(memory=w,embedding=emb,price=rates(w,donor_rows[0],Price()),
                           high_pi=high_leases(w,origin))
        for case in bounds["cases"]:
            name=case["id"]+"_"+str(case["step"])
            require(case["seed_rows"]==FIRST, "changed seed")
            for policy in ("online_band","two_pass"):
                row=examine(name,w,case["split_seeded"][str(bits)],donor_rows,bases,curve,emb,policy)
                outcome.append(row)
                root=f"{name}_b{bits}_{policy}_"
                med=row["median"]
                metrics.update({root+"rows":row["plan"]["rows"],root+"gain_ms":med["gain"]/PER_MS,
                                root+"wire_saved_ms":med["saved_wire"]/PER_MS,
                                root+"cycles":row["ceiling_cycles"],
                                root+"stall25_ms":row["sensitivity"]["stall25"]/PER_MS})
        sweep=[]
        for bp in (0,5,10,20,30,50,100,200,500,1000,2500,5000,10000):
            count=round(LEFT*bp/10000)
            sample=dict(bp=bp,rows=count)
            for shape in ("spaced","packed"):
                job=make_work(w,spread(count,shape=="packed"),curve,"online_band")
                agg=midpoint(job,w,donor_rows,bases,emb)
                sample[shape]=dict(fragments=job["fragments_low"],gain=agg["gain"],
                                   exposed=agg["exposed_refine"],wall=agg["wall"])
            sweep.append(sample)
        sweeps[bits]=sweep
        metrics[f"b{bits}_empty_ms"]=sweep[0]["spaced"]["gain"]/PER_MS
        metrics[f"b{bits}_one_pct_ms"]=sweep[6]["spaced"]["gain"]/PER_MS
    if check: return dict(rows=len(outcome),metrics=len(metrics))
    return dict(work=WORK,evidence="SIM-UNVALIDATED",hz=TICK_HZ,pin=PIN,metrics=metrics,
                designs=designs,bases=bases,donors=donor_rows,curve=curve,
                checkpoint=bounds["checkpoint"],arithmetic=bounds["quantization"],
                cases=outcome,sweeps=sweeps,
                trace_keys=["band","pre","command","screen","next_wire","next_observed",
                            "refine_bill","wall"])


def main():
    from . import haidass_qkv_reuse as q, haidass_decode_reissue as d
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    root=(Path(__file__).resolve().parents[3]/q.ROOT).parents[2]
    project=root/d.WORKSPACE/"head"
    base=project/"physical/pipeline/physical/sum"
    sys.path.insert(0,str(root/"prefill/reuse/checkpoints/turn"))
    import turn as t
    read=lambda f:json.loads(f.read_text())
    inputs=dict(bounds=read(base/"exact/bounds/candidates.json"),curve=read(project/"score.json")["pi_curve"],
                calendar=read(base/"calendar/score.json"),actual=read(base/"physical/score.json"))
    result=t.r.remote(inputs,1,args.check,entry=Path(__file__))
    if args.check:
        print(json.dumps(result))
    else:
        out=base/"exact/traffic"
        out.mkdir(exist_ok=True)
        (out/"score.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(json.dumps({k:v for k,v in result["metrics"].items() if "online_band_gain" in k}))


if __name__=="__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.279
