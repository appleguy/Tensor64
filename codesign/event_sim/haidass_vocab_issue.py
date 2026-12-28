"""Order synchronous W8 bands against cart launches in the fixed Haidass decode."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
import sys
from types import ModuleType

WORK = "trial-dlq.12.45.24.220"
BAND = 128 * (512 + 4)
N = 288
HZ = 46_875_000
MS = 1000 / HZ
POOLS = ("held", "split")
OP = "op:562."


def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Piece:
    lo: int                 # Logical position in the tied W8 table.
    size: int
    cart: int
    dram: int
    issue: int
    wire: int
    release: int           # Number of CPU tasks retired before overwrite.

    @property
    def end(self):
        return self.lo + self.size

    @property
    def available(self):
        return 2 * (self.lo // BAND)


@dataclass(frozen=True)
class Head:
    pieces: tuple
    cpu: tuple
    sample: int
    stops: tuple
    ring: int
    bands: tuple           # cart, dram and CPU release threshold
    duration: int
    observed: tuple


def extract(src, parts):
    """Isolate the common suffix. Read zero and all other work stay in the prefix."""
    by = {s.name:s for s in parts}
    epoch = by[OP+"0.pi"].end
    layout = src["row"]["layout"]
    require(layout["ring_bytes"] == 524288 and not layout["streamed_head"], "wrong head")
    ring = layout["rdram_bytes"] - layout["ring_bytes"]
    units, bands, pieces, starts, names = [], [], [], [], {"sample", OP+"projected"}
    for i in range(N):
        label = OP + str(i)
        key = label+".pi"
        tx = src["transfers"][key]
        require((tx["size"], tx["source_offset"], tx["reader"], tx["weight"],
                 tx["address_ready"], "refill" in tx) ==
                (BAND, i*BAND, label+".finish", "vocab", None, False), "table changed")
        cart = src["fit"]["offsets"][key]
        dram = ring + tx["staging_offset"]
        deps = by[key+".launch.0"].dependencies
        finish = [x for x in deps if x.startswith(OP) and x.endswith(".finish")]
        release = max((2*(int(x.split(".")[1])+1) for x in finish), default=0)
        bands.append((cart,dram,release))
        rsp, cpu = by[label+".rsp"], by[tx["reader"]]
        require((rsp.resources,cpu.resources)==(("cpu","rsp"),("cpu",)), "autonomy changed")
        require(key in rsp.dependencies and rsp.name in cpu.dependencies, "missing reader")
        if i:
            require(OP+str(i-1)+".finish" in rsp.dependencies, "changed score order")
        units.extend((rsp,cpu))
        names.update((rsp.name,cpu.name))
        if not i:
            continue
        cuts = list(d.m.pi_cuts(cart,BAND,d.m.PAGE))
        for j,(at,length) in enumerate(cuts):
            issue = by[key+".launch."+str(j)]
            wire = by[key if j == len(cuts)-1 else key+".wire."+str(j)]
            require(issue.end == wire.start and issue.resources == ("cpu","pi")
                    and wire.resources == ("pi",), "unmatched transfer")
            starts.append(issue.start)
            names.update((issue.name,wire.name))
            pieces.append(Piece(i*BAND+at-cart,length,at,dram+at-cart,
                                issue.end-issue.start,wire.end-wire.start,release))
    require(starts[0] == epoch and by["sample"].dependencies == (OP+"projected",),
            "external handoff")
    require(by[OP+"projected"].dependencies == (units[-1].name,), "early sample")
    for s in parts:
        if s.name in names:
            require(s.start >= epoch and all(key in names or by[key].end <= epoch
                                             for key in s.dependencies), ("late input",s.name))
        else:
            require(s.end <= epoch, ("external work in suffix",s.name))
    ends = [s.end for s in units]
    require(ends == sorted(ends), "changed CPU sequence")
    from bisect import bisect_right
    stops = [bisect_right(ends,t) for t in starts[1:]]
    stops.append(pieces[-1].available)
    head = Head(tuple(pieces),tuple(s.end-s.start for s in units),
                by["sample"].end-by["sample"].start,tuple(stops),ring,
                tuple(bands),by["sample"].end-epoch,
                (tuple(t-epoch for t in starts),tuple(t-epoch for t in ends)))
    return head, epoch


def order(pieces, cpu):
    """Shortest ordered two-stream schedule, with no CPU release inside W8.

    State (wire count, completed tasks) retains only its earliest common
    return. Issue immediately after mandatory releases. All other available
    CPU work can run after that issue without making either stream later.
    """
    prefix = [0]
    for n in cpu:
        prefix.append(prefix[-1]+n)
    history, times = [], {0:0}
    for p in pieces:
        require(p.release <= p.available <= len(cpu), "cyclic reader")
        row = {}
        for j,t in times.items():
            first = max(j,p.release)
            launch = t + prefix[first]-prefix[j] + p.issue
            for k in range(first,p.available+1):
                end = launch + max(p.wire,prefix[k]-prefix[first])
                if k not in row or (end,-j)<(row[k][0],-row[k][1]):
                    row[k] = (end,j)
        history.append(row)
        times = {k:v[0] for k,v in row.items()}
    end,negative = min((t+prefix[-1]-prefix[k], -k) for k,t in times.items())
    k = -negative
    schedule = []
    for row in reversed(history):
        schedule.append(k)
        k = row[k][1]
    return tuple(reversed(schedule)),end


def geometry(head, pieces):
    """Every byte goes to the original offset and stays there until .finish."""
    offset = BAND
    for p in pieces:
        require(p.lo == offset and p.size > 0 and p.end <= len(head.bands)*BAND, "table coverage")
        require(p.cart//131072 == (p.cart+p.size-1)//131072 and p.cart%2==p.size%2==p.dram%8==0,
                "illegal raw PI")
        for b in range(p.lo//BAND,(p.end-1)//BAND+1):
            cart,dram,release = head.bands[b]
            require(p.cart-p.lo == cart-b*BAND and p.dram-p.lo == dram-b*BAND,
                    "cart discontinuity or ring wrap")
            require(p.release >= release, "missing final reader")
        offset = p.end
    require(offset == len(head.bands)*BAND, "short table")


def execute(head, pieces, stops, *, tax=0, slow=0, trace=False):
    """Replay a static dispatch table. Both engines pay shared-memory drag."""
    geometry(head,pieces)
    totals = Counter()
    rows,ends = [],[]
    j = now = 0
    live = {0}
    peak = 1
    def run(until):
        nonlocal j, now
        while j < until:
            if j%2:
                live.remove(j//2)
            now += head.cpu[j]
            if trace:
                ends.append(now)
            j += 1
    for i,(p,k) in enumerate(zip(pieces,stops,strict=True)):
        before = now
        run(p.release)
        require(j <= k <= p.available, "early consumer")
        for b in range(p.lo//BAND,(p.end-1)//BAND+1):
            if b not in live:
                addr = head.bands[b][1]
                require(head.ring <= addr <= head.ring+524288-BAND and
                        all(abs(addr-head.bands[h][1]) >= BAND for h in live),
                        ("premature ring reuse",b))
                live.add(b)
        peak = max(peak,len(live))
        launch = now
        totals["fence"] += launch-before
        totals["fence_events"] += int(launch>before)
        now += p.issue+tax
        start,j0 = now,j
        run(k)
        joint = min(p.wire,now-start)
        delay = (joint*slow+99)//100
        end = start + p.wire
        # .rsp and .finish occupy CPU serially and neither can launch PI.
        overlap = sum(head.cpu[h] for h in range(j0,k) if not h%2)
        interrupted = sum(max(0,min(head.cpu[h],now-end-sum(head.cpu[h+1:k])))
                          for h in range(j0,k) if not h%2)
        totals.update(issue=p.issue, wire=p.wire, tax=tax, delay=delay,
                      joint=joint, joint_rsp=overlap-interrupted,
                      rsp_wait=interrupted, cpu_wait=max(0,now-end)-interrupted,
                      exposed=int(now>end),exposed_rsp=int(interrupted>0),
                      wire_slack=int(end>now),shadowed=int(now<=end),
                      host_slack=max(0,end-now), launches=1,
                      cross=int(p.lo//BAND != (p.end-1)//BAND),
                      small=int(p.size<16384), large=int(p.size>65536))
        if trace:
            rows.append(dict(i=i,**vars(p),first=j0,stop=k,launch=launch,start=start,
                             done=end+delay,host=now+delay))
        now = max(now,end)+delay
    totals["drain"] = sum(head.cpu[j:])
    run(len(head.cpu))
    require(not live,"unreleased ring")
    if trace and pieces==head.pieces and stops==head.stops and head.observed:
        require((tuple(r["launch"] for r in rows),tuple(ends))==head.observed,
                "sparse dispatch clock drift")
    floor = totals["issue"]+totals["wire"]+totals["tax"]+sum(head.cpu[-2:])+head.sample
    wall = now+head.sample
    require(wall-floor == totals["fence"]+totals["rsp_wait"]+totals["cpu_wait"]+
            totals["drain"]-sum(head.cpu[-2:])+totals["delay"], "unpriced residual")
    return dict(totals, floor=floor,wall=wall,ring_peak=peak*BAND,
                excess=wall-floor, sample=head.sample),rows


def regroup(pieces, cap, price, mode="long"):
    """Split the existing continuous runs at page, wrap and bounded DMA length.

    The retained price carries every original wire tick pro rata by byte.
    Distribute the entire original setup budget over the new launches with
    no launch below its own setup. The alternate curve is a sensitivity.
    """
    runs = []
    for p in pieces:
        if (mode != "capped" and runs and p.cart//131072 == runs[-1].cart//131072
                and p.cart == runs[-1].cart+runs[-1].size and
                p.dram == runs[-1].dram+runs[-1].size):
            runs[-1] = replace(runs[-1], size=runs[-1].size+p.size)
        else:
            runs.append(p)
    raw, kept = [], []
    j = 0
    for r in runs:
        sizes = [min(r.size-b,cap) for b in range(0,r.size,cap)]
        if mode == "short":
            sizes.reverse()
        elif mode == "balanced":
            half = (r.size//len(sizes)//8)*8
            sizes = [half]*(len(sizes)-1) + [r.size-(len(sizes)-1)*half]
        elif mode == "blend" and len(sizes)==2:
            n = min(cap,max(53248,r.size//16*8))
            sizes = [n,r.size-n]
        b = 0
        for n in sizes:
            lo,end = r.lo+b,r.lo+b+n
            issue,wire = price(n)
            old,fence = 0,0
            while j < len(pieces) and pieces[j].lo < end:
                p = pieces[j]
                left = max(lo,p.lo)-p.lo
                right = min(end,p.end)-p.lo
                old += p.wire*right//p.size - p.wire*left//p.size
                fence = max(fence,p.release)
                if p.end > end:
                    break
                j += 1
            raw.append(Piece(lo,n,r.cart+b,r.dram+b,issue,wire,fence))
            kept.append(replace(raw[-1],wire=old))
            b += n
    extra = sum(p.issue for p in pieces)-sum(p.issue for p in kept)
    extra = max(0,extra)
    require(sum(p.wire for p in pieces)==sum(p.wire for p in kept),
            "service retention")
    for i,p in enumerate(kept):
        kept[i] = replace(p,issue=p.issue+extra*(i+1)//len(kept)-extra*i//len(kept))
    return tuple(kept),tuple(raw)


def price(n):
    if 16384 <= n <= 65536:
        curve = d.CP.DMA["pi"]
        full = round(d.m.interpolate(curve,n))
        wire = round(d.m.interpolate(curve,n,2))
        return full-wire, wire
    issue = d.m.live.ticks(d.m.PI_SETUP_US)
    return issue,d.m.live.ticks(d.m.PI_SETUP_US+n/d.m.PI_MB_S)-issue


def variants(head):
    """A fixed schedule per memory map. No timing oracle or free polling."""
    source = head.pieces
    variants, witnesses = {}, {}
    for name in ("sparse","ordered","long","balanced","grouped"):
        if name in ("sparse","ordered"):
            pieces = source
        else:
            pieces,raw = regroup(source,65536,price,name if name!="grouped" else "blend")
        stops,optimal = order(pieces,head.cpu)
        if name == "sparse":
            stops = head.stops
        base,rows = execute(head,pieces,stops,trace=True)
        variants[name] = base
        require(base["wall"] == (head.duration if name=="sparse" else optimal+head.sample),
                (name,"schedule drift"))
        if name in ("sparse","ordered","grouped"):
            for n in (64,256,1024):
                variants[name+str(n)] = execute(head,pieces,stops,tax=n)[0]
            for n in (10,25,50):
                variants[name+"_slow"+str(n)] = execute(head,pieces,stops,tax=64,slow=n)[0]
            witnesses[name] = rows
        if name == "grouped":
            require(base["floor"]==variants["sparse"]["floor"], "changed PI price")
            variants["curve64"] = execute(head,raw,stops,tax=64)[0]
            require(base["fence"]==0 and all(r["size"]%8==0 and r["size"]<=65536
                    and 0<=r["stop"]-r["first"]<8 for r in rows), "unencodable dispatch")
    return variants,witnesses


def immediate(pieces,cpu):
    """Launch as soon as CPU and PI are free, otherwise run the next ready job."""
    result = []
    j = 0
    for p in pieces:
        j = max(p.release,j)
        elapsed = 0
        while j < p.available and elapsed < p.wire:
            elapsed += cpu[j]
            j += 1
        result.append(j)
    return tuple(result)


def speed(head):
    """Keep the new static dispatch fixed against a dynamic old queue."""
    result = {}
    pieces,_ = regroup(head.pieces,65536,price,"blend")
    frozen,_ = order(pieces,head.cpu)
    require(immediate(head.pieces,head.cpu)==head.stops, "not the original scheduler")
    for scale in (50,75,100,110,125,150,200):
        cpu = tuple(c if i%2 else round(c*scale/100) for i,c in enumerate(head.cpu))
        h = replace(head,cpu=cpu,observed=())
        old = execute(h,h.pieces,immediate(h.pieces,cpu))[0]
        fixed = execute(h,pieces,frozen,tax=64)[0]
        tuned = execute(h,pieces,order(pieces,cpu)[0],tax=64)[0]
        result[scale]=dict(rsp=cpu[0],sparse=old["wall"],grouped64=fixed["wall"],
                           tuned64=tuned["wall"],fixed_gain=old["wall"]-fixed["wall"],
                           tuned_gain=old["wall"]-tuned["wall"])
    return result


def candidates(head):
    """A compact matched two-consumer trial at the first circular boundary."""
    arms,rows = variants(head)
    require(set(head.cpu[::2])=={47262} and set(head.cpu[1::2])=={844}, "changed W8 band")
    trial = dict(ready_band0=head.bands[0][:2], arms={})
    for name,run in rows.items():
        last = run[2]
        require(last["lo"]+last["size"]==3*BAND and last["stop"]==4,
                "different terminal consumer")
        trial["arms"][name] = dict(transfers=run[:3],
                                  join=max(last["done"],last["host"]))
    encoded = [((r["size"]//8-1)<<3) | (r["stop"]-r["first"]) for r in rows["grouped"]]
    require(len(encoded)*2 <= 1720 and max(encoded) < 65536, "no room for table")
    # Reconstruct the real loop from one u16 and a running address. Neither
    # a per-PI address table nor a second list of CPU commands is needed.
    at,retired = BAND,0
    for word,row in zip(encoded,rows["grouped"],strict=True):
        size = ((word>>3)+1)*8
        i,off = divmod(at,BAND)
        cart,dest,_ = head.bands[i]
        require((at,size,cart+off,dest+off,retired,retired+(word&7))==
                tuple(row[k] for k in ("lo","size","cart","dram","first","stop")),
                "packed dispatch mismatch")
        at += size
        retired += word&7
    require(at==N*BAND and retired==2*(N-1), "tail drain changed")
    capped,_ = regroup(head.pieces,65536,price,"capped")
    arms["capped"] = execute(head,capped,immediate(capped,head.cpu))[0]
    arms["capped_order"] = execute(head,capped,order(capped,head.cpu)[0],tax=64)[0]
    return dict(arms=arms, trial=trial, dram=head.ring, bands=head.bands,speed=speed(head),
                grouped_u16=encoded, order_tasks=[r["stop"]-r["first"] for r in rows["ordered"]],
                rsp_task=head.cpu[0],finish_task=head.cpu[1],count=N,
                body_unchanged_through="op:562.0.pi",remaining_bytes=(N-1)*BAND)


def worker(job):
    pool,n = job
    src,plan,starts,meta,compiled = d.program(pool,n)
    parts,_,tally = d.simulate(compiled,d.ARMS["sparse"])
    summary = d.verify_program(src,plan,starts,parts,tally)
    expected = EXPECTED[job]
    require(all(expected["sparse"][k]==v for k,v in summary.items()), "sparse changed")
    require(all(meta[k]==v for k,v in expected["traffic"].items()), "traffic changed")
    require(meta["head_pi_bytes"]==N*BAND and meta["head_rows"]==1
            and meta["attention_pairs"]==31*n, "wrong head")
    head,epoch = extract(src,parts)
    require(head==HEADS[pool] and epoch+head.duration==summary["wall"], "nonstatic suffix")
    # The prefix was verified with its original reader release and one live
    # head band. At the join no other resource or address ownership is live.
    lock = HISTORY[job]
    mismatch = hpi.mismatch(pool,compiled)
    require(mismatch==lock["mismatch"] and plan.makespan_ticks==lock["sync"], "HPI scope drift")
    sync,offset = extract(src,plan.spans)
    require(sync==head and offset+head.duration==plan.makespan_ticks, "sync handoff")
    measured = []
    if not mismatch:
        origin = compiled[1][hpi.A].start
        # Place each complete HPI joint command exactly once against the
        # synchronous body. Other body reissues belong to a different arm.
        for row in hpi.RECEIPT[pool]["cases"]:
            if row["warmup"]:
                continue
            actual,by = hpi.direct(src,plan,starts,compiled,row,origin)
            observed,t = extract(src,by.values())
            require(observed==head and t+head.duration==actual["wall"], "HPI handoff")
            measured.append(dict(id=row["id"], wall=actual["wall"]))
        require(measured==lock["site"], "HPI direct drift")
    return dict(pool=pool,live=n,epoch=epoch,wall=summary["wall"],ring=summary["ring"],
                sync=plan.makespan_ticks,matched=measured,excluded=mismatch,
                slots=summary["slots"],slot_stall=summary["slot_stall"],
                traffic=expected["traffic"],sparse_moves=tally["moves"])


def direct_turns(data,turns,lookup,plans,metrics):
    """HPI at b39 alone, then a separate repeated-phase sensitivity."""
    result = {}
    for pool in POOLS:
        prices = plans[pool]["arms"]
        saving = prices["sparse"]["wall"]-prices["grouped64"]["wall"]
        values = result[pool] = {}
        for scope in ("one","repeat"):
            pairs = []
            for i in range(6):
                arm = []
                for t,receipt in zip(turns,data["h_turns"],strict=True):
                    require(t["id"]==receipt["id"], "changed HPI cohort")
                    pair = receipt[pool]["site_pairs"][i]
                    direct = t["id"]=="b39"
                    if scope=="one" and direct:
                        require((t["prompt"],t["generated"])==(27,16), "wrong b39")
                    positions = range(t["prompt"]+1,t["prompt"]+t["generated"])
                    matched = [lookup[pool,n] for n in positions if lookup[pool,n]["matched"]
                               and (scope=="repeat" or (direct and n==39))]
                    base = t[pool]["sync"]
                    bills = [base+sum(next(s["wall"] for s in r["matched"] if s["id"]==key)
                                      - r["sync"] for r in matched) for key in pair["ids"]]
                    c,s = bills
                    if scope=="repeat":
                        require((c,s,len(matched))==(pair["control"],pair["sparse"],receipt[pool]["repeated"]),
                                "unmatched HPI accounting")
                    change = len(positions)*saving
                    arm.append(dict(id=t["id"],sites=len(matched),c=c,s=s,
                                    c_head=c-change,s_head=s-change))
                count = sum(t["sites"] for t in arm)
                require(scope!="one" or count==1, "multiplied physical site")
                pairs.append(dict(ids=pair["ids"],sites=count,
                                  **{k:mean(t[k] for t in arm)*MS for k in ("c","s","c_head","s_head")},
                                  b39=next(t for t in arm if t["id"]=="b39")))
            values[scope] = pairs
            for k in ("c","s","c_head","s_head","sites"):
                metrics[pool+"_hpi_"+scope+"_"+k] = median(r[k] for r in pairs)
            metrics[pool+"_hpi_"+scope+"_pair_ms"] = median(r["c"]-r["s"] for r in pairs)
    return result


def compose(data,jobs,plans):
    lookup = {(row["pool"],row["live"]):row for row in jobs}
    turns,visits = [],Counter()
    for old,raw in zip(data["predecessor"],data["turns"],strict=True):
        turn = {k:old[k] for k in ("id","prompt","generated","reason")}
        require(all(raw[k]==v for k,v in turn.items()), "changed request")
        live = range(turn["prompt"]+1,turn["prompt"]+turn["generated"])
        visits.update(live)
        for pool in POOLS:
            prior,policy = old[pool],plans[pool]["arms"]
            first = prior["first"]
            series = [lookup[pool,n] for n in live]
            prefix = sum(v["epoch"] for v in series)
            content = sum(v["epoch"] for v in series[:raw["header"]])
            costs = {}
            for name,a in policy.items():
                wall = first+prefix+len(series)*a["wall"]
                token = first+content+raw["header"]*a["wall"]
                if name=="sparse":
                    require((wall,token)==tuple(prior["arms"]["sparse"][k] for k in ("wall","content")),
                            "sparse drift")
                costs[name] = dict(wall=wall,content=token,
                                  saved=prior["arms"]["sparse"]["wall"]-wall)
            turn[pool] = dict(first=first,sync=prior["arms"]["sync"]["wall"],arms=costs)
        turns.append(turn)
    metrics = dict(turns=len(turns),prompts=sum(t["prompt"] for t in turns),
                   generated=sum(t["generated"] for t in turns),caps=sum(t["reason"]=="cap" for t in turns),
                   later=sum(visits.values()),programs=len(jobs),head_bytes=N*BAND,
                   repeated_bytes=N*BAND*sum(visits.values()),
                   commands=N*sum(visits.values()),rows=N*128*sum(visits.values()))
    require(tuple(metrics[k] for k in ("turns","prompts","generated","caps","later","programs"))
            ==(64,1830,1273,1,1209,216), "cohort changed")
    out = dict(work=WORK,evidence="SIM-UNVALIDATED",hz=HZ,metrics=metrics,
               body="trial-dlq.12.45.24.192 sparse",plans=plans,turns=turns,
               programs=jobs,visits=visits,headline={})
    for pool in POOLS:
        matrix = [t[pool] for t in turns]
        policy = plans[pool]["arms"]
        label = pool+"_"
        brief = out["headline"][pool] = {}
        metrics[label+"first_ms"] = mean(t["first"] for t in matrix)*MS
        metrics[label+"sync_ms"] = mean(t["sync"] for t in matrix)*MS
        metrics[label+"launch_table_bytes"] = 2*len(plans[pool]["grouped_u16"])
        metrics[label+"peak_ring"] = max(policy["grouped64"]["ring_peak"],
                                         max(v["ring"] for v in jobs if v["pool"]==pool))
        metrics[label+"peak_slots"] = max(v["slots"] for v in jobs if v["pool"]==pool)
        metrics[label+"slot_stall_ms"] = sum(lookup[pool,n]["slot_stall"]*count
                                             for n,count in visits.items())*MS/len(turns)
        for key in ("body_pi_bytes","lookup_pi_bytes","row_sd_bytes","spill_read_bytes",
                    "spill_write_bytes"):
            metrics[label+key] = sum(lookup[pool,n]["traffic"][key]*count for n,count in visits.items())
        for name,a in policy.items():
            tag = label+name+"_"
            sample = [v["arms"][name] for v in matrix]
            saving = [t["saved"]*MS for t in sample]
            summary = dict(wall_ms=mean(v["wall"] for v in sample)*MS,
                           saved_ms=mean(saving),min_ms=min(saving),max_ms=max(saving),
                           wins=sum(x>0 for x in saving),losses=sum(x<0 for x in saving),
                           content_ms=mean(v["content"] for v in sample)*MS)
            brief[name] = summary
            metrics.update({tag+k:v for k,v in summary.items()})
            if name in ("sparse","grouped","ordered","grouped64"):
                metrics.update({tag+k:v for k,v in a.items()})
        for n in (10,25,50):
            metrics[label+"matched_slow"+str(n)+"_ms"] = (
                brief["sparse_slow"+str(n)]["wall_ms"]-brief["grouped_slow"+str(n)]["wall_ms"])
        metrics[label+"grouped64_break_even_pct"] = 100*(
            policy["sparse"]["wall"]-policy["grouped64"]["wall"])/policy["grouped"]["joint"]
        for pct,entry in plans[pool]["speed"].items():
            for k in ("fixed_gain","tuned_gain"):
                metrics[label+"speed_"+str(pct)+"_"+k+"_ms"] = entry[k]*MS*metrics["later"]/len(turns)
    out["hpi"] = direct_turns(data,turns,lookup,plans,metrics)
    out["pi_curve"] = d.CP.DMA["pi"]
    return out


def evaluate(data, workers, check):
    global d, HEADS, EXPECTED, hpi, HISTORY
    d = ModuleType("codesign.event_sim.haidass_decode_reissue")
    sys.modules[d.__name__] = d
    d.__package__ = "codesign.event_sim"
    exec(compile(data.pop("d_source"), "<.192>", "exec"), vars(d))
    d.configure(data)
    hpi = ModuleType("codesign.event_sim.haidass_hpi_propagation")
    sys.modules[hpi.__name__] = hpi
    hpi.__package__ = "codesign.event_sim"
    exec(compile(data.pop("h_source"), "<.212>", "exec"), vars(hpi))
    hpi.d,hpi.RECEIPT,hpi.WITNESSES = d,data["physical"],data["witnesses"]
    HISTORY = {(v["pool"],v["live"]):v for v in data["propagated"]}
    HEADS,plans = {},{}
    EXPECTED = {(v["pool"],v["live"]):v for v in data["expected"]}
    for pool in POOLS:
        src,_,_,_,compiled = d.program(pool,39)
        parts,_,_ = d.simulate(compiled,d.ARMS["sparse"])
        HEADS[pool],_ = extract(src,parts)
        plans[pool] = candidates(HEADS[pool])
    jobs = [key for key in EXPECTED if not check or key[1]==39]
    with get_context("fork").Pool(workers) as executor:
        rows = executor.map(worker,jobs,chunksize=1)
    if check:
        return {v["pool"]:dict(epoch=v["epoch"],wall=v["wall"],
                target=plans[v["pool"]]["arms"]["grouped64"]) for v in rows}
    return compose(data,rows,plans)


def main():
    from . import haidass_qkv_reuse as q, haidass_decode_reissue as ref
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    root = (Path(__file__).resolve().parents[3]/q.ROOT).parents[2]
    project = root/ref.WORKSPACE
    old = json.loads((project/"score.json").read_text())
    require((old["work"],old["hz"]) == (ref.WORK,HZ), "predecessor identity")
    from . import haidass_hpi_propagation as prior
    receipt = json.loads((project/"physical/score.json").read_text())
    propagation = json.loads((project/"physical/propagation/score.json").read_text())
    require(receipt["rom_zhash"]==propagation["rom_zhash"]==prior.PIN and
            receipt["hz"]==propagation["hz"]==HZ and propagation["work"]==prior.WORK and
            receipt["terminal"]=="HPI,END,mode=image_c,cases=28,errors=0,restored=1",
            "changed HPI evidence")
    turn = root/"prefill/reuse/checkpoints/turn"
    sys.path.insert(0,str(turn))
    import turn as t
    data = t.prepare(turn)
    data.update(d_source=Path(ref.__file__).read_text(), predecessor=old["turns"],
                h_source=Path(prior.__file__).read_text(), propagated=propagation["schedules"],
                h_turns=propagation["turns"],physical=receipt["details"],witnesses=old["witnesses"],
                expected=[{k:v[k] for k in ("pool","live","traffic")}|
                          {"sparse":v["arms"]["sparse"]} for v in old["schedules"]])
    result = t.r.remote(data,args.workers,args.check,entry=Path(__file__))
    if args.check:
        print(json.dumps(result))
    else:
        dest = project/"head"
        dest.mkdir(exist_ok=True)
        (dest/"score.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({p:result["headline"][p]["grouped64"] for p in POOLS}))


if __name__ == "__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.220
