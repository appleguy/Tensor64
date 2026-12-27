"""Explain the longer-first transfers and predict the next matched PI fixtures.

The receipt has no raw SD clock. HEAD constrains visibility. The prospective
replay fits guest work and gaps on other geometries, leaving media untouched.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from . import v6_pi_lookahead as look
from .v6_depth_diagnosis import host_prior, verdict
from .v6_handoff_decisions import head_bracket
from .v6_schedule import BANDS, BUNDLE, IDLE_COUNT, MS, profiles
from .v6_rank_handoff import read

ORDER = ("b33_0","r33_1","t33_2","b43_3","r43_4","t43_5",
         "t43_6","r43_7","b43_8","t33_9","r33_10","b33_11")
REDUCE = ("carry","consume")
PREFIX = (0, 1, 1, 2, 2, 3, 3)


def inputs(root):
    folder = root/"console-cycle-20261227/search/lookahead"
    archive = read(folder/"bench/measured/comparison.json")
    cases = archive["cases"]
    if (archive["mode"] != "image_c" or not archive["timing_usable"] or
            [c["case"] for c in cases] != list(look.ORDER)):
        raise ValueError("wrong prior capture")
    donors = profiles(read(root/"chain-resident-watch-measured/comparison.json"),
                      read(root/"chain-resident-measured/comparison.json"))
    return folder, cases, donors


def placement(folder, depths):
    pages = read(folder.parent/"depth/freeze.json")["pages"]
    return tuple(tuple(p["cart"] for p in pages
                       if p["label"][0] == rank and p["page"] < h)
                 for rank,h in zip("ABCD",depths))


def operations(c):
    """Actual disjoint guest intervals. Carry includes the concurrent consumer."""
    events = []
    carried = set()
    for p in c["transfers"]:
        i = p["index"]
        if "launch_lo" in p:
            before = p["nested_band"]
            carried.add(before)
            if before != i-1 or not p["launch_lo"] <= c["consumer_spans"][before]["start"] < p["end"]:
                raise ValueError("wrong nested consumer")
            events.append((p["launch_lo"], p["end"], "carry", before, p["bytes"]))
        else:
            events.append((p["start"], p["end"], "sync", i, p["bytes"]))
    for i,p in enumerate(c["consumer_spans"]):
        if i not in carried:
            events.append((p["start"],p["end"],"consume",i,0))
    for i,p in enumerate(c["gate_spans"]):
        events.append((p["start"],p["end"],"gate",i,0))
    for i,p in enumerate(c["publications"]):
        events.append((p["start"],p["end"],"post",i,p["jobs"]))
    for p in c["poll_spans"]:
        events.append((p["lo"],p["hi"],"poll",p["reason"],0))
    end = 0
    prior = "begin"
    gaps = 0
    for lo,hi,kind,key,n in sorted(events):
        if lo < end or hi < lo:
            raise ValueError("overlapping exclusive intervals")
        gap = lo-end
        gaps += gap
        yield prior,kind,key,n,gap,hi-lo
        prior = key if kind == "poll" else kind
        end = hi
    if gaps + c["total_count"]-end != c["unmarked_count"]:
        raise ValueError("ledger does not close")
    yield prior,"end",0,0,c["total_count"]-end,0


class Host:
    """Estimate event boundaries, never a target's reads, launch IDs or retries."""
    def __init__(self, cases, hold):
        samples = defaultdict(list)
        self.ids = []
        for c in cases:
            if tuple(c["landed_pages"]) == hold:
                continue
            self.ids.append(c["case"])
            long = c["case"][0] == "l"
            for prev,op,k,n,gap,span in operations(c):
                # Inter-event gaps from the guest include the wait request
                # before idle polls. Each simulated retry prices that gap once.
                event = k if op == "poll" else op
                samples["gap",prev,event].append(gap)
                samples["gap",event].append(gap)
                samples["time",op,k,n].append(span)
                samples["time",op,k].append(span)
                samples["time",op].append(span)
                if op in REDUCE:
                    samples["work",long,op,k].append(span)
                    samples["work",long,k].append(span)
                    samples["work",k].append(span)
                elif op == "sync":
                    samples["sync",n].append(span)
                elif op == "post":
                    samples["post",n].append(span)
        self.table = {key:round(median(vals)) for key,vals in samples.items()}

    def price(self, prev, op, k, n, long):
        t = self.table
        event = k if op == "poll" else op
        gap = t.get(("gap",prev,event), t["gap",event])
        if op in REDUCE:
            span = t.get(("work",long,op,k),t.get(("work",long,k),t["work",k]))
        elif op == "sync":
            span = t.get(("sync",n),0)
        elif op == "post":
            span = t.get(("time",op,k,n),t.get(("post",n),t["time",op,k]))
        else:
            span = t["time",op,k]
        return gap,span,event


def media(service, depths, ends):
    """Forward recurrence on donor DAT with actual or hypothetical publications."""
    pos = 0
    visible, source = {}, {}
    raw = 0
    for j,tail in enumerate(ends):
        rank = PREFIX[j]
        offset = 6-depths[rank] if j and j%2 == 0 else 0
        limit = 10-depths[rank] if j%2 == 0 else 6-depths[rank]
        for job in range(offset,limit):
            k = rank*10+job
            if not pos or tail >= raw+service.gaps[k]:
                start,active = tail,j
            else:
                start = raw+service.gaps[k]
            raw = start+service.dat[k]
            pos += 1
            visible[pos] = raw+service.visibility
            source[pos] = active
    return visible,source


def replay(service, depths, host, mask, *, retries=True, trace=None, slots=None):
    """Replay the guest loop with timing from other depth cases.

    At each entry the PI is idle. Re-evaluate release after an idle read
    and after a synchronous partial piece. Only the previous completed read
    can enable an action. Reads are sampled at their predicted midpoint.
    """
    starts,bands = look.geometry(depths,slots)
    now = seen = 0
    prev = "begin"
    ack = [0]*4
    pending = {}
    ends, posts, polls, carries, high = [],[],[],[],[]
    counts = Counter()
    visible = []

    def spend(op,k,n=0,long=False):
        nonlocal now,prev
        gap,span,prev = host.price(prev,op,k,n,long)
        if op == "sync" and not span:
            span = service.pi[n] if n in service.pi else look._price_pi(n)
        now += gap + span
        counts["gaps"] += gap
        counts[op] += span
        if trace is not None:
            trace["intervals"].append((op,k,gap,now-span,now))
        return now-span

    def post(i,n):
        nonlocal visible
        j = len(ends)
        r = PREFIX[j]
        if j:
            if seen < min(starts[r-1]+8,starts[r]) or ack[r-1] < (1424 if j%2 else BUNDLE):
                raise ValueError("premature overwrite")
        lo = spend("post",j,n)
        posts.append(dict(band=i,head=seen+8,ack=ack[r-1] if r else 0,start=lo,end=now,jobs=n))
        ends.append(now)
        visible = list(media(service,depths,ends)[0].values())
        if len(visible) != sum(p["jobs"] for p in posts):
            raise ValueError("publication mismatch")

    def publish(i):
        j = len(ends)
        if j == 7:
            return
        r = PREFIX[j]
        if j%2 and ack[r-1] >= 1424 and seen >= min(starts[r-1]+8,starts[r]):
            post(i,6-depths[r])
        if len(ends)%2 == 0 and ack[r-1] == BUNDLE:
            post(i,4)

    def poll(reason):
        nonlocal seen
        if seen < len(visible):
            lo = spend("poll",reason)
            seen = bisect_right(visible,(lo+now)//2,lo=seen)
            polls.append((lo,now,seen+8,reason))
            counts["idle_reads"] += int(reason == "idle")

    def join(i,part,carry):
        r = i//BANDS
        addr,size,dest,offset = bands[i][1][part]
        if seen < bands[i][0] or offset < ack[r] or offset in pending:
            raise ValueError("PI fence or re-use")
        if carry:
            carries.append(i)
            if part:
                high.append(i)
            lo = spend("carry",i-1,size,bool(mask>>r&1))
        else:
            lo = spend("sync",i,size)
        pending[offset] = offset+size//512
        while ack[r] in pending:
            ack[r] = pending.pop(ack[r])
        if trace is not None:
            trace["pi"].append(dict(band=i,part=part,slot=i%2,dest=dest,cart=addr,bytes=size,carry=carry,
                                    head=seen+8,need=bands[i][0]+8,issue=lo,joined=now,ack=ack[r]))
        poll("join" if carry else "pi")

    post(0,10-depths[0])
    done = None
    for i,(need,parts) in enumerate(bands):
        r,b = divmod(i,BANDS)
        publish(i)
        while seen < need:
            if seen == len(visible):
                raise ValueError("unpublished dependency")
            poll("idle")
            if retries:
                publish(i)
        for k in range(len(parts)):
            if k != done:
                join(i,k,False)
                if retries and k+1<len(parts) and done is None:
                    publish(i)
        if pending:
            raise ValueError("consumer saw a hole")
        done = None
        if b+1<BANDS and seen >= bands[i+1][0]:
            nxt = bands[i+1][1]
            done = int(bool(mask>>r&1) and len(nxt)==2 and nxt[1][1]>nxt[0][1])
            join(i+1,done,True)
        else:
            spend("consume",i,0,bool(mask>>r&1))
            poll("consume")
        if b==15:
            spend("gate",r)
    spend("end",0)
    if ack != [BUNDLE]*4 or seen != starts[-1] or len(posts)!=7:
        raise ValueError("incomplete replay")
    if trace is not None:
        trace.update(reads=polls,posts=posts)
    return dict(wall=now,posts=posts,carried=carries,high=high,counts=counts,
                last_head=polls[-1][1],tail=now-polls[-1][1])


def forecast(root, traces=None):
    folder,cases,donors = inputs(root)
    choices = read(folder/"selected.json")["masks"]
    historic = read(folder/"mask_freeze.json")
    rows = []
    for i,label in enumerate(ORDER):
        a,b = int(label[1]),int(label[2])
        depth = (a,b,0,0)
        code = 125*a+25*b
        name = f"A{a}B{b}"
        host = Host(cases,depth)
        donor = donors[int(i>=6)]
        tag = label[0]
        mask = {"b":0,"r":8,"t":choices[code]}[tag]
        trace = None if traces is None else traces.setdefault(label,dict(pi=[],intervals=[]))
        run = replay(donor,depth,host,mask,trace=trace,slots=placement(folder,depth))
        old = historic["host"][donor.name][name]
        early = old["current"]["conditional_combined"] - old["current"]["conditional_wall"]
        # Existing matched initial-choice allowance. Pay the incremental
        # indexed read separately, before any demand media is published.
        fee = 256 if tag=="t" else 0
        rows.append(dict(case=label,code=code,mask=mask,profile=donor.name,train=host.ids,
                         lookup=fee,early=early,combined=run["wall"]+early+fee,**run))
    pairs = {}
    for key in ("33","43"):
        pairs[key] = {}
        for tag in ("r","t"):
            delta = []
            for group in (rows[:6],rows[6:]):
                match = {r["case"][0]:r for r in group if r["case"][1:3]==key}
                delta.append(match["b"]["combined"]-match[tag]["combined"])
            pairs[key][tag] = dict(count=delta,mean=mean(delta),ms=mean(delta)*MS)
    return dict(cases=rows,pairs=pairs,scope="Count. Hold both passes and both policies of the target depths out of guest fitting. "
                "DAT and gaps from prior K144 donors. Differential fee of 256 Count on t only, outside demand wall. "
                "Absolute combined uses prior depth early duration. Dispatch on loop re-entry.")

def timeline(c, pred):
    """Compare at the actual poll, and condition on each observed publication.

    Relative demand IDs are translated by eight only at the receipt boundary.
    The raw visibility prediction stays on the original service donor.
    """
    points = []
    polls = c["poll_spans"]
    pi = c["transfers"]
    for j in (1,3,5):
        p = c["publications"][j]
        q = pred["posts"][j]
        prev = next(
            t for t in reversed(polls) if t["hi"] <= p["start"])
        before = next(t for t in reversed(pi) if t["end"] <= prev["lo"])
        if prev["head"] != p["head"] or p["ack_sectors"] < 1424:
            raise ValueError("missing observed release")
        need = p["first"] - (2 if j==5 else 0)
        seen_at = next(t for t in polls if t["head"]>=need)
        if prev["head"] < need:
            raise ValueError("short outgoing list")
        first = next(t for t in pred["reads"] if t[2]+8>=need)
        next_pi = next(t for t in pred["pi"] if t["issue"] >= first[1])
        intervening = [[t["band"],t["part"],t["issue"],t["joined"]] for t in pred["pi"]
                       if first[1] <= t["issue"] < q[5]]
        points.append(dict(rank=PREFIX[j],need=need,
            guest=dict(post=p,last_pi=[before["index"],before["part"],before["end"]],
                       permit_read=[seen_at["lo"],seen_at["hi"],seen_at["head"],seen_at["reason"]],
                       read=[prev["lo"],prev["hi"],prev["head"],prev["reason"]],
                       gap=p["end"]-seen_at["hi"]),
            predicted=dict(post=[q[0],q[1]+8,q[2],q[3]+8,*q[4:]],
                           permit_read=[first[0],first[1],first[2]+8],
                           pi_after_read=next_pi["band"],intervening=intervening,gap=q[6]-first[1]),
            read_shift=seen_at["hi"]-first[1],
            dispatch_shift=(p["end"]-seen_at["hi"])-(q[6]-first[1]),
            post_shift=p["end"]-q[6]))
    return points


def gates(c, pred, service):
    """Prove the observed carries from the last completed reads.

    The donor visibility model sees the guest calendar in two separate steps.
    Uncertain observations straddling the modeled edge receive no credit.
    """
    d = tuple(c["landed_pages"])
    _,bands = look.geometry(d,None)
    cuts = [p["end"] for p in c["publications"]]
    ref,src = media(service,d,[p[-1] for p in pred["posts"]])
    alt,active = media(service,d,cuts)
    reads = c["poll_spans"]
    brackets = {j:head_bracket(reads,j+8) for j in alt}
    physical,model = defaultdict(list),defaultdict(list)
    for p in c["transfers"]:
        physical[p["index"]].append(p)
    for p in pred["pi"]:
        model[p["band"]].append(p)
    counts = Counter()
    changed,unexplained = [],[]
    for i,(need,_) in enumerate(bands):
        if i%BANDS==0:
            continue
        t = physical[i][0]
        actual = "launch_lo" in t
        cut = t.get("launch_lo", c["consumer_spans"][i-1]["start"])
        p = next((q for q in reversed(reads) if q["hi"]<=cut),None)
        head = p["head"] if p else 8
        if (head >= need+8) != actual:
            raise ValueError("guest carry fence")
        if physical[i-1][-1]["end"] > cut:
            raise ValueError("overlap before preceding join")
        old = model[i][0]["overlap"] != "sync"
        if need==0:
            if not old:
                raise ValueError("missed hot carry")
            counts["hot"] += 1
            continue
        counts["tested"] += 1
        v1 = verdict(p,ref[need],actual)
        v2 = verdict(p,alt[need],actual)
        counts["base_wrong"] += old!=actual
        counts["poll_"+v1] += 1
        counts["post_"+v2] += 1
        if old!=actual or v2!="match":
            row = dict(band=i, need=need+8, seen=head, actual=actual, predicted=old,
                       read=[p["lo"],p["hi"]], carried_prior_read=p["hi"]<physical[i-1][-1]["end"],
                       poll=v1, post=v2, prior_visible=ref[need], anchored_visible=alt[need],
                       bracket=brackets[need], upper_margin=p["hi"]-alt[need])
            if old!=actual:
                changed.append(row)
            if v2!="match":
                unexplained.append(row)
    terminal = max(alt)
    if terminal+8 != c["handoff"]["timing"]["end_head"]:
        raise ValueError("terminal HEAD")
    delta = dict(publish=alt[terminal]-ref[terminal],
                 poll=(c["d_last_head"]-alt[terminal])-(pred["reads"][-1][1]-ref[terminal]),
                 after=(c["total_count"]-c["d_last_head"])-(pred["ticks"]-pred["reads"][-1][1]))
    if sum(delta.values()) != c["total_count"]-pred["ticks"]:
        raise ValueError("terminal residual")
    return dict(counts=counts,changed=changed,unexplained=unexplained,
                terminal=dict(model_post=src[terminal], actual_anchor=active[terminal],
                              prior_visible=ref[terminal], anchored_visible=alt[terminal],
                              observed_interval=brackets[terminal], delta=delta),
                outside=sum(not brackets[k][0]<=at<=brackets[k][1] for k,at in alt.items()))


def ledger(c, *, through=None):
    """Separate actual idle requests and their bookkeeping, including polling."""
    totals = Counter()
    for _,kind,key,n,gap,span in operations(c):
        if kind == "poll" and key == "idle":
            totals["idle_delay"] += IDLE_COUNT
            totals["retry_gap"] += gap-IDLE_COUNT
            totals["retry_read"] += span
        else:
            totals["other_gap"] += gap
            if kind in REDUCE:
                covered = c["consumer_spans"][key]["count"]
                totals["consume"] += covered
                totals["pi"] += span-covered
            else:
                totals["pi" if kind=="sync" else kind] += span
        if kind == "post" and key == through:
            if sum(totals.values()) != c["publications"][key]["end"]:
                raise ValueError("wrong partial ledger")
            return totals
    if (totals["pi"] != c["exposed_pi_count"] or sum(totals.values()) != c["total_count"]
            or totals["consume"] != c["consumer_count"]):
        raise ValueError("exclusive wall")
    return totals


def to_publication(c,pred,prior,overhead,j):
    """Cumulative forecast versus measured clock through the same publication.

    Unpack the earlier uniform host allowance before comparing consumption.
    Every carried transfer ends after the consumer it encloses.
    """
    band,_,_,_,_,_,end = pred["posts"][j]
    actual = ledger(c,through=j)
    base = Counter()
    base["consume"] = sum(prior.consumer[:band])-band*overhead
    base["gate"] = sum(t for r,t in enumerate(prior.gates) if r*BANDS+15 < band)
    base["post"] = sum(row[-1]-row[-2] for row in pred["posts"][:j+1])
    for p in pred["pi"]:
        if p["joined"] <= end:
            concurrent = prior.consumer[p["band"]-1] if p["overlap"]!="sync" else 0
            base["pi"] += p["joined"]-p["issue"]-concurrent
    base["read"] = sum(hi-lo for lo,hi,_ in pred["reads"] if hi<=end)
    base["host"] = band*overhead
    if c["case"].startswith("l"):
        base["host"] += 128*sum(len(b)==2 for _,b in look.geometry(
            tuple(c["landed_pages"]),None)[1][:band+1])
    base["wait"] = end-sum(base.values())
    if base["wait"]<0 or base["wait"]%IDLE_COUNT:
        raise ValueError("nonintegral idle waits")
    observed = dict(consume=actual["consume"],gate=actual["gate"],post=actual["post"],
                    pi=actual["pi"],read=actual["poll"]+actual["retry_read"],
                    host=actual["other_gap"]+actual["retry_gap"],wait=actual["idle_delay"])
    delta = {k:observed[k]-v for k,v in base.items()}
    return dict(observed=observed,model=base,delta=delta)


def diagnose(root):
    folder,cases,donors = inputs(root)
    score = read(folder/"bench/measured/score.json")
    order = read(folder/"order.json")["host"]
    frozen = read(folder/"freeze.json")["host"]
    old = read(root/"console-cycle-20261227/v6/rank/measured/comparison.json")["cases"]
    rows = {}
    for i,(c,label,summary) in enumerate(zip(cases,order["cases"],score["rows"],strict=True)):
        name = c["case"]
        d = tuple(c["landed_pages"])
        mask = 15 if name[0]=="l" else 0
        j = int(i>=6)
        svc = donors[j]
        if name != label["case"] or summary["case"]!=name or summary["times"]["wall"]!=c["total_count"]:
            raise ValueError("comparison order")
        hist = frozen[svc.name][label["arm"]]["long" if mask else "current"]
        models, prices = host_prior(old[j+4],svc)
        prior = models["phase"]
        if mask:
            pred = hist
        else:
            pred = look.simulate(prior,d,look.Policy(),detail=True,slots=placement(folder,d),
                                 redispatch=False)
        if pred["ticks"] != hist["ticks"] or pred["ticks"] != label["wall"]:
            raise ValueError("need original dispatch clock")
        host = Host(cases,d)
        ref = replay(svc,d,host,mask,retries=False)
        full = replay(svc,d,host,mask)
        clocks = {k:to_publication(c,pred,prior,prices["outside_per_band"],v)
                  for k,v in zip("BCD",(1,3,5))}
        rows[name] = dict(observed=c["total_count"],early=c["early_count"],ledger=ledger(c),
                          through=clocks,
                          prior=pred["ticks"],posts=timeline(c,pred),
                          decisions=gates(c,pred,svc), train=host.ids, once=ref,loop=full)
    actual = {c["case"]:c for c in cases}
    pairs = defaultdict(list)
    for key, group in score["pairs"].items():
        for match in group["repeats"]:
            a,b = rows[match["control"]],rows[match["long"]]
            left,right = a["ledger"],b["ledger"]
            delta = {k:left[k]-right[k] for k in left.keys()|right.keys()}
            if sum(delta.values())!=match["delta"]["wall"]:
                raise ValueError("disjoint buckets disagree")
            terms = [x["decisions"]["terminal"]["delta"] for x in (a,b)]
            terms = {k:terms[0][k]-terms[1][k] for k in terms[0]}
            c0,c1 = (r["through"]["C"]["delta"] for r in (a,b))
            control,long = actual[match["control"]],actual[match["long"]]
            nested = [p["nested_band"] for p in long["transfers"]
                      if p["part"] == 1 and "nested_band" in p]
            costs = {band:long["consumer_spans"][band]["count"] -
                     control["consumer_spans"][band]["count"] for band in nested}
            pairs[key].append(dict(control=match["control"],long=match["long"], delta=delta,
                                   high_consumer_extra=costs,
                                   to_c={k:c0[k]-c1[k] for k in c0},
                                   observed=a["observed"]-b["observed"],prior=a["prior"]-b["prior"],
                                   once=a["once"]["wall"]-b["once"]["wall"],
                                   loop=a["loop"]["wall"]-b["loop"]["wall"], error=terms))
    metrics = dict(cases=len(rows))
    for method in ("observed","prior","once","loop"):
        for key, pair in pairs.items():
            metrics[key+"_"+method] = mean(p[method] for p in pair)
        metrics[method+"_mae"] = mean(abs(p[method]-p["observed"]) for pair in pairs.values() for p in pair)
    metrics.update(sum((Counter(x["decisions"]["counts"]) for x in rows.values()),Counter()))
    extra = [v for pair in pairs.values() for p in pair for v in p["high_consumer_extra"].values()]
    metrics.update(high=len(extra),high_positive=sum(v>0 for v in extra),
                   high_median=median(extra),high_sum=sum(extra))
    return dict(metrics=metrics,pairs=pairs,rows=rows)


def redispatch(root):
    """Change just dispatch in the two archived clocks on the completed benchmark."""
    folder,cases,donors = inputs(root)
    old = read(root/"console-cycle-20261227/v6/rank/measured/comparison.json")["cases"]
    order = read(folder/"order.json")
    score = read(folder/"bench/measured/score.json")
    rows, pairs, metrics = {}, {}, {}
    for i,c in enumerate(cases):
        name = c["case"]
        j = int(i>=6)
        d = tuple(c["landed_pages"])
        policy = look.POLICIES["long" if name.startswith("l") else "current"]
        svc = donors[j]
        prior = host_prior(old[j+4],svc)[0]["phase"]
        row = rows[name] = dict(observed=c["total_count"],depths=d,profile=svc.name)
        for clock,s in (("frozen",svc),("host",prior)):
            prev = order[clock]["cases"][i]
            if (prev["case"],prev["profile"]) != (name,svc.name):
                raise ValueError("archive order changed")
            run = look.simulate(s,d,policy,slots=placement(folder,d),detail=True,redispatch=True)
            row[clock] = dict(original=prev["wall"],**run)
    for clock in ("frozen","host"):
        by_depth = pairs[clock] = defaultdict(list)
        for key,group in score["pairs"].items():
            for p in group["repeats"]:
                a,b = rows[p["control"]],rows[p["long"]]
                delta = a["observed"] - b["observed"]
                if delta != p["delta"]["wall"]:
                    raise ValueError("mismatched pair")
                by_depth[key].append(dict(control=p["control"],long=p["long"],observed=delta,
                                          original=a[clock]["original"]-b[clock]["original"],
                                          retry=a[clock]["ticks"]-b[clock]["ticks"]))
        for k in ("original","retry"):
            metrics[clock+"_"+k+"_mae"] = mean(abs(p[k]-p["observed"])
                                               for ps in by_depth.values() for p in ps)
            for key,ps in by_depth.items():
                metrics[clock+"_"+key+"_"+k] = mean(p[k] for p in ps)
    return dict(metrics=metrics,pairs=pairs,rows=rows,
                scope="Count from demand start. Shared simulator events use demand-relative HEAD "
                      "and first job, add 8 for guest IDs. Only redispatch changed from order.json.")


def events(root):
    traces = {}
    result = forecast(root,traces)
    folder = root/"console-cycle-20261227/search/lookahead/diagnosis"
    if result != read(folder/"forecast.json"):
        raise ValueError("trace does not reproduce the archived forecast")
    return dict(cases=traces,scope="Count from demand start. HEAD includes eight early jobs. "
                "Intervals are [kind, key, preceding gap, start, end]. Carry encloses the previous "
                "consumer through join. The initial post has no preceding ACK. Lookup is outside.")


def mask_prices(root):
    """Price the locked b/r/t treatments with the shared clocks and guest loop."""
    folder,_,donors = inputs(root)
    old = read(root/"console-cycle-20261227/v6/rank/measured/comparison.json")["cases"]
    archived = read(folder/"mask_freeze.json")
    forecast_rows = read(folder/"diagnosis/forecast.json")["cases"]
    rows,pairs,metrics = {},{},{}
    for i,(label,case) in enumerate(zip(ORDER,forecast_rows,strict=True)):
        a,b = int(label[1]),int(label[2])
        key = f"A{a}B{b}"
        d = (a,b,0,0)
        j = int(i>=6)
        svc = donors[j]
        host = host_prior(old[j+4],svc)[0]["phase"]
        if (label,svc.name) != (case["case"],case["profile"]):
            raise ValueError("forecast order")
        tag = {"b":"current","r":"last","t":"selected"}[label[0]]
        mask,fee = case["mask"],case["lookup"]
        policy = look.Policy(longer=True,test=128,rank_mask=mask) if mask else look.Policy()
        row = rows[label] = dict(depths=d,profile=svc.name,mask=mask,code=case["code"],
                                 lookup=fee,early=case["early"],forecast=case["combined"])
        for clock,s in (("frozen",svc),("host",host)):
            prior = archived[clock][svc.name][key][tag]
            if (mask,fee) != (prior["rank_mask"],prior["lookup"]):
                raise ValueError("changed policy or price")
            run = look.simulate(s,d,policy,slots=placement(folder,d),detail=True,redispatch=True)
            row[clock] = dict(original=prior["ticks"]+fee+case["early"],
                              combined=run["ticks"]+fee+case["early"],**run)
    for key in ("33","43"):
        pairs[key] = {}
        for method in ("r","t"):
            deltas = defaultdict(list)
            for block in (ORDER[:6],ORDER[6:]):
                match = {label[0]:rows[label] for label in block if label[1:3]==key}
                base,trial = match["b"],match[method]
                deltas["forecast"].append(base["forecast"]-trial["forecast"])
                for clock in ("frozen","host"):
                    for field in ("original","combined"):
                        deltas[clock+"_"+field].append(base[clock][field]-trial[clock][field])
            pairs[key][method] = deltas
            for field,values in deltas.items():
                metrics[f"{key}_{method}_{field}"] = mean(values)
    return dict(metrics=metrics,pairs=pairs,rows=rows,
                scope="Count. forecast is the unchanged held-out estimate. Each clock reports "
                      "original vs combined with redispatch. Positive baseline minus treatment "
                      "saves time. Shared events relative to demand, add 8 to HEAD and first job. "
                      "Common early duration, t alone pays 256 Count outside demand.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    modes = dict(freeze=forecast,diagnose=diagnose,redispatch=redispatch,events=events,
                 masks=mask_prices)
    cli.add_argument("mode",choices=modes)
    args = cli.parse_args()
    result = modes[args.mode](args.root)
    print(json.dumps(result,separators=(",",":")))

# Author · tensor64-sim · Codex GPT-6.3 Astra Extra High · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.11.9.5
