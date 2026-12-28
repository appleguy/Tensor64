"""HVP measured nine-band substitution and causal transfer to the complete W8 readout."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from statistics import mean, median
import sys
from types import ModuleType

WORK = "trial-dlq.12.45.24.242"
PIN = "e20c1ce08df73407ffe0f62abbc2189d6cffbf6d1b18d9c2715d7510bd8e6f06"
HZ = 46_875_000
MS = 1000/HZ
N = 288
BAND = 66048
POOLS = ("held","split")
MASK = (1<<32)-1


def require(ok, why):
    if not ok:
        raise ValueError(why)


def elapsed(end, start):
    delta = (end-start)&MASK
    require(delta<1<<31, "noncausal clock")
    return delta


@dataclass(frozen=True)
class Wave:
    """Times relative to the observed current-band ready1."""
    wire: int
    submit: int
    flush: int
    wait: int
    done: int
    inv: int
    f0: int
    f1: int
    end: int
    ready: int
    width: int
    issue: int

    @property
    def fold(self):
        return self.f1-self.f0

    def adjust(self,pct,lag=0):
        """A slower fold can consume slack up to the last observed SP wait."""
        if not self.fold:
            return self
        delta = (self.fold*pct+99)//100
        if self.f0>=self.inv:
            return replace(self,f1=self.f1+delta,end=self.end+delta)
        wait = self.wait+delta
        shift = max(0,wait+lag-self.done)
        return replace(self,f1=self.f1+delta,wait=wait,done=self.done+shift,
                       inv=self.inv+shift,end=self.end+shift)


def profiles(row):
    """Preserve coupled within-case clocks, including the actual pump calls."""
    bands,tail = row["bands"],row["tail"]
    overlap = row["arm"]=="p"
    series,quantum,issues = [],[],[]
    entered = elapsed(bands[0]["ready1"],row["wall0"])
    drained = elapsed(tail["ready0"],bands[-1]["f0"]) if overlap else 0
    pinned = entered+drained+row["clear"]
    exposed = 0
    require(len(bands)==9 and len(row["pi"])==14, "window geometry")
    for i,w in enumerate(bands):
        origin = w["ready1"]
        nxt = bands[i+1] if i<8 else tail
        pi = [p for p in row["pi"] if p["band"]==i+1]
        require(len(pi)==(2 if i%2==0 else 1), "wrong split")
        for j,p in enumerate(pi):
            if p["saw_busy"]:
                width = elapsed(p["idle"],p["busy_lo"])
                if width<=1024:
                    quantum.append(width)
            if j:
                issues.append(elapsed(p["len1"],pi[j-1]["idle"]))
        f = bands[i-1] if i and overlap else None if overlap else w
        at = lambda x: elapsed(x,origin)
        end = at(nxt["ready0"])-drained*int(i==8)
        remaining = max(0,at(pi[-1]["idle"])-at(nxt["ready0"]))
        ready = nxt["ready"]-remaining
        v = Wave(at(pi[0]["len1"]),at(w["submit"]),at(w["flush"]),at(w["wait"]),
                 at(w["done"]),at(w["inv"]),at(f["f0"]) if f else 0,
                 at(f["f1"]) if f else 0,end,ready,len(pi),pi[0]["issue"])
        require(0<v.wire<v.submit<v.flush<=v.wait<v.done<v.inv<=v.end and ready>=0,
                "bad queue boundary")
        if f:
            require((v.flush<v.f0<v.f1<v.wait if overlap else v.inv<v.f0<v.f1<=end),
                    "misplaced fold")
        series.append(v)
        pinned += v.end+v.ready+remaining
        exposed += remaining
    require(pinned==row["wall"], "measured wall partition")
    require(quantum and len(issues)==5,"missing reissue observations")
    return dict(waves=series,p=overlap,enter=entered,drain=drained,clear=row["clear"],
                last_fold=elapsed(bands[-1]["f1"],bands[-1]["f0"]) if overlap else 0,
                # Charge a complete observed short poll bracket after the
                # modeled wire. A long gap during a fold is separate.
                probe=round(median(quantum)),rearm=round(median(issues)),
                exposed=exposed,wall=pinned,id=row["id"])


def poll(w,ready,probe,rearm,inner=False):
    """First modeled observation followed by an optional successor issue.

    No poll is allowed inside queue submission or cache invalidation.
    The conservative path uses fold boundaries only. The optional estimate
    includes four interior sites, with one equal interval for scale work.
    """
    sites = [(w.flush,w.f0 if w.fold and w.f0<w.wait else w.wait)]
    if w.fold:
        sites.append((w.f0,w.f1))
        if inner:
            sites.extend((w.f0+w.fold*i//5,w.f1) for i in range(1,5))
        if w.f1<w.wait:
            sites.append((w.f1,w.wait))
    if w.fold and w.f0>w.inv:
        sites.append((w.inv,w.f0))
    candidates = [t+probe for t,limit in sites if ready<=t and t+probe+rearm<=limit]
    spin = max(w.wait,ready)+probe
    if spin+rearm<=w.done:
        candidates.append(spin)
    # After invalidate, pump either at the serial finish exit or the
    # pipeline exit. If a wire outlasts work, ready() continues to poll.
    exit_at = w.f1 if w.fold and w.f1>w.inv else w.inv
    return min(candidates+[max(exit_at,ready)+probe])


def service(w,pi,probe,rearm,*,wire_pct=100,inner=False):
    """Advance a single next-band FIFO behind a paid CPU reservation."""
    t = w.wire
    wired = 0
    for i,p in enumerate(pi):
        duration = (p.wire*wire_pct+99)//100
        require(duration>0, "invalid transfer")
        wired += duration
        fee = rearm if i+1<len(pi) else 0
        t = poll(w,t+duration,probe,fee,inner)+fee
    require(len(pi)<=3, "unexpected transfer fragmentation")
    return (t if pi else 0),wired


def packets(head):
    """A read may carry a prefix of the next band across a shared PI cut."""
    result = defaultdict(list)
    for p in head.pieces:
        require(p.size<=BAND and p.available==2*(p.lo//BAND), "changed wire ordering")
        result[p.lo//BAND].append(p)
    for b in range(1,N):
        parts = result[b]
        require(parts and parts[-1].end>=(b+1)*BAND and parts[-1].end<(b+2)*BAND,
                "wrong lookahead horizon")
    return result


def lease(head,active,retired,parts):
    """Even reserving each destination at wave entry must fit."""
    for p in parts:
        require(p.release<=2*retired, "reader still live")
        for b in range(p.lo//BAND,(p.end-1)//BAND+1):
            if b not in active:
                addr = head.bands[b][1]
                require(head.ring<=addr<=head.ring+524288-BAND and
                        all(abs(addr-head.bands[j][1])>=BAND for j in active),
                        "overwrote an outstanding score band")
                active.add(b)


def wave_for(model,i,width):
    """Same case and split class. Cycle the original four steady exemplars."""
    if not i:
        return model["waves"][0]
    choices = [w for w in model["waves"][1:] if w.width==min(2,max(width,1))]
    return choices[((i-1)//2)%len(choices)]


def simulate(head,model,*,exact=False,wire_pct=100,fold_pct=0,inner=False,shared=False):
    """Read zero is already paid. Drain exactly once at each actual boundary."""
    p = model["p"]
    groups = packets(head)
    first = 9 if exact else 0
    active = {first}
    if shared:
        require(not exact and head.pieces[0].lo>BAND, "bad prompt join")
        active.add(1)
    retired = first
    totals = Counter(entry=model["wall"] if exact else model["enter"])
    peak = len(active)
    for i in range(first,N):
        require(i in active and retired>=i-1, "raw plane overwrite")
        parts = groups[i+1] if i+1<N else []
        lease(head,active,retired,parts)
        peak = max(peak,len(active))
        w = wave_for(model,i,len(parts))
        if not parts:
            # No extra PI launch at the last band. Keep the ordinary loop
            # and queue overhead but remove the measured register writes.
            keys = ("wire","submit","flush","wait","done","inv","f0","f1","end")
            w = replace(w,**{k:getattr(w,k)-w.issue for k in keys})
        if exact and p and i==first:
            # The measured window already retired F8. W9 still uses a
            # steady launch and a real wait, with no late second fold.
            first_wave = model['waves'][0]
            w = replace(w,f0=0,f1=0,wait=w.flush+first_wave.wait-first_wave.flush)
        original_end = w.end
        w = w.adjust(fold_pct,min(model["probe"],w.done-w.wait))
        beyond_wait = w.end-original_end if p else w.fold
        expected = i-1 if p else i
        require(bool(w.fold)==(expected>=first),"duplicate or missing fold")
        seen,wired = service(w,parts,model["probe"],model["rearm"],
                             wire_pct=wire_pct,inner=inner)
        if w.fold:
            require(retired==expected, "out-of-order score")
            active.remove(retired)
            retired += 1
        extra = max(0,len(parts)-2)*(model["probe"]+model["rearm"])
        # The one three-wire prompt packet has no measured template.
        # Reserve its extra issue in full even if SP service could cover it.
        totals.update(cpu=w.end+extra,ready=w.ready,late=max(0,seen-w.end-extra),
                      extra_issue=extra,late_count=int(seen>w.end+extra),wires=len(parts),wired=wired,
                      commands=1,folds=int(bool(w.fold)),fold=w.fold,wait=w.done-w.wait,
                      nested=w.fold-beyond_wait,exposed_fold=beyond_wait)
    if p:
        require(retired==N-1, "wrong exit")
        extra = (model["last_fold"]*fold_pct+99)//100
        fold = model["last_fold"]+extra
        totals.update(folds=1,fold=fold,exposed_fold=fold,drain=model["drain"]+extra)
        active.remove(retired)
        retired += 1
    require(totals["nested"]+totals["exposed_fold"]==totals["fold"],"fold accounting")
    require(retired==N and not active and totals["commands"]==totals["folds"]==N-first,
            "bad final sample boundary")
    require(totals["wires"]+(14 if exact else 0)==len(head.pieces), "PI gap")
    wall = sum(totals[k] for k in ("entry","cpu","ready","late","drain"))+model["clear"]+head.sample
    return dict(totals,clear=model["clear"],sample=head.sample,peak=peak*BAND,
                wall=wall,anchor=first)


def prepare_head(pool,data):
    old,prior = data["old"],data["prior"]
    src,_,_,_,compiled = d.program(pool,39)
    parts,_,_ = d.simulate(compiled,d.ARMS["sparse"])
    head,epoch = v.extract(src,parts)
    plan = prior["plans"][pool]
    # .236 best ordered exits the same boundary as the HVP guest.
    name = prior["headline"][pool]["best"]
    require(name==("ordered_early" if pool=="held" else "ordered"), "new prior")
    tasks = plan["plans"][name]
    require(len(tasks)==len(head.pieces) and sum(tasks)==574,"changed prior dispatch")
    cpu = c.services(prior["clocks"])
    from itertools import accumulate
    totals,trace = v.execute(replace(head,cpu=cpu,observed=()),head.pieces,
                             tuple(accumulate(tasks)),tax=64,trace=True)
    def at(i):
        return max(trace[i]["done"],trace[i]["host"])
    baseline = plan["calendar"][name]
    seam = None
    if pool=="held":
        require(sum(tasks[:14])==18 and trace[13]["lo"]+trace[13]["size"]==10*BAND,
                "HVP has no closed comparator")
        require(totals["wall"]==baseline["model_only"]["wall"]
                and at(2)==baseline["forecast_window"], "previous HVW not accounted")
        seam = at(13)-at(2)+baseline["observed_window"]
        require(seam+totals["wall"]-at(13)==baseline["wall"], "wrong old window")
    else:
        require(totals["wall"]==baseline["wall"], "changed Split prior")
    require(head.bands==tuple(tuple(b) for b in old["plans"][pool]["bands"]),
            "different staged table")
    return head,epoch,baseline["wall"],seam


def prompt_head(head,plan,packets):
    """Reuse .79 shared prefix through delivery of the final byte of band zero."""
    base = plan["ttft"]
    require(base["requests"]==len(packets) and packets[0]["size"]==65536 and
            packets[1]["issue"]==packets[0]["end"],"changed TTFT prefix")
    lo = BAND+base["shared_bytes"]
    require(lo==packets[0]["size"]+packets[1]["size"], "unpaid prompt bytes")
    prefix = replace(head.pieces[0],issue=0,wire=0)
    pieces = []
    for p in packets[2:]:
        size = p["size"]
        issue,_ = v.price(size)
        release = max(head.bands[b][2] for b in range(lo//BAND,(lo+size-1)//BAND+1))
        pieces.append(v.Piece(lo,size,p["cart"],p["dest"],issue,
                              p["end"]-p["issue"]-issue,release))
        lo += size
    v.geometry(head,(prefix,*pieces))
    require(lo==N*BAND,"prompt coverage")
    old_suffix = base["old_readout"]-base["after_rms_before_join"]
    before,_ = v.execute(head,(prefix,*pieces),v.immediate((prefix,*pieces),head.cpu))
    require(before["wall"]==old_suffix,"unmatched old prompt wall")
    return replace(head,pieces=tuple(pieces),observed=()),old_suffix


def placement(head,receipt):
    require(len(receipt["cuts"])==14 and head.bands[0][:2]==(39228000,7284912),
            "unmatched band zero")
    for index,record in enumerate(receipt["cuts"]):
        packet = head.pieces[index]
        require((packet.cart-38666240,packet.dram,packet.size,packet.lo//BAND)==
                tuple(record[k] for k in ("cart","dest","bytes","band")), "different HVP lease")
    require(head.pieces[13].end==10*BAND, "incomplete preload")


def measured_parts(row):
    """Partition measured wall without double-pricing folds inside W."""
    waves = row["bands"]
    w = sum(elapsed(b["inv"],b["submit"]) for b in waves)
    f = [elapsed(b["f1"],b["f0"]) for b in waves]
    nested = sum(f[:-1]) if row["arm"]=="p" else 0
    outside = sum(f)-nested
    rest = row["wall"]-w-outside
    require(rest>=0 and w>=nested, "unbalanced physical clock")
    return dict(w=w,f_total=sum(f),nested=nested,f_outside=outside,other=rest)


def direct(data,epoch,baseline,seam):
    """Only b39 step 13. Replace .236's whole closed window, including HVW."""
    receipt = data["receipt"]
    request = next(t for t in data["prior"]["turns"] if t["id"]=="b39")
    require((request["prompt"],request["generated"])==(27,16),"wrong request")
    control = request["held"]["prices"]["ordered_early"]["wall"]
    records = []
    for row in receipt["cases"]:
        if row["warmup"]:
            continue
        new = epoch+c.splice(baseline,seam,row["wall"])
        change = row["wall"]-seam
        require(new==epoch+baseline+change,"uncanceled old price")
        records.append(dict(id=row["id"],arm=row["arm"],joint=row["wall"],sample=new,
                            parts=measured_parts(row),
                            b39=control+change,shift=change,cohort_shift_ms=change*MS/64))
    by_id = {r["id"]:r for r in records}
    pairs,components = [],[]
    for pair in receipt["pairs"]:
        left,right = (by_id[j] for j in pair["ids"])
        delta = left["sample"]-right["sample"]
        require((left["arm"],right["arm"])==("s","p") and
                delta==left["b39"]-right["b39"]==pair["wall"], "changed joint delta")
        pairs.append(delta)
        terms = {k:left["parts"][k]-right["parts"][k] for k in ("w","f_outside","other")}
        require(sum(terms.values())==delta,"duplicate observed fold")
        components.append(terms)
    require(len(pairs)==3 and len(records)==6,"wrong HVP sample")
    return dict(epoch=epoch,prior=epoch+baseline,prior_window=seam,
                remaining=baseline-seam,records=records,differences=pairs,paired=median(pairs),
                components=components)


def audit_model(head,row,model):
    """Quantify where old wire service conflicts with the new observation bounds.

    A first idle is an upper limit on completion. After a busy sample we
    also have a lower limit. No inferred bus completion is called observed.
    """
    samples = []
    for part,item in zip(head.pieces[:14],row["pi"],strict=True):
        lo = elapsed(item["busy_lo"],item["len1"]) if item["saw_busy"] else 0
        hi = elapsed(item["idle"],item["len1"])
        require(0<=lo<hi and part.lo//BAND==item["band"], "bad PI observation")
        samples.append(dict(size=part.size,old=part.wire,lower=lo,upper=hi,
                            short=max(0,lo-part.wire),long=max(0,part.wire-hi)))
    # Price the first eight complete consumer transitions only. At the
    # ninth, the extra F8 in the measured pipeline can itself pump PI.
    groups = packets(head)
    exact = elapsed(row["bands"][8]["ready1"],row["bands"][0]["ready1"])
    residual = {}
    for inside in (False,True):
        predicted = 0
        for i,wave in enumerate(model["waves"][:8]):
            visible,_ = service(wave,groups[i+1],model["probe"],model["rearm"],inner=inside)
            predicted += max(wave.end,visible)+wave.ready
        residual["inner" if inside else "boundary"] = predicted-exact
    return dict(wires=samples,under=sum(bool(s["short"]) for s in samples),
                over=sum(bool(s["long"]) for s in samples),eight=exact,residual=residual)


def observed_wire(head,wires,bound,closed):
    """Transfer only same-size Count intervals from this case's LEN1 to poll.

    Each observed interval brackets the actual PI end. No interpolation
    to unmeasured sizes. The measured closed window is exempt.
    """
    samples = defaultdict(list)
    for w in wires:
        if w["lower"]>0:
            samples[w["size"]].append(w[bound])
    parts = []
    covered = Counter()
    for i,p in enumerate(head.pieces):
        if p.size in samples and not (closed and i<14):
            p = replace(p,wire=round(median(samples[p.size])))
            covered.update(transferred=1,transferred_bytes=p.size,
                           transferred_full=int(p.size==BAND))
        parts.append(p)
    return replace(head,pieces=tuple(parts)),dict(covered)


def variants(head,prompt,model,closed,wires):
    results = {"rolling":simulate(head,model),
               "prompt":simulate(prompt,model,shared=True)}
    if closed:
        results["closed"] = simulate(head,model,exact=True)
    for bound in ("lower","upper"):
        alt,counts = observed_wire(head,wires,bound,closed)
        results[bound] = simulate(alt,model,exact=closed)|counts
    for tag,kwargs in (("wire10",dict(wire_pct=110)),("wire25",dict(wire_pct=125)),
                       ("fold25",dict(fold_pct=25)),("fold100",dict(fold_pct=100)),
                       ("fold200",dict(fold_pct=200)),("inside",dict(inner=True))):
        results[tag] = simulate(head,model,exact=closed,**kwargs)
    return results


def scenario(samples,pairs,name):
    values = {r["id"]:r[name]["wall"] for r in samples}
    diffs = [values[i]-values[j] for i,j in pairs]
    result = dict(gain=median(diffs),min_gain=min(diffs),max_gain=max(diffs),diffs=diffs)
    for arm in ("s","p"):
        rows = [r[name] for r in samples if r["arm"]==arm]
        result[arm] = {k:median(r.get(k,0) for r in rows) for k in set().union(*rows)}
    return result


def compose(data,programs,actual,waves):
    prior = data["prior"]
    counts = Counter()
    turns = []
    pairs = [r["ids"] for r in data["receipt"]["pairs"]]
    metrics = dict(turns=len(prior["turns"]),later=prior["metrics"]["later"],
                   program_count=216,commands=N,submissions=16*N,head_bytes=N*BAND,
                   measured_pairs=len(pairs),direct_paired=actual["paired"],
                   direct_baseline=actual["prior"],direct_window=actual["prior_window"])
    for key in ("w","f_outside","other"):
        metrics["direct_delta_"+key] = mean(r[key] for r in actual["components"])
    for key in ("under","over"):
        metrics["wire_"+key] = sum(t[key] for t in actual["bounds"].values())
    for arm in ("s","p"):
        for mode in ("boundary","inner"):
            metrics["pilot_"+arm+"_"+mode] = median(
                s["residual"][mode] for j,s in actual["bounds"].items() if waves[j]["p"]==(arm=="p"))
    for source,raw in zip(prior["turns"],data["turns"],strict=True):
        turn = {k:source[k] for k in ("id","prompt","generated","reason")}
        require(all(raw[k]==a for k,a in turn.items()), "changed request")
        later = turn["generated"]-1
        counts.update(later=later,capped=int(turn["reason"]=="cap"),prompt=turn["prompt"])
        for pool in POOLS:
            prev = source[pool]
            best = prior["headline"][pool]["best"]
            control = prev["prices"][best]
            program = programs[pool]
            base,old_prompt = program["baseline"],program["old_prompt"]
            tag = "closed" if pool=="held" else "rolling"
            examples = {v["id"]:v for v in program["cases"]}
            by_id = {}
            for j,v in examples.items():
                shift = v[tag]["wall"]-base
                prompt = v["prompt"]["wall"]-old_prompt
                wall = control["wall"]+later*shift
                by_id[j] = dict(decode_change=shift,wall=wall,with_prompt=wall+prompt,
                                 first_decode=control["first_decode"]+shift,
                                 ttft=prev["first"]+prompt,
                                 content=control["content"]+raw["header"]*shift+prompt)
            changes = {}
            for key in ("wall","with_prompt"):
                changes[key] = [by_id[a][key]-by_id[b][key] for a,b in pairs]
            turn[pool] = dict(assignments=by_id,saved=changes,prior=control["wall"],
                              prior_all=control["with_prompt"],first=prev["first"])
        turns.append(turn)
    require((len(turns),counts["later"],counts["prompt"],counts["capped"])==(64,1209,1830,1),
            "bad panel")
    headline = {}
    for pool in POOLS:
        program = programs[pool]
        baseline = program["baseline"]
        population = [r[pool] for r in turns]
        names = [("s","serial"),("p","pipeline")]
        scope = "closed" if pool=="held" else "rolling"
        fields = ("wall","with_prompt","ttft","first_decode","content")
        tag = pool+"_"
        metrics[tag+"prior_ms"] = mean(t["prior"] for t in population)*MS
        metrics[tag+"prior_all_ms"] = mean(t["prior_all"] for t in population)*MS
        for arm,label in names:
            for k in fields:
                runs = [mean(t["assignments"][j][k] for t in population)*MS
                        for j,m in waves.items() if m["p"]==(arm=="p")]
                metrics[tag+label+"_"+k+"_ms"] = median(runs)
            if pool=="held":
                receipts = [r for r in actual["records"] if r["arm"]==arm]
                metrics["direct_"+label+"_sample"] = median(r["sample"] for r in receipts)
                metrics["direct_"+label+"_b39"] = median(r["b39"] for r in receipts)
            for key in ("cpu","ready","late","late_count","peak","wires","wired","entry",
                        "wait","nested","drain","clear","exposed_fold","commands","folds"):
                metrics[tag+label+"_"+key] = program["summary"][scope][arm].get(key,0)
        for mode,r in program["summary"].items():
            if mode in ("lower","upper"):
                for k in ("transferred","transferred_bytes","transferred_full"):
                    metrics[tag+mode+"_"+k] = r["p"].get(k,0)
            if mode.startswith("fold"):
                # Also compare slower folds in p against the *unchanged* s arm.
                measured = {sample["id"]:sample for sample in program["cases"]}
                shifts = [measured[a][scope]["wall"]-measured[b][mode]["wall"] for a,b in pairs]
                metrics[tag+mode+"_vs_fixed_serial_ms"] = median(shifts)*MS*counts["later"]/64
            for k in ("gain","min_gain","max_gain"):
                use = 64 if mode=="prompt" else counts["later"]
                metrics[tag+mode+"_"+k+"_ms"] = r[k]*MS*use/64
            for arm,label in names:
                shift = r[arm]["wall"]-(program["old_prompt"] if mode=="prompt" else baseline)
                metrics[tag+mode+"_"+label+"_shift_ms"] = shift*MS*use/64
        for key in ("wall","with_prompt"):
            delta = [median(t["saved"][key])*MS for t in population]
            metrics[tag+key+"_wins"] = sum(x>0 for x in delta)
            metrics[tag+key+"_losses"] = sum(x<0 for x in delta)
            metrics[tag+key+"_min_ms"] = min(delta)
            metrics[tag+key+"_max_ms"] = max(delta)
            metrics[tag+key+"_gain_ms"] = median(
                mean(t["saved"][key][i] for t in population)*MS for i in range(3))
        metrics[tag+"against_best_ms"] = metrics[tag+"prior_ms"]-metrics[tag+"pipeline_wall_ms"]
        metrics[tag+"against_best_all_ms"] = (metrics[tag+"prior_all_ms"]-
                                               metrics[tag+"pipeline_with_prompt_ms"])
        headline[pool] = {key:metrics[tag+key] for key in (
            "serial_wall_ms","pipeline_wall_ms","wall_gain_ms","pipeline_ttft_ms",
            "pipeline_first_decode_ms","pipeline_with_prompt_ms","against_best_ms")}
    profile = {j:dict((k,val) for k,val in w.items() if k!="waves")|
               {"waves":[vars(e) for e in w["waves"]]} for j,w in waves.items()}
    return dict(work=WORK,evidence="SIM-UNVALIDATED",hz=HZ,prior=prior["work"],
                zhash=PIN,direct=actual,assignments=pairs,profiles=profile,programs=programs,
                turns=turns,headline=headline,metrics=metrics)


def configure(data):
    global c,v,d
    c = ModuleType("codesign.event_sim.haidass_vocab_calendar")
    sys.modules[c.__name__] = c
    c.__package__ = "codesign.event_sim"
    exec(compile(data.pop("calendar"),"<.236>","exec"),vars(c))
    c.configure(data)
    d,v = c.d,c.v


def evaluate(data,workers,check):
    configure(data)
    receipt = data["receipt"]
    rows = [r for r in receipt["cases"] if not r["warmup"]]
    pairs = [r["ids"] for r in receipt["pairs"]]
    waves = {r["id"]:profiles(r) for r in rows}
    programs = {}
    for pool in POOLS:
        head,epoch,baseline,seam = prepare_head(pool,data)
        prompt,old_prompt = prompt_head(head,data["prior"]["plans"][pool],data["packets"][pool])
        if pool=="held":
            placement(head,receipt)
            actual = direct(data,epoch,baseline,seam)
            actual["bounds"] = {r["id"]:audit_model(head,r,waves[r["id"]]) for r in rows}
        samples = [dict(id=r["id"],arm=r["arm"],**variants(head,prompt,waves[r["id"]],pool=="held",
                                                           actual["bounds"][r["id"]]["wires"]))
                   for r in rows]
        summary = {name:scenario(samples,pairs,name) for name in samples[0] if name not in ("id","arm")}
        programs[pool] = dict(baseline=baseline,epoch=epoch,old_prompt=old_prompt,
                              cases=samples,summary=summary)
    result = compose(data,programs,actual,waves)
    if check:
        return dict(direct=actual["paired"],arms={pool:{tag:s["gain"]
                    for tag,s in p["summary"].items()} for pool,p in programs.items()})
    return result


def main():
    from . import haidass_qkv_reuse as q, haidass_decode_reissue as d
    from . import haidass_vocab_calendar as c, haidass_vocab_issue as v
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--synthetic-check",action="store_true",
                        help="Run synthetic inputs against the schedules without writing a result")
    args = parser.parse_args()
    root = (Path(__file__).resolve().parents[3]/q.ROOT).parents[2]
    project = root/d.WORKSPACE/"head"
    physical = project/"physical/pipeline/physical"
    if args.synthetic_check:
        from .test_haidass_vocab_pipeline_calendar import fixture
        receipt = fixture()
        args.check = True
    else:
        receipt = json.loads((physical/"boot-audit/physical/score.json").read_text())
    old = json.loads((project/"score.json").read_text())
    prior = json.loads((project/"physical/calendar/score.json").read_text())
    require(old["work"]==v.WORK and prior["work"]==c.WORK and prior["hz"]==HZ,"wrong prior")
    if not args.synthetic_check:
        require(receipt["target"]=="haidass-vocab-pipeline" and receipt["zhash"]==PIN,"wrong guest")
        for arm in ("s","p"):
            values = [r["wall"] for r in receipt["cases"] if r["arm"]==arm and not r["warmup"]]
            require(len(values)==3 and median(values)==receipt["clocks"][arm]["wall"],"wrong price")
    turn = root/"prefill/reuse/checkpoints/turn"
    sys.path.insert(0,str(turn))
    import turn as t
    data = t.prepare(turn)
    packets = json.loads((root/"prefill/staged-20261228/head.json").read_text())
    data.update(haidass_decode_reissue=Path(d.__file__).read_text(),
                haidass_vocab_issue=Path(v.__file__).read_text(),calendar=Path(c.__file__).read_text(),
                old=old,prior=prior,receipt=receipt,packets={p:packets[p]["packets"] for p in POOLS})
    result = t.r.remote(data,args.workers,args.check,entry=Path(__file__))
    if args.check:
        print("synthetic calendars verified" if args.synthetic_check else json.dumps(result))
    else:
        dest = physical/"calendar"
        dest.mkdir(exist_ok=True)
        (dest/"score.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result["headline"]))


if __name__=="__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.242
