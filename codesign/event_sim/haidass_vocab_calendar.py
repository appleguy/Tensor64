"""Transfer a measured two-band HVW window to ordered Haidass decode calendars."""
import argparse
from dataclasses import replace
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys
from types import ModuleType

WORK = "trial-dlq.12.45.24.236"
PIN = "a0bf68b88df11a7b31065b6df63bc8c55b4534835658c720111999b829edc6f3"
HZ = 46_875_000
MS = 1000 / HZ
POOLS = ("held", "split")
ARMS = {"o": "sparse", "d": "ordered", "g": "grouped"}
N = 288
BAND = 66048
BASE = 7284912
SHIFT = 38666240


def require(ok, why):
    if not ok:
        raise ValueError(why)


def services(clocks, count=N, invalidate=0):
    """W0 includes the activation writeback. W1 is the steady subcommand stream."""
    require(count >= 2, "two-band calibration")
    start = tuple(clocks[k] for k in ("w0","f0","w1","f1"))
    require(all(n>0 for n in start), "bad CPU clock")
    return start + (clocks["w1"], clocks["f1"]+invalidate)*(count-2)


def service_case(row):
    return {k+str(i): row[k][i]["total"] for k in ("w","f") for i in (0,1)}


def controls(receipt):
    """Read the accepted price. Censored PI joins include unknown wire time."""
    require(receipt["target"]=="haidass-vocab-window" and receipt["zhash"]==PIN, "wrong pin")
    rows = [r for r in receipt["cases"] if not r["warmup"]]
    require(len(receipt["cases"])==12 and len(rows)==9, "changed HVW cases")
    clocks = receipt["clocks"]
    for arm in ARMS:
        group = [r for r in rows if r["arm"]==arm]
        require(len(group)==3 and median(r["wall"] for r in group)==clocks[arm]["wall"],
                "changed measured window")
        require(all(median(service_case(r)[k] for r in group)==clocks[arm][k]
                    for k in ("w0","f0","w1","f1")), "changed W8 calibration")
    pooled = {k:median(service_case(r)[k] for r in rows) for k in ("w0","f0","w1","f1")}
    idle = [p["join"] for r in rows for p in r["pi"] if not p["saw_busy"]]
    require(idle, "no uncontended join estimate")
    # Estimate instrumentation, branch gaps and a first-idle observation.
    # Never add the whole wait from a busy first poll to another wire charge.
    header = median((r["clear"]+sum(p["turn"]+p["issue"]+p["gaps"]
                                    for p in r["pi"]))/3 for r in rows)+median(idle)
    return rows,pooled,ceil(header)


def scratch(ring_end):
    """The measured addresses use dead row scratch after band zero is loaded."""
    reserved = 1024+4*26880
    spans = [(0x730000,2*8192),(0x735000,1024),(0x736000,1024)]
    end = ring_end+1024+26880
    for addr,n in spans:
        require(end<=addr-64 and addr%64==0, "live decode alias")
        end = addr+n+64
    require(end<=ring_end+reserved<=7597480, "HVW scratch outside workspace")
    require(BASE+3*BAND+64<=ring_end, "crossed decode ring")
    return dict(ring_end=ring_end,raw=spans[0],act=spans[1],score=spans[2],
                scratch_end=end,strict_spare=7597480-ring_end-reserved)


def splice(full, bracket, observed):
    """Replace a closed interval including its issue, join and clear exactly once."""
    require(0<bracket<=full and observed>0, "invalid window")
    return full-bracket+observed


def direct(data,rows):
    """One physical placement. Keep precisely the same outside calendar."""
    old = data["old"]
    plan = old["plans"]["held"]
    program = next(r for r in old["programs"] if r["pool"]=="held" and r["live"]==39)
    case = next(r for r in old["turns"] if r["id"]=="b39")
    require((case["prompt"],case["generated"])==(27,16), "changed b39")
    turns = [t["held"]["arms"]["sparse"]["wall"] for t in old["turns"]]
    base = case["held"]["arms"]["sparse"]["wall"]
    trial = plan["trial"]["arms"]
    old_join = trial["sparse"]["join"]
    require(plan["trial"]["ready_band0"]==[39228000,BASE], "wrong preloaded band")
    for cut in data["receipt"]["cuts"]:
        policy = "grouped" if cut["mode"]=="group" else "sparse"
        tx = trial[policy]["transfers"][cut["piece"]]
        require((tx["cart"]-SHIFT,tx["dram"],tx["size"])==
                (cut["cart"],cut["dest"],cut["bytes"]), "unmatched physical addresses")
    pre = program["epoch"]
    post = program["wall"] - pre - old_join
    require(post==plan["arms"]["sparse"]["wall"]-old_join, "discontinuous return")
    records = []
    for r in rows:
        name = ARMS[r["arm"]]
        elapsed = splice(program["wall"],old_join,r["wall"])
        delta = elapsed-program["wall"]
        require(pre+r["wall"]+post==elapsed, "misplaced HVW service")
        records.append(dict(id=r["id"],arm=r["arm"],measured=r["wall"],
                            forecast=trial[name]["join"],joint=pre+r["wall"],
                            decode=elapsed,b39=base+delta,shift=delta,
                            one_in_64_ms=(mean(turns)+delta/len(turns))*MS))
    result = dict(prefix=pre,old_join=old_join,suffix=post,control=program["wall"],
                  records=records,arms={})
    for arm in ARMS:
        result["arms"][arm] = {key:median(r[key] for r in records if r["arm"]==arm)
                               for key in ("measured","forecast","decode","b39","shift","one_in_64_ms")}
    pairs = result["pairs"] = {}
    by_id = {r["id"]:r for r in records}
    for name,comparisons in data["receipt"]["pairs"].items():
        measured = []
        for pair in comparisons:
            left,right = (by_id[i] for i in pair["ids"])
            diff = left["decode"]-right["decode"]
            require(diff==pair["wall"]==left["b39"]-right["b39"], "lost measured delta")
            measured.append(diff)
        pairs[name] = dict(deltas=measured,median=median(measured))
    return result


def bundles(head,source):
    """Use the same bytes, physical aliases, reader fences and dispatch tables as .220."""
    kept,curve = v.regroup(head.pieces,65536,v.price,"blend")
    dispatch = source["grouped_u16"]
    require(len(dispatch)==len(kept) and all(((x>>3)+1)*8==p.size
            for x,p in zip(dispatch,kept)), "changed grouped cuts")
    result = {}
    for arm,name in ARMS.items():
        pieces = kept if arm=="g" else head.pieces
        if arm=="o":
            stops = head.stops
        else:
            tasks = source["order_tasks"] if arm=="d" else [x&7 for x in dispatch]
            stops = []
            total = 0
            for count in tasks:
                total += count
                stops.append(total)
            stops = tuple(stops)
        original,trace = v.execute(head,pieces,stops,trace=True)
        require(original==source["arms"][name], "changed .220 service")
        require(trace[:3]==source["trial"]["arms"][name]["transfers"] and stops[2]==4,
                "different measured boundary")
        result[arm]=(pieces,stops)
    return result,curve


def pinned_remainder(pieces,stops,cpu):
    """Keep the first three launches and two consumers fixed before optimizing."""
    require(stops[2]==4 and pieces[2].end==3*BAND, "open measured boundary")
    rest = tuple(replace(p,lo=p.lo-2*BAND,release=max(0,p.release-4)) for p in pieces[3:])
    choices,_ = v.order(rest,cpu[4:])
    return tuple(stops[:3])+tuple(k+4 for k in choices)


def estimate(head,pieces,stops,cpu,tax,anchor=None):
    """All CPU slices are synchronous. No reissue during a W or an F."""
    require(len(cpu)==2*N and head.sample==37500 and stops[-1]<=2*(N-1), "bad drain")
    h = replace(head,cpu=cpu,observed=())
    result,trace = v.execute(h,pieces,stops,tax=tax,trace=True)
    require(result["drain"]>=sum(cpu[-2:]), "missing final consumer")
    original = result["wall"]
    result.update(cpu_bound=sum(cpu)+result["issue"]+result["tax"]+head.sample,
                  work=sum(cpu),w=sum(cpu[::2]),f=sum(cpu[1::2]))
    require(result["cpu_bound"]+result["host_slack"]==original, "critical exposure drift")
    if anchor is not None:
        cut = trace[2]
        require(cut["stop"]==4 and cut["lo"]+cut["size"]==3*BAND, "trial not closed")
        bracket = max(cut["done"],cut["host"])
        result = dict(model_only=result,forecast_window=bracket,observed_window=anchor,
                      after_window=original-bracket,wall=splice(original,bracket,anchor))
    return result


def prefill(head,info,clocks,header):
    """Keep the existing prompt-only .79 page cuts, including the shared read."""
    packets = info["packets"]
    epoch = packets[1]["end"]
    shared = sum(p["size"] for p in packets[:2])-BAND
    require(packets[0]["size"]==65536 and shared==head.pieces[0].size
            and packets[1]["issue"]==packets[0]["end"], "prefill ownership")
    # Band zero and this prefix of band one are already here. This
    # zero-time marker reserves the first destination with no second bill.
    pieces = [replace(head.pieces[0],issue=0,wire=0)]
    lo = BAND+shared
    for p in packets[2:]:
        size = p["size"]
        issue,_ = v.price(size)
        release = max(head.bands[b][2] for b in range(lo//BAND,(lo+size-1)//BAND+1))
        pieces.append(v.Piece(lo,size,p["cart"],p["dest"],issue,
                              p["end"]-p["issue"]-issue,release))
        lo += size
    pieces = tuple(pieces)
    require(len(packets)==info["head_requests"], "changed prefill transfer count")
    first = info["readout_ticks"]-info["readout_pi_ticks"]
    charged = sum(p["end"]-p["issue"] for p in packets)
    require(charged==info["head_adjusted_ticks"], "different PI charge")
    lead = epoch-packets[0]["issue"]-(charged-info["readout_pi_ticks"])
    require(lead>=0 and first>0 and packets[0]["cart"]==head.bands[0][0]
            and packets[0]["dest"]==head.bands[0][1]
            and packets[1]["cart"]==packets[0]["cart"]+65536
            and packets[1]["dest"]==packets[0]["dest"]+65536, "external prefill work")
    original = v.immediate(pieces,head.cpu)
    old,trace = v.execute(head,pieces,original,trace=True)
    require(all((x["launch"]+epoch,x["done"]+epoch)==(q["issue"],q["end"])
                for x,q in zip(trace[1:],packets[2:],strict=True)), "prompt issue shifted")
    require(old["wall"]+lead==info["readout_ticks"], "prompt duration changed")
    cpu = services(clocks)
    result = dict(shared_bytes=shared,requests=len(packets),first_two=epoch-packets[0]["issue"],
                  after_rms_before_join=lead,old_readout=info["readout_ticks"],
                  visits=info["lengths"],policies={})
    for name,p in (("fixed",pieces), ("immediate",pieces), ("ordered",pieces),
                   ("instrumented",(pieces[0],)+tuple(replace(w,issue=max(w.issue,header))
                                                     for w in pieces[1:]))):
        stops = (original if name=="fixed" else v.order(p,cpu)[0] if name=="ordered"
                 else v.immediate(p,cpu))
        bill = estimate(head,p,stops,cpu,0)
        result["policies"][name] = dict(readout=bill["wall"]+lead,
                                        shift=bill["wall"]-old["wall"],bill=bill)
    return result


def map_prices(head,source,prompt,pool,receipt,pooled,header):
    plans,curve = bundles(head,source)
    calendar = {}
    cpu = services(pooled)
    target = {}
    for arm,(pieces,stops) in plans.items():
        name = ARMS[arm]
        tax = 0 if arm=="o" else 64
        calendar[name+"_fixed"] = estimate(head,pieces,stops,cpu,tax)
        greedy = v.immediate(pieces,cpu)
        optimal,clock = v.order(pieces,cpu)
        choices = greedy if arm=="o" else optimal
        target[name] = choices
        result = calendar[name] = estimate(head,pieces,choices,cpu,tax)
        if arm!="o":
            require(result["wall"]==clock+head.sample+tax*len(pieces), "retime mismatch")
        paid = tuple(replace(p,issue=max(p.issue,header)) for p in pieces)
        calendar[name+"_observed_host"] = estimate(head,paid,choices,cpu,0)
        calendar[name+"_invalidate"] = estimate(head,pieces,choices,services(pooled,invalidate=256),tax)
        by_arm = receipt["clocks"][arm]
        local = services(by_arm)
        calendar[name+"_local"] = estimate(head,pieces,choices,local,tax)
        for pct in (10,25):
            # Hold all CPU and launch assignments fixed and stretch only
            # the unmeasured PI wires. The physical join absorbs its own PI.
            stressed = tuple(replace(p,wire=(p.wire*(100+pct)+99)//100) for p in pieces)
            calendar[name+"_wire"+str(pct)] = estimate(head,stressed,choices,cpu,tax)
        if pool=="held":
            calendar[name+"_frozen"] = estimate(head,pieces,stops,cpu,tax,by_arm["wall"])
            calendar[name+"_armfixed"] = estimate(head,pieces,stops,local,tax,by_arm["wall"])
            # The measured control and both alternatives reach a common
            # boundary. Charge observed wall first, then price 286 consumers.
            for tag,service in (("matched",cpu),("transferred",local)):
                rest = pinned_remainder(pieces,stops,service) if arm!="o" else stops
                if arm=="o":
                    remaining = tuple(replace(p,lo=p.lo-2*BAND,release=max(0,p.release-4))
                                      for p in pieces[3:])
                    rest = tuple(stops[:3])+tuple(n+4 for n in v.immediate(remaining,service[4:]))
                calendar[name+"_"+tag] = estimate(head,pieces,rest,service,tax,by_arm["wall"])
                if tag=="matched":
                    # At all three exits the same two scores have retired
                    # and all of band two is present at the same address.
                    # Start the remainder only after the measured final clear.
                    # PI ring and read progress are identical after the
                    # first three pieces even for the old -> grouped join.
                    prior,prior_stops = plans["o"]
                    hybrid = prior[:3]+pieces[3:]
                    target[name+"_early"] = tuple(prior_stops[:3])+tuple(rest[3:])
                    calendar[name+"_early"] = estimate(head,hybrid,target[name+"_early"],
                                                        service,tax,receipt["clocks"]["o"]["wall"])
    grouped = target["grouped"]
    calendar["grouped_curve"] = estimate(head,curve,grouped,cpu,64)
    calendar["sparse64"] = estimate(head,head.pieces,target["sparse"],cpu,64)
    workspace = scratch(head.ring+524288)
    dispatch = {k:[t-j for t,j in zip(seq,(0,)+seq[:-1],strict=True)] for k,seq in target.items()}
    for key,counts in dispatch.items():
        estimated = calendar[key].get("model_only",calendar[key])
        require(estimated["fence"]==0 and min(counts)>=0 and max(counts)<8,
                "not expressible at command boundaries")
        # The ordered arm needs just counts, the grouped suffix needs
        # length and count. Three measured dispatches can be hard-coded.
        size = 2*len(counts) if key.startswith("grouped") else len(counts)
        require(size<=workspace["strict_spare"], "too many dispatch bytes")
    return dict(calendar=calendar,ttft=prefill(head,prompt,pooled,header),
                plans=dispatch,scratch=workspace)


def compose(data,plans,pooled,header,window):
    old = data["old"]
    metrics = dict(turns=len(old["turns"]),later=old["metrics"]["later"],host=header,
                   band_calls=N,group_calls=16*N,head_bytes=N*BAND,**pooled)
    require((metrics["turns"],metrics["later"])==(64,1209), "panel changed")
    for name,p in window["pairs"].items():
        metrics["direct_"+name] = p["median"]
    for key,row in window["arms"].items():
        metrics.update({"direct_"+key+"_"+k:val for k,val in row.items()})
    for name in ARMS.values():
        early = plans["held"]["calendar"][name+"_early"]
        observed = plans["held"]["calendar"][name+"_matched"]
        require(early["after_window"]==observed["after_window"], "unmatched decoder suffix")
    by_live = {(v["pool"],v["live"]):v for v in old["programs"]}
    require(len(by_live)==216, "wrong public program count")
    turns = []
    for prior,raw in zip(old["turns"],data["turns"],strict=True):
        t = {k:prior[k] for k in ("id","prompt","generated","reason")}
        require(all(raw[k]==v for k,v in t.items()), "workload changed")
        for pool in POOLS:
            plan = plans[pool]
            source = prior[pool]
            sparse = source["arms"]["sparse"]
            first = source["first"]
            visits = [by_live[pool,n] for n in range(t["prompt"]+1,t["prompt"]+t["generated"])]
            original = old["plans"][pool]["arms"]["sparse"]["wall"]
            require(all(v["wall"]==v["epoch"]+original for v in visits), "suffix did not close")
            require(first+sum(v["wall"] for v in visits)==sparse["wall"], "double prediction")
            ttft = {k:first+v["shift"] for k,v in plan["ttft"]["policies"].items()}
            prices = {}
            for name,rec in plan["calendar"].items():
                suffix = rec["wall"]
                delta = suffix-original
                new = first+sum(v["epoch"]+suffix for v in visits)
                require(new==sparse["wall"]+len(visits)*delta, "turn mismatch")
                prices[name] = dict(wall=new,first_decode=visits[0]["epoch"]+suffix,
                                   content=sparse["content"]+raw["header"]*delta,
                                   with_prompt=new+ttft["immediate"]-first)
            t[pool] = dict(first=first,ttft=ttft,old=sparse["wall"],old_next=visits[0]["wall"],
                           old_grouped=source["arms"]["grouped64"]["wall"],prices=prices)
        turns.append(t)
    summary,headline = {},{}
    for pool in POOLS:
        rows = [t[pool] for t in turns]
        tag = pool+"_"
        for field in ("first","old","old_next","old_grouped"):
            metrics[tag+field+"_ms"] = mean(t[field] for t in rows)*MS
        for key,rec in plans[pool]["ttft"]["policies"].items():
            metrics[tag+"ttft_"+key+"_ms"] = mean(t["ttft"][key] for t in rows)*MS
            metrics[tag+"prompt_shift_"+key+"_ms"] = rec["shift"]*MS
        series = summary[pool] = {}
        baseline = "sparse_matched" if pool=="held" else "sparse"
        for name,rec in plans[pool]["calendar"].items():
            # Always compare a transfer sensitivity against the same
            # treatment on the old, immediate PI dispatcher.
            suffix = name.partition("_")[2]
            ref = "sparse_"+suffix if suffix and suffix!="curve" else "sparse"
            gains = [(t["prices"][ref]["wall"]-t["prices"][name]["wall"])*MS for t in rows]
            item = {field+"_ms":mean(t["prices"][name][field] for t in rows)*MS
                    for field in ("wall","first_decode","content","with_prompt")}
            item.update(saved_ms=mean(gains),min_saved_ms=min(gains),max_saved_ms=max(gains),
                        wins=sum(v>0 for v in gains),losses=sum(v<0 for v in gains),
                        shift_ms=mean(t["prices"][name]["wall"]-t["old"] for t in rows)*MS)
            series[name] = dict(item,reference=ref)
            metrics.update({tag+name+"_"+k:val for k,val in item.items()})
            if name in ARMS.values():
                for k in ("w","f","host_slack","floor","cpu_bound","issue","wire","tax",
                          "fence","ring_peak","drain","launches","exposed","joint","joint_rsp"):
                    metrics[tag+name+"_"+k]=rec[k]
        group = ["sparse","ordered","grouped"] if pool=="split" else [
            "sparse_matched","ordered_matched","grouped_matched","ordered_early","grouped_early"]
        best = min(group,key=lambda k:series[k]["wall_ms"])
        headline[pool] = dict(immediate=series[baseline]["wall_ms"],best=best,
                              mean_ms=series[best]["wall_ms"],saved_ms=series[best]["saved_ms"],
                              first_decode_ms=series[best]["first_decode_ms"],
                              ttft_ms=metrics[tag+"ttft_immediate_ms"],
                              with_prompt_ms=series[best]["with_prompt_ms"])
    return dict(work=WORK,evidence="SIM-UNVALIDATED",rom_zhash=PIN,hz=HZ,
                source=old["work"],headline=headline,summary=summary,metrics=metrics,
                direct=window,clocks=pooled,plans=plans,turns=turns)


def configure(data):
    global d,v
    modules = []
    for name in ("haidass_decode_reissue","haidass_vocab_issue"):
        mod = ModuleType("codesign.event_sim."+name)
        sys.modules[mod.__name__] = mod
        mod.__package__ = "codesign.event_sim"
        exec(compile(data.pop(name),name,"exec"),vars(mod))
        modules.append(mod)
    d,v = modules
    d.configure(data)
    v.d = d


def evaluate(data,workers,check):
    configure(data)
    old = data["old"]
    receipt = data["receipt"]
    rows,pooled,header = controls(receipt)
    plans = {}
    for pool in POOLS:
        src,_,_,_,compiled = d.program(pool,39)
        parts,_,_ = d.simulate(compiled,d.ARMS["sparse"])
        head,epoch = v.extract(src,parts)
        check39 = next(p for p in old["programs"] if p["pool"]==pool and p["live"]==39)
        require(check39["epoch"]==epoch and check39["wall"]==epoch+head.duration,
                "wrong handoff")
        plans[pool] = map_prices(head,old["plans"][pool],data["prompt"][pool],pool,
                                 receipt,pooled,header)
    if check:
        return dict(clocks=pooled,header=header,
                    walls={k:{n:t["wall"] for n,t in v["calendar"].items()} for k,v in plans.items()},
                    ttft={k:v["ttft"]["policies"]["immediate"]["shift"] for k,v in plans.items()})
    return compose(data,plans,pooled,header,direct(data,rows))


def main():
    from . import haidass_qkv_reuse as q, haidass_decode_reissue as ref, haidass_vocab_issue as head
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    root = (Path(__file__).resolve().parents[3]/q.ROOT).parents[2]
    project = root/ref.WORKSPACE/"head"
    old = json.loads((project/"score.json").read_text())
    receipt = json.loads((project/"physical/score.json").read_text())
    require(old["work"]==head.WORK and old["hz"]==receipt["hz"]==HZ, "wrong clock")
    stage = root/"prefill/staged-20261228"
    examples = json.loads((stage/"head.json").read_text())
    schedules = json.loads((stage/"schedules.json").read_text())
    prompt = {}
    for pool in POOLS:
        cohort = [j for j in schedules if j["pool"]==pool and j["readout"]=="prefix_cut"]
        lengths = sorted(j["first"]+j["width"]-1 for j in cohort)
        require(lengths==sorted(set(t["prompt"] for t in old["turns"])), "prompt lengths")
        prompt[pool] = dict(lengths=lengths,packets=examples[pool]["packets"])
        for key in ("readout_ticks","readout_pi_ticks","head_adjusted_ticks","head_requests"):
            values = {j["stats"][key] for j in cohort}
            require(len(values)==1, "different prompt schedules")
            prompt[pool][key] = values.pop()
    turn = root/"prefill/reuse/checkpoints/turn"
    sys.path.insert(0,str(turn))
    import turn as t
    data = t.prepare(turn)
    data.update(haidass_decode_reissue=Path(ref.__file__).read_text(),
                haidass_vocab_issue=Path(head.__file__).read_text(),
                receipt=receipt,old=old,prompt=prompt)
    result = t.r.remote(data,args.workers,args.check,entry=Path(__file__))
    if args.check:
        print(json.dumps(result))
    else:
        dest = project/"physical/calendar"
        dest.mkdir(exist_ok=True)
        (dest/"score.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result["headline"]))


if __name__ == "__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.236
