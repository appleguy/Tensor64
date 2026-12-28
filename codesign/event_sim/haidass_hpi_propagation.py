"""Propagate matched HPI joint releases to the final sample, plus transfer sensitivities."""
import argparse
from collections import Counter
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
import json
import sys
from types import ModuleType

WORK = "trial-dlq.12.45.24.212"
PIN = "78e642d9cd8b1324976679c658a2ecaba987c1ebb25c12da98b65761b4ab7b5f"
HZ = 46_875_000
MS = 1000 / HZ
SITE = "op:14.5.rsp"
KEY = "op:14.6.pi"
A, LINK, B = KEY+".launch.0", KEY+".wire.0", KEY+".launch.1"
PREFIX, WAIT, DRAIN = "hpi.batch", "hpi.acquire", "hpi.drain"
MEMBERS = (A, LINK, SITE, B, KEY)
POOLS = ("held","split")


def require(ok, error):
    if not ok:
        raise ValueError(error)


def anchors(witness):
    """Read original local timestamps, without treating any computed span as a receipt."""
    out = {}
    for arm, variant in (("c","sync"), ("s","sparse_only")):
        v = witness["cases"][variant]
        a, b = v["sp"]
        require(v["prior_issue"] == [0,a] and v["prior_wire"][0] == a and
                v["pi_issue"][1] == v["pi_wire"][0] and v["joint_return"] == v["pi_wire"][1],
                "unsupported anchor")
        out[arm] = dict(arm=arm, moved=int(arm=="s"), launch=a, work=b-a, output_at=b,
                        first_observed_at=v["prior_wire"][1], issue_at=v["pi_issue"][0],
                        len_at=v["pi_issue"][1], wall=v["joint_return"],
                        tail=v["joint_return"]-b, original=v["wall"])
    return out


def valid(record):
    r = record
    launch, issue, sent = r["launch"], r["issue_at"], r["len_at"]
    work, output, wall = r["work"], r["output_at"], r["wall"]
    require(0 < launch < r["first_observed_at"] <= issue < sent < wall
            and output == launch+work and output+r["tail"] == wall,
            "bad joint endpoints")
    if r["moved"]:
        require(r["arm"] == "s" and sent < output < wall and
                ("fence_at" not in r or sent < r["fence_at"] < output), "outside queue wait")
    else:
        require(output <= issue and r["arm"] == "c", "unexpected deferred site")


def packet(spans, r):
    """Only edit five measured services. PI intervals are reservations up to observation.

    Foreground and PI rejoin at wall. The earlier wire may have stopped physically
    before its idle check. Reserve up to that check, with no occupancy claim.
    """
    valid(r)
    def part(name, ticks, resources=None, parents=None, source=None):
        span = spans[source or name]
        return replace(span, name=name, start=0, end=ticks,
                       resources=resources or span.resources,
                       dependencies=span.dependencies if parents is None else parents)
    launch, observed = r["launch"], r["first_observed_at"]
    issue, sent, output = r["issue_at"], r["len_at"], r["output_at"]
    create = [part(A, launch), part(LINK, observed-launch)]
    if r["moved"]:
        create.extend((part(PREFIX, issue-launch, source=SITE),
                       part(B, sent-issue, ("cpu","pi","rsp"), (LINK,PREFIX)),
                       part(SITE, output-sent, parents=(B,))))
    else:
        create.append(part(SITE, r["work"]))
        if output < issue:
            create.append(part(WAIT, issue-output, ("cpu",), (SITE,), SITE))
        create.append(part(B, sent-issue))
    create.extend((part(KEY, r["wall"]-sent),
                   part(DRAIN, r["wall"]-max(sent, output), ("cpu",),
                        (SITE if r["moved"] else B,), SITE)))
    return create


def direct(src, plan, starts, compiled, record, t0):
    ordered, original, offers, launches, wires = compiled
    require(offers[SITE][:2] == (B,LINK) and original[B].dependencies == (LINK,)
            and original[A].start == t0 and wires[B] == KEY and wires[A] == LINK,
            "wrong transfer boundary")
    sequence = packet(original, record)
    adjusted = []
    for s in ordered:
        if s.name == A:
            adjusted.extend(sequence)
        elif s.name not in MEMBERS:
            adjusted.append(s)
    # The source still enforces every original external edge and serial order.
    parts, moves, tally = d.simulate((adjusted, original, {}, launches, wires), d.PAID)
    by_name = {s.name:s for s in parts}
    require(not moves and set(original) <= set(by_name), "lost DAG input")
    origin = by_name[A].start
    require(origin == t0 and by_name[B].start-t0 == record["issue_at"], "retime mismatch")
    for k, field in ((A,"launch"), (LINK,"first_observed_at"), (B,"len_at"), (SITE,"output_at"),
                     (KEY,"wall"), (DRAIN,"wall")):
        require(by_name[k].end-t0 == record[field], (k, field, "double charge"))
    for name in MEMBERS:
        start = by_name[PREFIX if name == SITE and record["moved"] else name].start
        require(all(by_name[p].end <= start for p in original[name].dependencies),
                "changed external prerequisite")
    busy = dict(plan.resource_busy_ticks)
    for k in MEMBERS:
        for lane in original[k].resources:
            busy[lane] -= original[k].end-original[k].start
    busy["cpu"] += record["wall"]
    busy["rsp"] += record["work"]
    busy["pi"] += record["first_observed_at"] + record["wall"] - record["issue_at"]
    summary = d.verify_program(src, replace(plan,resource_busy_ticks=busy), starts, parts, tally)
    # The app can claim a joint reservation and queue/launch overlap, not
    # an exact busy interval for PI0, the fence or the SP's DMA channel.
    summary.update(next_consumer=by_name["op:14.6.rsp"].start, launch=t0,
                   joint=t0+record["wall"], output=t0+record["output_at"],
                   readout=by_name["op:562.0.rsp"].start,
                   overlap_to_output=max(0,record["output_at"]-record["len_at"]))
    if "fence_at" in record:
        summary.update(overlap_to_fence=max(0,record["fence_at"]-record["len_at"]),
                       issue_after_poll=record["poll_to_issue"])
    return summary, by_name


def delta(a,b):
    return {k:a[k]-b[k] for k in ("joint","output","next_consumer","readout","wall",
                                  "slot_stall","dispatch","pi_wait")}


def progression(control, sparse, t0, saved):
    """Find the first following foreground boundary where advance is absorbed."""
    changes = []
    last = saved
    for s in sorted(control.values(), key=lambda s:s.start):
        if (s.start < t0 or "cpu" not in s.resources or s.name not in sparse or s.start==s.end
                or s.name in (WAIT,DRAIN)):
            continue
        target = sparse[s.name]
        gain = s.start-target.start
        if gain != last:
            changes.append(dict(name=s.name,control=s.start,sparse=target.start,saved=gain,
                                incoming=last, consumed=last-gain,
                                released_by=[k for k in target.dependencies if sparse[k].end==target.start]))
            last = gain
    return changes


def site(pool, src, plan, starts, compiled):
    witness = WITNESSES[pool]
    require((witness["id"], witness["step"], witness["live"], witness["command"]) ==
            ("b39",13,39,SITE), "wrong context")
    baseline = anchors(witness)
    t0 = witness["cases"]["sync"]["t0"]
    base = {}
    for arm, row in baseline.items():
        base[arm], _ = direct(src,plan,starts,compiled,row,t0)
        require(base[arm]["wall"] == row["original"], "original sample drift")
    expected = delta(base["c"],base["s"])
    pairs = []
    observed = {v["id"]:v for v in RECEIPT[pool]["cases"]}
    for charge in RECEIPT[pool]["paired"]["pairs"]:
        if not charge["included"]:
            continue
        c, s = (observed[k] for k in charge["ids"])
        require(c["pool"] == s["pool"] == pool and not c["warmup"] and not s["warmup"] and
                c["arm"] == "c" and s["arm"] == "s" and c["wall"]-s["wall"] == charge["wall"],
                "receipt order")
        left, sc = direct(src,plan,starts,compiled,c,t0)
        right, ss = direct(src,plan,starts,compiled,s,t0)
        gain = delta(left,right)
        require(gain["joint"] == charge["wall"], "changed joint release")
        changes = progression(sc,ss,left["joint"],gain["joint"])
        require((changes[-1]["saved"] if changes else gain["joint"]) == gain["wall"],
                "sample critical path")
        residual = {k:charge[k]-(baseline["c"][k]-baseline["s"][k])
                    for k in ("launch","work","tail","wall")}
        require(sum(residual[k] for k in ("launch","work","tail"))==residual["wall"],
                "non-additive residual")
        pairs.append(dict(ids=charge["ids"], sparse_polls=s["polls"], c=left, s=right,
                          gain=gain, residual=residual, changes=changes,
                          c_minus_incumbent=left["wall"]-base["c"]["wall"],
                          s_minus_sparse_only=right["wall"]-base["s"]["wall"],
                          saved_vs_incumbent=base["c"]["wall"]-right["wall"],
                          net_error=gain["wall"]-expected["wall"]))
    require(len(pairs)==6, "steady pairs lost")
    pairs_summary = {}
    for name in ("joint","wall","next_consumer","readout"):
        values = [r["gain"][name] for r in pairs]
        pairs_summary[name] = dict(median=median(values),low=min(values),high=max(values),
                                   wins=sum(n>0 for n in values), losses=sum(n<0 for n in values))
    for key in ("c_minus_incumbent", "s_minus_sparse_only","saved_vs_incumbent","net_error"):
        pairs_summary[key] = median(p[key] for p in pairs)
    pairs_summary["mean_residual"] = {k:mean(p["residual"][k] for p in pairs) for k in pairs[0]["residual"]}
    pairs_summary["overlap_to_fence"] = median(p["s"]["overlap_to_fence"] for p in pairs)
    pairs_summary["overlap_to_output"] = median(p["s"]["overlap_to_output"] for p in pairs)
    return dict(program_clock=baseline, predecessor=expected, pairs=pairs, summary=pairs_summary)


def mismatch(pool, compiled):
    """Allow a transfer only when the complete input phase and idle CPU interval recur."""
    order, spans, offers, launches, wires = compiled
    if SITE not in offers or offers[SITE][:2] != (B, LINK):
        return "not_next"
    v = WITNESSES[pool]["cases"]["sync"]
    origin = spans[A].start
    for name, label in ((A,"prior_issue"),(LINK,"prior_wire"),(SITE,"sp"),(B,"pi_issue"),(KEY,"pi_wire")):
        if [spans[name].start-origin,spans[name].end-origin] != v[label]:
            return "phase_"+label
    if any(s.name not in MEMBERS and ("cpu" in s.resources or "pi" in s.resources)
           and s.start<s.end and s.end>origin and s.start<spans[KEY].end for s in order):
        return "intervening_cpu_or_pi"
    return ""


def eligible_gates(src, compiled):
    """Sufficient condition for PI1 to span the projected unpack, known before issue.

    The width is 56 tiles. Last possible 448 Count of output penalty
    included in the guard, which is conservative for both pools.
    """
    _, original, offers, _, wires = compiled
    out = {}
    for k,v in offers.items():
        read, prev, packet_shape = v
        packet_name = k[:-3]+"pi"
        if (packet_shape != (8,7) or not src["body"][packet_name]["weight"].endswith(".gate_up.weight")
                or not read.endswith(".launch.1") or prev != read[:-len(".launch.1")]+".wire.0"):
            continue
        span = original[wires[read]]
        if span.end-span.start >= 56*480+64+448:
            out[k] = v
    return out


def worker(job):
    pool, live = job
    src, plan, starts, meta, compiled = d.program(pool,live)
    origin = EXPECTED[pool,live]
    require(plan.makespan_ticks==origin["arms"]["sync"], "changed synchronous decode")
    require(all(meta[k]==count for k,count in origin["traffic"].items()), "changed traffic")
    result = dict(pool=pool, live=live, sync=plan.makespan_ticks, walls={}, moves={})
    result["mismatch"] = mismatch(pool,compiled)
    if not result["mismatch"]:
        t0 = compiled[1][A].start
        result["site"] = []
        for row in RECEIPT[pool]["cases"]:
            if row["warmup"]:
                continue
            charged, _ = direct(src,plan,starts,compiled,row,t0)
            result["site"].append(dict(id=row["id"], wall=charged["wall"]))
    focused = list(compiled)
    focused[2] = eligible_gates(src,compiled)
    allowed = set()
    for key, release in POLICY[pool].items():
        graph = focused if key.startswith("gate") else compiled
        if key == "no_new":
            # A diagnostic, not an implementation requirement. Only allow
            # commands which had a successful reissue on the old calendar.
            graph = list(compiled)
            graph[2] = {k:v for k,v in compiled[2].items() if k in allowed}
        parts, moves, counts = d.simulate(graph, replace(d.ARMS["sparse"],release=release))
        checked = d.verify_program(src,plan,starts,parts,counts)
        result["walls"][key] = checked["wall"]
        result["moves"][key] = len(moves)
        if key == "sparse":
            allowed = set(moves)
        elif key == "all_return":
            result["new"] = len(set(moves)-allowed)
            result["lost"] = len(allowed-set(moves))
        elif key == "no_new":
            require(not set(moves)-allowed, "new acceptance in fixed mask")
    require(result["walls"]["sparse"] == origin["arms"]["sparse"], "changed sparse decode")
    return result


def costs(detail):
    kept = [row for row in detail["paired"]["pairs"] if row["included"]]
    unpack = round(-mean(k["unpack"] for k in kept))
    observed = round(-mean(k["work"] for k in kept))
    require(0 < unpack <= 448 and 0 < observed, "unexpected measured difference")
    return dict(sparse=64, gate=64, gate_return=64+unpack,
                all_return=64+unpack, no_new=64+unpack, work_instead=observed)


def distribution(values):
    return dict(mean=mean(values), minimum=min(values), maximum=max(values),
                gains=sum(n>0 for n in values), losses=sum(n<0 for n in values),
                ties=sum(n==0 for n in values))


def transfer(answer,data,workers):
    global POLICY, EXPECTED
    POLICY = {pool:costs(RECEIPT[pool]) for pool in POOLS}
    EXPECTED = {(v["pool"],v["live"]):v for v in data["expected"]}
    with get_context("fork").Pool(workers) as executor:
        rows = executor.map(worker, sorted(EXPECTED),chunksize=1)
    programs = {(v["pool"],v["live"]):v for v in rows}
    visits = Counter(n for t in data["predecessor"] for n in range(t["prompt"]+1,t["prompt"]+t["generated"]))
    require(len(visits)==108 and sum(visits.values())==1209 and len(rows)==216, "lost visits")
    meters = dict(turns=len(data["predecessor"]),visits=sum(visits.values()),programs=len(rows),
                  capped=sum(t["reason"]=="cap" for t in data["predecessor"]))
    out = dict(work=WORK,evidence="SIM-UNVALIDATED",hz=HZ,rom_zhash=PIN,metrics=meters,
               headline={},direct=answer,turns=[],sensitivity={},release_ticks=POLICY,
               schedules=rows,scope="Only b39/13 is bound directly. Every repetition is a sensitivity.")
    for raw, state in zip(data["turns"],data["predecessor"],strict=True):
        t = {k:state[k] for k in ("id","prompt","generated","reason")}
        require(all(t[k]==raw[k] for k in t),"request changed")
        for pool in POOLS:
            history = state[pool]["arms"]
            visits_here = [programs[pool,n] for n in range(t["prompt"]+1,t["prompt"]+t["generated"])]
            first = state[pool]["first"]
            sync = first+sum(v["sync"] for v in visits_here)
            require(sync==history["sync"]["wall"], "changed first prediction")
            walls = {key:first+sum(v["walls"][key] for v in visits_here) for key in POLICY[pool]}
            require(walls["sparse"]==history["sparse"]["wall"], "changed .192 turn")
            site = Counter()
            for v in visits_here:
                for s in v.get("site",[]):
                    site[s["id"]] += s["wall"]-v["sync"]
            pairs = [dict(ids=r["ids"],control=sync+site[r["ids"][0]],sparse=sync+site[r["ids"][1]],
                          gain=site[r["ids"][0]]-site[r["ids"][1]])
                     for r in answer[pool]["pairs"]]
            t[pool]=dict(first=first,sync=sync,walls=walls,site_pairs=pairs,
                         repeated=sum("site" in v for v in visits_here))
        out["turns"].append(t)
    require(len(out["turns"])==64 and meters["capped"]==1,"cohort")
    for pool in POOLS:
        sample = [v[pool] for v in out["turns"]]
        headline = out["headline"][pool] = {}
        witness = out["direct"][pool]
        for field, val in witness["summary"].items():
            if isinstance(val,dict):
                for k,n in val.items():
                    meters[pool+"_"+field+"_"+k]=n
            else:
                meters[pool+"_"+field]=val
        repeats = sum(v["repeated"] for v in sample)
        rates = []
        for j in range(6):
            rows_here = [v["site_pairs"][j] for v in sample]
            rates.append(dict(ids=rows_here[0]["ids"],
                              control_ms=mean(v["control"] for v in rows_here)*MS,
                              sparse_ms=mean(v["sparse"] for v in rows_here)*MS,
                              gain_ms=mean(v["gain"] for v in rows_here)*MS,
                              vs_sync_ms=mean(t["sync"]-v["sparse"] for t,v in zip(sample,rows_here))*MS))
        meters[pool+"_repeated_positions"] = repeats
        meters[pool+"_repeated_gain_ms"] = median(r["gain_ms"] for r in rates)
        meters[pool+"_repeated_vs_sync_ms"] = median(r["vs_sync_ms"] for r in rates)
        missed = Counter()
        for n,count in visits.items():
            if tag := programs[pool,n]["mismatch"]:
                missed[tag] += count
        require(sum(missed.values()) + repeats == sum(visits.values()), "visit counts")
        for key in ("new","lost"):
            meters[pool+"_all_return_"+key] = sum(visits[n]*programs[pool,n][key] for n in visits)
        sensitivity = out["sensitivity"][pool] = dict(repeats=repeats, mismatch=missed, pairs=rates, arms={})
        for key in POLICY[pool]:
            control = "gate" if key=="gate_return" else "sparse"
            gains = distribution([(v["sync"]-v["walls"][key])*MS for v in sample])
            shift = distribution([(v["walls"][control]-v["walls"][key])*MS for v in sample])
            wall = mean(v["walls"][key] for v in sample)*MS
            moved = sum(count*programs[pool,n]["moves"][key] for n,count in visits.items())
            sensitivity["arms"][key] = dict(wall_ms=wall,control=control,vs_sync_ms=gains,
                                             vs_control_ms=shift,moves=moved)
            headline[key] = round(wall,6)
            tag = pool+"_"+key+"_"
            meters[tag+"wall_ms"]=wall
            meters[tag+"moves"]=moved
            for label, stats in (("sync",gains), ("control",shift)):
                for k,v in stats.items():
                    meters[tag+label+"_"+k]=v
        target = next(t for t in out["turns"] if t["id"]=="b39")
        baseline = target[pool]["sync"]
        for pair in witness["pairs"]:
            pair["request_c"] = baseline+pair["c_minus_incumbent"]
            pair["request_s"] = baseline-pair["saved_vs_incumbent"]
            require(pair["request_c"]-pair["request_s"]==pair["gain"]["wall"],"lost turn gain")
        meters[pool+"_matched_b39_control_ms"] = median(r["request_c"] for r in witness["pairs"])*MS
        meters[pool+"_matched_b39_sparse_ms"] = median(r["request_s"] for r in witness["pairs"])*MS
    return out


def evaluate(data, workers, check):
    global d, RECEIPT, WITNESSES
    d = ModuleType("codesign.event_sim.haidass_decode_reissue")
    sys.modules[d.__name__] = d
    d.__package__ = "codesign.event_sim"
    exec(compile(data.pop("d_source"), "<.192>", "exec"), vars(d))
    d.configure(data)
    RECEIPT, WITNESSES = data["physical"], data["witnesses"]
    answer = {}
    for pool in POOLS:
        src, plan, starts, _, compiled = d.program(pool,39)
        answer[pool] = site(pool,src,plan,starts,compiled)
    if check:
        return {pool:dict(summary=v["summary"],changes=v["pairs"][0]["changes"][:3])
                for pool,v in answer.items()}
    return transfer(answer, data, workers)


def main():
    from . import haidass_qkv_reuse as q, haidass_decode_reissue as ref
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    root = (Path(__file__).resolve().parents[3]/q.ROOT).parents[2]
    project = root/ref.WORKSPACE
    old = json.loads((project/"score.json").read_text())
    receipt = json.loads((project/"physical/score.json").read_text())
    require((old["work"],receipt["reference"],receipt["target"],receipt["rom_zhash"]) ==
            (ref.WORK,ref.WORK,"haidass-pi-reissue",PIN) and
            receipt["terminal"]=="HPI,END,mode=image_c,cases=28,errors=0,restored=1" and
            receipt["hz"]==old["hz"]==HZ, "unmatched physical receipt")
    turn = root/"prefill/reuse/checkpoints/turn"
    sys.path.insert(0,str(turn))
    import turn as t
    data = t.prepare(turn)
    data.update(d_source=Path(ref.__file__).read_text(), physical=receipt["details"],
                witnesses=old["witnesses"], predecessor=old["turns"], control=old["headline"],
                expected=[{k:v[k] for k in ("pool","live","traffic")}|
                          {"arms":{a:v["arms"][a]["wall"] for a in ("sync","sparse")}}
                          for v in old["schedules"]])
    result = t.r.remote(data,args.workers,args.check,entry=Path(__file__))
    if args.check:
        print(json.dumps(result))
    else:
        dest = project/"physical/propagation"
        dest.mkdir(exist_ok=True)
        (dest/"score.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result["headline"]))


if __name__ == "__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.212
