"""Held and Split Haidass decode. One foreground PI reissue per autonomous W4 batch."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from heapq import heappop, heappush
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import sys
from types import ModuleType

HZ = 46_875_000
MS = 1000 / HZ
WORK = "trial-dlq.12.45.24.192"
PRICE = "row-pair/active/sweep/consecutive/replay/score.json"
POOLS = ("held", "split")
WORKSPACE = "decode/reissue-20261228"


def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Costs:
    status: int = 64
    clear: int = 32
    release: int = 64
    slow_pct: int = 0
    cadence: int = 256
    wider: bool = False
    single: bool = False
    poll_stall: int = 0


PAID = Costs()
ARMS = {"sync": None, "single": Costs(single=True), "paid": PAID,
        "status128": Costs(status=128), "clear256": Costs(clear=256),
        "release1024": Costs(release=1024), "poll64": Costs(poll_stall=64),
        "joint10": Costs(slow_pct=10), "joint25": Costs(slow_pct=25),
        "joint50": Costs(slow_pct=50), "joint100": Costs(slow_pct=100),
        "sparse": Costs(cadence=2048), "sparse64": Costs(cadence=2048, poll_stall=64),
        "sparse25": Costs(cadence=2048, slow_pct=25), "wider": Costs(wider=True)}


def geometry(tx):
    """Single complete K-major Batch packet. Never borrow an unsourced RSP span."""
    if not tx:
        return None
    w = tx["weight"]
    if w.endswith((".qkv.weight", ".o.weight", ".gate_up.weight")):
        groups = 8
    elif w.endswith(".down.weight"):
        groups = 26
    else:
        return None
    strips, rem = divmod(tx["size"], groups * 1032)
    require(not rem and 0 < strips <= 7, "not a complete packet")
    return groups, strips


def opportunity(start, duration, geometry, available, issue, costs):
    """CPU samples PI at the front of each paid poll, with no future completion oracle.

    Each 32x64 tile has sixteen vector macros, at least 24 unpack and 16
    dot instructions each. Even perfect scalar pairing needs 640 SP clocks.
    Allow the entire remaining slab budget for setup, and independently
    allow it all for teardown. The shared middle survives either extreme.
    """
    floor = 480 * geometry[0] * geometry[1]
    require(floor <= duration, "insufficient time for the vector instructions")
    guard = duration // 8 if costs.wider else duration - floor
    lo, hi = start + guard, start + duration - guard
    last = hi - costs.status - costs.clear - issue
    require(costs.cadence >= costs.status > 0 and issue > 0, "unsafe PI poll")
    if last < lo:
        return 0, None
    if costs.single:
        lo = (lo + last) // 2
        last = lo
    misses = max(0, (available - lo + costs.cadence - 1) // costs.cadence)
    when = lo + misses * costs.cadence
    if when > last:
        return (last - lo) // costs.cadence + 1, None
    return misses + 1, dict(poll=when, issue=when+costs.status,
                             wire=when+costs.status+costs.clear+issue,
                             window=[lo, hi])


def compile_order(plan, body):
    """Freeze the predecessor's command and transfer order, never absolute timestamps.

    Return a dependency order including zero-length fences. Each non-empty
    resource can have only one owner. An offer must be the next CPU task,
    also the next PI task. The previous PI must be a data wire, not HEAD.
    """
    spans = {s.name: s for s in plan.spans}
    parents = {s.name: set(s.dependencies) for s in plan.spans}
    previous = {}
    offers = {}
    launches = {}
    for s in sorted(plan.spans, key=lambda item: item.start):
        if s.end <= s.start:
            continue
        if ".launch." in s.name:
            key, part = s.name.rsplit(".launch.", 1)
            if key in body:
                launches[s.name] = (key, int(part))
                origin = previous.get("cpu")
                pi = previous.get("pi")
                if origin and pi and origin.endswith(".rsp"):
                    packet = geometry(body.get(origin[:-3]+"pi"))
                    if packet and spans[pi].resources == ("pi",):
                        offers[origin] = (s.name, pi, packet)
        for lane in s.resources:
            if lane in previous:
                before = previous[lane]
                require(spans[before].end <= s.start, "overlapping original owners")
                parents[s.name].add(before)
            previous[lane] = s.name
    children = defaultdict(list)
    pending = []

    def enqueue(k):
        # The wire is already launched at the CPU release tick, even
        # if an independent batch is submitted at exactly the same tick.
        rank = 0 if spans[k].end == spans[k].start else 1 if spans[k].resources == ("pi",) else 2
        heappush(pending, (spans[k].start, rank, k))

    for k, deps in parents.items():
        for dep in deps:
            children[dep].append(k)
        if not deps:
            enqueue(k)
    ordered = []
    while pending:
        _, _, k = heappop(pending)
        ordered.append(spans[k])
        for child in children[k]:
            parents[child].remove(k)
            if not parents[child]:
                enqueue(child)
    require(len(ordered) == len(spans), "cycle in fixed resource order")
    # Every reissued PI retains its existing setup and contiguous wire.
    wires = {s.dependencies[0]: s.name for s in ordered if s.resources == ("pi",)
             and s.dependencies and s.dependencies[0] in launches}
    require(launches.keys() == wires.keys(), "missing original data wire")
    return ordered, spans, offers, launches, wires


def simulate(compiled, costs, only=None):
    """Retire in order. Only the explicitly selected CPU poll+reissue can nest."""
    ordered, original, offers, launches, wires = compiled
    state = {}
    free = Counter()
    extra = Counter()
    moves, slots = {}, {}
    tally = Counter()
    parts = []
    for s in ordered:
        key = s.name
        deps = max((state[k].end for k in s.dependencies), default=0)
        length = s.end - s.start
        start = max(deps, max((free[k] for k in s.resources), default=0)) if length else deps
        lanes = s.resources
        if key in slots:
            move = moves[slots[key]]
            require(deps <= move["poll"] and free["pi"] <= move["poll"], "premature issue")
            start = move["issue"]
            length += costs.clear
            lanes = ("cpu", "pi", "rsp")
            require(start + length == move["wire"], "issue mismatch")
        if costs and key in offers and (only is None or only == key):
            name, prev, packet = offers[key]
            a = original[name]
            # All non-wire inputs including SD observation and ring release
            # must already be visible. CPU must never run a second job here.
            if (prev in state and state[prev].start <= start and free["pi"] == state[prev].end
                    and all(dep == prev or (dep in state and state[dep].end <= start)
                            for dep in a.dependencies)):
                tally["offers"] += 1
                polls, move = opportunity(start, length, packet, state[prev].end,
                                          a.end-a.start, costs)
                tally["polls"] += polls
                extra[key] += costs.poll_stall * polls
                tally["poll_delay"] += costs.poll_stall * polls
                if move:
                    wire = original[wires[name]]
                    joint = min(start + length - move["wire"], wire.end - wire.start)
                    slow = (joint * costs.slow_pct + 99) // 100
                    extra[wire.name] = slow
                    extra[key] += costs.release + slow
                    move.update(command=key, name=name, previous=prev, packet=packet,
                                ready=state[prev].end, polls=polls, joint=joint, slow=slow)
                    moves[key], slots[name] = move, key
                    tally.update(moves=1, joint=joint, issue=a.end-a.start, slow=slow,
                                 release=costs.release, clear=costs.clear)
        end = start + length + extra[key]
        if not costs:
            require((start, end) == (s.start, s.end), ("control drift", key, start, s.start))
        state[key] = replace(s, start=start, end=end, resources=lanes, wait_ticks=start-deps)
        if length:
            for lane in lanes:
                free[lane] = max(end, free[lane])
        if key in moves:
            # The host keeps ownership through return. Its issue is counted
            # once, inside the autonomous span, not on a parallel CPU.
            move = moves[key]
            parts.append(replace(state[key], name=key+".before", end=move["issue"]))
            parts.append(replace(state[key], start=move["wire"]))
        else:
            parts.append(state[key])
    tally["status"] = tally["polls"] * (costs.status if costs else 0)
    return parts, moves, tally


def configure(data):
    global CP, r, p, m
    from . import reuse as r
    p, m = r.p, r.m
    CP = ModuleType("codesign.event_sim.checkpoints")
    sys.modules[CP.__name__] = CP
    CP.__package__ = "codesign.event_sim"
    exec(compile(data.pop("checkpoint_source"), "<checkpoints>", "exec"), vars(CP))
    CP.SOURCES = {pool: p.setup(data, pool) for pool in POOLS}
    for src in CP.SOURCES.values():
        src["next_pieces"] = CP.layout(src)
    CP.DMA = dict(data["dma"], pi=data["donor"]["pi"])
    CP.CLOCKS = data["clocks"]


def program(pool, live):
    src = CP.SOURCES[pool]
    lowered, meta = p.lower(src, "last", live, 1, True)
    work, starts, _, _ = CP.schedule(src, lowered, CP.CASES["pi_first"], live, 1)
    require(all(not t.ready_tick for t in work), "unexpected exogenous release")
    plan = m.schedule_tasks(work, dict(m.RESOURCES, one=1))
    return src, plan, starts, meta, compile_order(plan, src["body"])


def partition(plan, body):
    """Disjoint decomposition of the earlier CPU+PI-ready / PI-idle / RSP interval."""
    events = []
    spans = {s.name: s for s in plan.spans}
    for s in plan.spans:
        if s.end == s.start:
            continue
        if "rsp" in s.resources:
            kind = ("batch" if s.name.endswith(".rsp") and geometry(body.get(s.name[:-3]+"pi"))
                    else "head" if s.name.startswith("op:562.") else "other")
            events.extend(((s.start, kind, 1), (s.end, kind, -1)))
        if "pi" not in s.resources:
            continue
        events.extend(((s.start, "pi", 1), (s.end, "pi", -1)))
        if "cpu" not in s.resources:
            continue
        ready = max((spans[d].end for d in s.dependencies), default=0)
        if ready == s.start:
            continue
        if ".launch." in s.name:
            k = s.name.rsplit(".launch.", 1)[0]
            kind = "weight" if k in body else "vocab" if k.startswith("op:562.") else "extra"
        else:
            kind = "post" if s.name.endswith(".post") else "observe"
        events.extend(((ready, kind, 1), (s.start, kind, -1)))
    state, ledger = Counter(), Counter()
    then = 0
    for now, kind, delta in sorted(events):
        if now > then and not state["pi"] and (state["batch"] or state["head"] or state["other"]):
            pending = [k for k in ("weight", "vocab", "extra", "post", "observe") if state[k]]
            if pending:
                reader = "batch" if state["batch"] else "head" if state["head"] else "other"
                ledger[reader+"_"+"_".join(pending)] += now-then
        state[kind] += delta
        then = now
    return ledger


def verify_program(src, plan, starts, parts, tally):
    """Validate every causal edge and actual ring, cart and reader lifetime after retiming."""
    lanes = defaultdict(list)
    index = {s.name: s for s in parts}
    require(len(index) == len(parts), "duplicate interval")
    for s in parts:
        require(all(index[k].end <= s.start for k in s.dependencies), ("early consumer", s.name))
        if s.start != s.end:
            for lane in s.resources:
                lanes[lane].append((s.start, s.end))
    busy = {}
    for lane, pieces in lanes.items():
        pieces.sort()
        require(all(a[1] <= b[0] for a, b in zip(pieces, pieces[1:])), ("double booking", lane))
        busy[lane] = sum(b-a for a,b in pieces)
    for resource, surcharge in (("cpu", tally["release"]+tally["slow"]+tally["poll_delay"]-tally["issue"]),
                                ("pi", tally["clear"]+tally["slow"]),
                                ("rsp", tally["release"]+tally["slow"]+tally["poll_delay"]), ("sd",0)):
        require(busy[resource] == plan.resource_busy_ticks[resource]+surcharge, ("changed service", resource))
    wall = max(s.end for s in parts)
    current = replace(plan, spans=tuple(parts), makespan_ticks=wall, resource_busy_ticks=busy)
    # First wire start moves back to launch only for lifetime checks.
    complete = r.restore_intervals(current, starts)
    spans = {s.name: s for s in complete.spans}
    totals, ring, slots = m.live.account(complete, src["leases"], src["demand"],
                                        src["row"]["layout"], src["transfers"], src["fit"])
    require(ring <= 524288 and slots <= src["row"]["slots"], "footprint changed")
    require(spans["sample"].end == wall, "late work after sample")
    for task, observed in src["demand"][0]:
        require(spans[observed].end <= spans[task.name].start, ("HEAD not observed", task.name))
    sd = m.idle_sd(spans, src["jobs"], src["leases"], src["row"]["slots"])
    ledger = CP.ledger(current, True)
    require(sum(ledger[k] for k in ("pi_ready_rsp_ticks","pi_ready_other_ticks","pi_unready_ticks"))
            + busy["pi"] == wall, "idle partition")
    return dict(wall=wall, ring=ring, slots=slots, slot_stall=sd["slot_stall"],
                dispatch=sd["dispatch"], pi_wait=totals["pi_wait"], **busy, **ledger)


def worker(job):
    pool, live = job
    src, plan, starts, meta, compiled = program(pool, live)
    schedule = LOCKED[pool][live]
    control = schedule["counts"]
    fields = ("wall", "pi", "sd", "rsp", "cpu")
    groups = partition(plan, src["body"])
    require(sum(groups.values()) == control["pi_ready_rsp_ticks"], "wrong ready attribution")
    sb = {k: meta[k] for k in ("body_pi_bytes", "head_pi_bytes", "spill_read_bytes",
                                "spill_write_bytes", "lookup_pi_bytes", "row_sd_bytes", "cold_sd_bytes")}
    require(meta["head_rows"] == 1 and meta["attention_pairs"] == 31*live, "not one decode")
    for task, count in (("CanonAppend",31), ("append",31), ("spill_write",11)):
        require(sum(s.name.endswith("."+task) for s in plan.spans) == count, task)
    out = dict(pool=pool, live=live, traffic=sb, partition=groups, arms={})
    for arm, costs in ARMS.items():
        parts, moves, tally = simulate(compiled, costs)
        summary = verify_program(src, plan, starts, parts, tally)
        if arm == "sync":
            require(all(summary[k] == control[k+"_ticks"] for k in fields), "locked decode drift")
            require(summary["ring"] == schedule["ring"] and summary["slots"] == schedule["slots"],
                    "locked geometry drift")
        moved = Counter()
        for k, move in moves.items():
            name, n = compiled[3][move["name"]]
            tx = src["body"][name]
            size = list(m.pi_cuts(src["fit"]["offsets"][name], tx["size"], m.PAGE))[n][1]
            moved["bytes"] += size
            moved["staged" if "refill" in tx else "resident"] += 1
            moved["first" if not n else "second"] += 1
            moved["k"+str(move["packet"][0]*64)] += 1
        out["arms"][arm] = dict(summary, **tally, **moved)
        if live == 39 and arm in ("paid","sparse"):
            traces = witness(src, compiled, parts, moves, plan, starts, costs)
            if arm == "paid":
                out["witness"] = traces
            else:
                sample = out["witness"]
                require(sample["cases"]["sync"] == traces["cases"]["sync"], "witness mismatch")
                sample["cases"]["sparse_only"] = traces["cases"]["only"]
                sample["cases"]["sparse"] = traces["cases"]["paid"]
                sample["sparse_local_saved"] = traces["local_saved"]
                sample["sparse_wall_saved"] = traces["wall_saved"]
    return out


def evaluate(data, workers, check):
    global LOCKED
    configure(data)
    LOCKED = {pool: {v["first"]: v for v in data["clocks_source"][pool] if v["width"] == 1 and v["final"]}
              for pool in POOLS}
    visits = Counter(k for t in data["control"] for k in range(t["prompt"]+1, t["prompt"]+t["generated"]))
    jobs = [(pool, n) for pool in POOLS for n in sorted(visits) if not check or n == 39]
    with get_context("fork").Pool(workers) as executor:
        rows = executor.map(worker, jobs, chunksize=1)
    if check:
        return {row["pool"]: dict(partition=row["partition"], sample=row["witness"],
                                  turn={arm:v["wall"] for arm,v in row["arms"].items()}) for row in rows}
    return compose(data, rows, visits)

def witness(src, compiled, parts, moves, template, first, costs):
    original = compiled[1]
    revised = {s.name: s for s in parts}
    def fragment(name):
        key, index = compiled[3][name]
        tx = src["body"][key]
        base = src["fit"]["offsets"][key]
        cart, count = list(m.pi_cuts(base, tx["size"], m.PAGE))[index]
        ring = src["row"]["layout"]["rdram_bytes"] - 524288
        return dict(name=name, key=key, cart=cart, phase=cart%m.PAGE,
                    dram=ring+tx["staging_offset"]+cart-base, size=count,
                    weight=tx["weight"], source_offset=tx["source_offset"]+cart-base,
                    refill=tx.get("refill"), reader=tx["reader"])
    candidates = []
    for key, move in moves.items():
        tx = src["body"][key[:-3]+"pi"]
        prev = original[move["previous"]].dependencies[0]
        if (move["packet"] != (8,7) or not tx["weight"].endswith(".gate_up.weight")
                or prev not in compiled[3] or original[key].start != original[move["previous"]].start
                or revised[key+".before"].start != revised[move["previous"]].start):
            continue
        old, new = fragment(prev), fragment(move["name"])
        if old["refill"] or new["refill"]:
            continue
        candidates.append((key, old, new, move["polls"], tx["weight"]))
    key = "op:14.5.rsp"
    _, old, new, _, _ = next(c for c in candidates if c[0] == key)
    require(old["key"] == new["key"] == "op:14.6.pi", "different next slab")
    require(old["cart"]+old["size"] == new["cart"] and old["dram"]+old["size"] == new["dram"]
            and old["size"]+new["size"] == 57792 and new["phase"] == 0, "not consecutive cuts")
    tx = src["body"][key[:-3]+"pi"]
    base = src["row"]["layout"]["rdram_bytes"] - 524288 + tx["staging_offset"]
    slab = tx["source_offset"] // 57792
    require((base, slab, tx["size"]) == (7268400, 5, 57792), "guest operands changed")
    require(base+tx["size"] == old["dram"], "expected contiguous inputs")
    frame = 7488240
    operands = dict(codes=base, scales=base+56*1024, rows=224, k=512, groups=8,
                    act=frame+6400+13312, sums=frame+6400+13312+1024, out=frame+6400+slab*896,
                    origin=tx["weight"], refill=tx.get("refill"), source_offset=tx["source_offset"],
                    fixture="haidass_acc_family/fixture.h, panel w, row p=3", bytes=tx["size"])
    require(operands["out"]+896 <= operands["act"] and operands["sums"]+32 <= frame+26880,
            "overlapping scratch")
    schedule = {}
    for mode, policy in (("sync",None),("only",costs),("paid",costs)):
        if mode == "only":
            single, moved, counts = simulate(compiled, policy, key)
            require(list(moved) == [key], "one-site replay did not issue")
            elapsed = verify_program(src, template, first, single, counts)["wall"]
            obs = {s.name:s for s in single}
            move = moved[key]
        else:
            obs = original if mode == "sync" else revised
            elapsed = max(s.end for s in obs.values())
            move = None if mode == "sync" else moves[key]
        t0 = obs[old["name"]].start
        def interval(k):
            return [obs[k].start-t0, obs[k].end-t0]
        ha = interval(key+".before" if move else key)[0]
        sp1 = interval(key)[1]
        require(interval(old["name"])[1] == ha, "preceding wire misaligned")
        p1 = interval(new["key"])[1]
        fences = {n: obs[n].end-t0 for n in original[new["name"]].dependencies}
        current = {n: obs[n].end-t0 for n in original[key].dependencies}
        schedule[mode] = dict(t0=t0, wall=elapsed, sp=[ha,sp1], prior_issue=interval(old["name"]),
                              prior_wire=interval(moves[key]["previous"]), pi_issue=interval(new["name"]),
                              pi_wire=interval(new["key"]), observed=move["poll"]-t0 if move else None,
                              polls=move["polls"] if move else 0,
                              window=[n-t0 for n in move["window"]] if move else None,
                              joint_return=max(sp1,p1), pi_tail=max(0,p1-sp1),
                              release=interval(new["reader"])[1], command_fences=current,
                              launch_fences=fences, next_consumer=interval("op:14.6.rsp")[0]
                              if "op:14.6.rsp.before" not in obs else interval("op:14.6.rsp.before")[0])
    return dict(command=key, weight=operands, reads=[old,new], cases=schedule,
                matched_full_predecessors=len(candidates),
                local_saved=schedule["sync"]["joint_return"]-schedule["only"]["joint_return"],
                wall_saved=schedule["sync"]["wall"]-schedule["only"]["wall"])


def compose(data, rows, visits):
    """Preserve .180 prompt including prediction one. Replay exactly N-1 continuations."""
    lookup = {(v["pool"], v["live"]):v for v in rows}
    turns = []
    require(len(visits) == 108 and sum(visits.values()) == 1209, "visit cohort changed")
    require(len(data["control"]) == len(data["turns"]) == 64, "turn cohort changed")
    for old, raw in zip(data["control"], data["turns"], strict=True):
        t = {k: old[k] for k in ("id", "prompt", "generated", "reason")}
        require(all(raw[k] == t[k] for k in t), "changed request")
        live = range(t["prompt"]+1, t["prompt"]+t["generated"])
        for pool in POOLS:
            source = old[pool+"_hpn"]
            less = source["saved"]["best_site"] if pool == "held" else 0
            prices = [lookup[pool, n]["arms"] for n in live]
            first = source["first"]-less
            result = dict(first=first, prefix=source["prefix"], prefill_saved=less, arms={})
            for arm in ARMS:
                decode = [v[arm]["wall"] for v in prices]
                wall = first + sum(decode)
                content = first + sum(decode[:raw["header"]])
                if arm == "sync":
                    require(wall == source["whole"]-less and content == source["content"]-less,
                            (pool, t["id"], "phase drift"))
                result["arms"][arm] = dict(wall=wall, decode=wall-first, content=content,
                                            saved=source["whole"]-less-wall)
            t[pool] = result
        turns.append(t)
    metrics = dict(turns=64, prompts=sum(t["prompt"] for t in turns),
                   generated=sum(t["generated"] for t in turns), cap=sum(t["reason"]=="cap" for t in turns),
                   later=sum(visits.values()), programs=len(rows))
    require((metrics["prompts"], metrics["generated"], metrics["cap"]) == (1830,1273,1), "coverage")
    out = dict(work=WORK, evidence="SIM-UNVALIDATED", hz=HZ, metrics=metrics, headline={},
               controls={"held":"held_hpn.best_site", "split":"split_hpn.paid"},
               policies={k:vars(v) if v else None for k,v in ARMS.items()},
               schedules=rows, turns=turns, witnesses={}, visits=visits, attribution={}, traffic={})
    for pool in POOLS:
        arms = out["headline"][pool] = {}
        out["witnesses"][pool] = dict(id="b39", step=13, live=39, prompt=27,
                                      **lookup[pool,39].pop("witness"))
        metrics[pool+"_one_saved"] = out["witnesses"][pool]["wall_saved"]
        p = [t[pool] for t in turns]
        metrics[pool+"_first_ms"] = mean(v["first"] for v in p)*MS
        for section in ("partition","traffic"):
            sums = Counter()
            for n, count in visits.items():
                for k,v in lookup[pool,n][section].items():
                    sums[k] += count*v
            if section == "partition":
                out["attribution"][pool] = {k:v*MS/64 for k,v in sums.items()}
            else:
                out["traffic"][pool] = sums
        for arm in ARMS:
            measured = [v["arms"][arm] for v in p]
            by_live = {n:lookup[pool,n]["arms"][arm] for n in visits}
            saved = [v["saved"]*MS for v in measured]
            summary = dict(wall_ms=mean(v["wall"] for v in measured)*MS,
                           decode_ms=mean(v["decode"] for v in measured)*MS,
                           content_ms=mean(v["content"] for v in measured)*MS,
                           gain_ms=mean(saved), gain_low_ms=min(saved), gain_high_ms=max(saved),
                           wins=sum(v>0 for v in saved), losses=sum(v<0 for v in saved),
                           ties=sum(v==0 for v in saved), ring=max(s["ring"] for s in by_live.values()),
                           slots=max(s["slots"] for s in by_live.values()))
            for k in ("moves","bytes","offers","polls","staged","resident","first","second","k512","k1664"):
                summary[k] = sum(visits[n]*v.get(k,0) for n,v in by_live.items())
            for k in ("pi_ready_rsp_ticks","pi_ready_other_ticks","pi_unready_ticks","pi_rsp_ticks",
                      "slot_stall","dispatch","pi_wait","pi","cpu","rsp","sd","joint","release","slow",
                      "clear","issue","poll_delay","status"):
                summary[k.removesuffix("_ticks")+"_ms"] = sum(
                    visits[n]*v.get(k,0) for n,v in by_live.items())*MS/64
            require(abs(sum(summary[k+"_ms"] for k in
                            ("pi_ready_rsp","pi_ready_other","pi_unready","pi"))-summary["decode_ms"])<1e-6,
                    "turn PI ledger")
            arms[arm] = {k:round(v,6) if isinstance(v,float) else v for k,v in summary.items()}
            metrics.update({pool+"_"+arm+"_"+k:v for k,v in arms[arm].items()
                            if arm in ("sync","single","paid","sparse") or k in
                            ("wall_ms","gain_ms","wins","losses","moves")})
        require(abs(sum(out["attribution"][pool].values())-arms["sync"]["pi_ready_rsp_ms"]) < 1e-5,
                "ready partition drift")
    return out


def main():
    from . import haidass_qkv_reuse as q
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    panels = Path(__file__).resolve().parents[3] / q.ROOT
    base = panels.parents[2]
    turn = base / "prefill/reuse/checkpoints/turn"
    sys.path.insert(0, str(turn))
    import turn as t
    data = t.prepare(turn)
    data.update(control=json.loads((panels/PRICE).read_text())["turns"],
                clocks_source=json.loads((turn/"schedules.json").read_text()))
    answer = t.r.remote(data, args.workers, args.check, entry=Path(__file__))
    if args.check:
        print(json.dumps(answer))
    else:
        dest = base / WORKSPACE
        dest.mkdir(parents=True, exist_ok=True)
        (dest/"score.json").write_text(json.dumps(answer, indent=2)+"\n")
        print(json.dumps({pool:{k:v["wall_ms"] for k,v in values.items()}
                          for pool,values in answer["headline"].items()}))


if __name__ == "__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.192
