"""Coarse expert-layer IR from checked placement, with detailed linked PI grants."""
from collections import defaultdict
from dataclasses import asdict
from heapq import heappop, heappush


def topological(rows):
    """Preserve insertion order among otherwise independent jobs."""
    locations = {row["id"]: i for i, row in enumerate(rows)}
    if len(locations) != len(rows):
        raise ValueError("duplicate job")
    counts = {}
    receivers = defaultdict(list)
    available = []
    for i, row in enumerate(rows):
        after = set(row.get("after", ())) | set(row.get("after_start", ()))
        counts[i] = len(after)
        for dep in after:
            receivers[locations[dep]].append(i)
        if not after:
            heappush(available,i)
    result = []
    while available:
        i = heappop(available)
        result.append(rows[i])
        for j in receivers[i]:
            counts[j] -= 1
            if not counts[j]:
                heappush(available,j)
    if len(result) != len(rows):
        raise ValueError("cyclic layer window")
    return result


def prefix(planner, answer, last_stage, *, linked):
    """Use homes, placements, sizes and dependency choices from the plan.

    The plan's timestamps are reserved for the competing baseline. Route
    release offsets, byte counts and issue order come from the description.
    """
    _, _, _, transfers, reads, state, _, _, uses = answer
    copy_plan = {i: t for t in transfers if (i := t["use"]) < planner.N}
    # This must be the one-token call. A repeated workload changes use IDs.
    if len(uses) != planner.N:
        raise ValueError("set score_once before exporting the prefix")
    stages = planner.S[:last_stage+1]
    limit = sum(len(s["blocks"]) for s in stages)
    rows, baseline, compute = [], {}, {}
    span = dict(state["stage_times_ms"])
    price_pi, price_sd = {}, {}

    def job(name, lane, after=(), **fields):
        rows.append(dict(id=name, resource=lane, after=list(dict.fromkeys(x for x in after if x)), **fields))
        return name

    def cpu(name, work, after=()):
        return job(name, "CPU", after, work_us=work)

    gate_cache = {}
    stage_by_block = {}
    next_index = 0
    stage_tail = {s["op"]: f"stage{k}/end" for k,s in enumerate(stages)}
    for k, s in enumerate(stages):
        for b in s["blocks"]:
            stage_by_block[next_index] = k, s
            next_index += 1

    def gate(i):
        b = planner.B[i]
        cache = b.get("known_after"), b.get("known_at")
        if cache not in gate_cache:
            prior, absolute = cache
            after = [stage_tail[prior]] if prior else []
            gate_cache[cache] = job(f"ready{len(gate_cache)}", "fence", after, ready_us=absolute or 0)
        return gate_cache[cache]

    read_by_use = {}
    page_tail = {}
    last_card = None
    card_rows = []
    for read in reads:
        selected = [i for i in read["uses"] if i < limit]
        if not selected:
            continue
        i = selected[0]
        k, spec = stage_by_block[i]
        name = f"card{len(card_rows)}"
        page = read["page"]
        pi_dependencies = [f"pi{member}" for member in selected]
        card = planner.PRICE.read(spec)
        card_class = f"stage{k}"
        price_sd[card_class] = asdict(card)
        # Preserve the chosen card group, its physical lease and ordering.
        # Split a known seek penalty from command setup when sectors are present.
        adjacent = last_card is not None and i == last_card + 1 and planner.B[i].get("joins")
        starts = int(not adjacent) if "sector" not in read else int(not read["joined"])
        post = job(name+"/post", "fence", [gate(i), *page_tail.get(page, [])])
        job(name, "SD", [post], bytes=read["bytes"], starts=starts, sd_class=card_class)
        page_tail[page] = pi_dependencies
        last_card = selected[-1]
        for member in selected:
            read_by_use[member] = name
        baseline[name] = read["start"], read["end"]
        card_rows.append((name, read["bytes"], read.get("sector"), read["to"]))

    active_landings = []
    previous_stage = None
    i = 0
    for k, s in enumerate(stages):
        if s.get("program"):
            raise ValueError("window prefix with nested jobs needs a unified program")
        stage_name = f"stage{k}"
        seconds = span[s["op"]]
        baseline[stage_name] = tuple(x*1000 for x in seconds)
        start = job(stage_name+"/start", "fence", [previous_stage])
        prev = cpu(stage_name+"/setup", s["pre_cpu"], [start])
        if s["pre_rsp"]:
            prev = job(stage_name+"/pre-rsp", "RSP", [prev], work_us=s["pre_rsp"])
            baseline[stage_name+"/pre-rsp"] = (seconds[0]*1000+s["pre_cpu"],
                                                seconds[0]*1000+s["pre_cpu"]+s["pre_rsp"])
        for b in s["blocks"]:
            predecessor = prev
            transfer = copy_plan.get(i)
            if transfer:
                price = planner.PRICE.transfer(b)
                price_pi[pi_class := b.get("pi_class","default")] = asdict(price)
                to = transfer["to"] & 0x1fffffff
                away = to+transfer["bytes"]
                released = [release for left,right,release in active_landings if to < right and left < away]
                active_landings = [item for item in active_landings if item[2] not in released]
                dep = [gate(i), read_by_use.get(i), *released]
                addr = {"ram_address": to} if linked else {}
                loaded = job(f"pi{i}", "PI", [x for x in dep if x],
                             bytes=transfer["bytes"], starts=1, pi_class=pi_class, **addr)
                predecessor = job(f"take{i}", "fence", [prev, loaded])
                active_landings.append((to, away, f"rsp{i}"))
                baseline[loaded] = transfer["start"], transfer["end"]
            else:
                predecessor = job(f"take{i}", "fence", [prev])
            stopped, beside = b.get("handover", (0,0))
            if stopped:
                predecessor = cpu(f"setup{i}", stopped, [predecessor])
            work = job(f"rsp{i}", "RSP", [predecessor], work_us=b["rsp"])
            prev = cpu(f"cpu{i}", b["cpu"], [work])
            if beside:
                post = job(f"beside{i}", "CPU", [], after_start=[work], work_us=beside)
                rows[-2]["after"].append(post)
            baseline[work] = uses[i]["first"], uses[i]["last"]
            baseline[f"take{i}"] = uses[i]["first"], uses[i]["first"]
            compute[i] = k, b, bool(transfer)
            i += 1
        previous_stage = job(f"stage{k}/end", "fence", [prev])
    # Keep dispatch order on the PI and card lanes even when their readiness
    # differs. The Python replay API uses order as its resource queue.
    prev_pi = None
    for name in sorted((row["id"] for row in rows if row["resource"]=="PI"), key=lambda s:int(s[2:])):
        row = next(r for r in rows if r["id"] == name)
        if prev_pi:
            row.setdefault("after_start", []).append(prev_pi)
        prev_pi = name
    for (before, *_), (after, *_) in zip(card_rows, card_rows[1:]):
        next(row for row in rows if row["id"] == after).setdefault("after_start", []).append(before)
    return topological(rows), baseline, price_pi, price_sd, compute, card_rows
