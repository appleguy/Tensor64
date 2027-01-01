#!/usr/bin/env python3
"""Joint CP-SAT prototype for legacy whole-token descriptions."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

from ortools.sat.python import cp_model
from io_program import run_program
import proven

NS_PER_US = 1000
SECTOR = 512


def read_inputs(description_path, machine_path):
    """The only format adapter. Future inputs are workload.v1/layout.v1."""
    description = json.loads(description_path.read_text())
    machine = json.loads(machine_path.read_text())
    if "stages" not in description:
        raise ValueError("expected a legacy whole-token description")
    # Timed legacy descriptions contribute work, and the machine prices I/O.
    return description, machine


def bounded_status(status):
    return status in (cp_model.OPTIMAL, cp_model.FEASIBLE)


def service(model, total, volume, rate, fixed, largest, name):
    """Floored fixed-point service compatible with fractional resident bytes."""
    if not rate:
        return
    # Transfer coefficients in thousandths of a nanosecond per byte.
    rate_cost = math.floor(NS_PER_US * 1000 / rate)
    starts = model.new_int_var(0, volume, f"{name}.starts")
    # One operation can be in flight when a recorded window opens.
    model.add((starts + 1) * largest >= total)
    return rate_cost * total, math.floor(fixed * NS_PER_US) * starts


def first_token_certificate(workload):
    """Certify one fixed-work prompt from a priced dependency graph.

    Each job has an id, a resource and optional work_ns, bytes, starts and
    after. Transfer prices are supplied per resource. Per-job ordered_starts
    charges extra commands only in the fixed-order path. The workload
    minimum_starts map adds start-count minima beyond the per-job starts.
    Use explicit order edges for each engine’s fixed sequence. Landing edges run from the
    previous consumer's release to the producer's first overwrite. Optional
    ordered_after edges may be dropped for the order relaxation.

    The critical path relaxes constraints that the adapter does not provide,
    including shared RAM bandwidth and unlisted launch and arbitration costs.
    It is a bound at the supplied minimum service prices and mandatory edges.
    """
    from collections import Counter, defaultdict, deque
    from fractions import Fraction

    by_id = {}
    transfer_resources = set()
    times = {}
    totals = Counter()
    ordered_time = {}
    exclusive_cpu = 0
    for job in workload["jobs"]:
        name, resource = job["id"], job["resource"]
        if name in by_id:
            raise ValueError(f"duplicate first-token job: {name}")
        by_id[name] = job
        work = job.get("work_ns", 0)
        size = job.get("bytes", 0)
        starts = job.get("starts", 0)
        ordered_starts = job.get("ordered_starts", 0)
        if min(work, size, starts, ordered_starts) < 0 or ((starts or ordered_starts) and not size):
            raise ValueError(f"invalid service counts on first-token job: {name}")
        cost = work
        extra = 0
        if size:
            price = workload["prices"][resource]
            rate = Fraction(str(price["rate_MBps"]))
            start = price.get("start_ns", 0)
            if rate <= 0 or start < 0:
                raise ValueError(f"invalid first-token transfer price: {resource}")
            transfer_resources.add(resource)
            cost += int(size * NS_PER_US / rate) + starts * start
            extra = ordered_starts * start
        times[name] = cost
        ordered_time[name] = cost + extra
        totals[resource] += cost
        if job.get("exclusive_cpu"):
            if resource != "CPU":
                raise ValueError("exclusive_cpu is valid only on CPU jobs")
            exclusive_cpu += cost

    for resource, count in workload.get("minimum_starts", {}).items():
        if count < 0 or resource not in transfer_resources:
            raise ValueError(f"invalid first-token start-count minimum: {resource}")
        totals[resource] += count * workload["prices"][resource].get("start_ns", 0)

    def critical_path(ordered, landings):
        prior_end = dict.fromkeys(by_id, 0)
        pending = {}
        following = defaultdict(list)
        for name, job in by_id.items():
            edges = set(job.get("after", ()))
            if ordered:
                edges.update(job.get("ordered_after", ()))
            if landings:
                edges.update(job.get("landing_after", ()))
            pending[name] = len(edges)
            for prev in edges:
                if prev not in by_id:
                    raise ValueError(f"unknown first-token predecessor: {prev}")
                following[prev].append(name)
        ready = deque(name for name, degree in pending.items() if not degree)
        visited = longest = 0
        while ready:
            name = ready.popleft()
            visited += 1
            end = prior_end[name] + (ordered_time if ordered else times)[name]
            longest = max(longest, end)
            for successor in following[name]:
                prior_end[successor] = max(prior_end[successor], end)
                pending[successor] -= 1
                if not pending[successor]:
                    ready.append(successor)
        if visited != len(by_id):
            raise ValueError("cycle in first-token dependencies")
        return longest / 1_000_000

    resources = {name: ns / 1_000_000 for name, ns in totals.items()}
    resource = max(resources, key=resources.get, default=None)
    floor = resources[resource] if resource else 0
    return {
        "ms": max(floor, critical_path(True, True)),
        "resource": resource,
        "resources_ms": resources,
        "resource_floor_ms": floor,
        "exclusive_cpu_ms": exclusive_cpu / 1_000_000,
        "ideal_order_ms": max(floor, critical_path(False, False)),
        "ordered_free_landings_ms": max(floor, critical_path(True, False)),
    }


def certificate(planner, workloads, conservative=False, linked=True, ram_bytes=None, *, first_token=None):
    """Relax layouts, retaining cold-volume accounting across window cuts.

    A window may start with a fractional subset. Moving bytes into it is
    charged, even when they are prefetched for future windows.
    ram_bytes: RDRAM that may hold weights; default all of it (any program).
    """
    if getattr(planner, "D", {}).get("landing_at_entry"):
        raise ValueError("a replay cut with carried landings has no joint certificate")
    first = first_token_certificate(first_token) if first_token is not None else None
    if first is not None and not workloads:
        return first
    model = cp_model.CpModel()
    budgets = planner.MC
    total = budgets["memory"]["rdram_total"]
    ram = total if ram_bytes is None else ram_bytes
    cart = budgets["cart"]["total"]
    # Work with a RAM home in the pool carries no bytes, also when the stage
    # copy of the block lost that mark.
    work_only = {n for n, p in planner.POOL.items() if p.get("home") == "ram"}
    machine_limits = budgets.get("certificate", {})
    speed = machine_limits.get("low_cost", {}) if conservative else {}
    block_pi = [planner.PRICE.transfer(block) for stages in workloads
                for stage in stages for block in stage["blocks"]]
    block_pi = block_pi or list(planner.PRICE.pi.values())
    pi_rate = speed.get("pi_rate_MBps") if conservative else max(p.rate_MBps for p in block_pi)
    sd_rate = speed.get("sd_rate_MBps") if conservative else max(p.rate_MBps for p in planner.PRICE.sd.values())
    pi_fixed = speed.get("pi_start_us", 0) if conservative else min(p.fixed_us for p in block_pi)
    # SD descriptor chains can share a physical command. Without a certified
    # maximum started-run size, zero is the only safe minimum per descriptor.
    sd_largest = machine_limits.get("sd_max_started_run_bytes")
    sd_fixed = speed.get("sd_start_us", 0) if conservative else min(p.fixed_us for p in planner.PRICE.sd.values())
    pi_largest = machine_limits.get("pi_max_transfer_bytes", total)
    compute_scale = speed.get("inline_compute_scale", 0) if conservative else 1
    if compute_scale < 0 or compute_scale > 1:
        raise ValueError("inline compute scale must be in [0, 1]")
    rows = []
    candidates = {}
    for step in workloads:
        # An explicit legacy RAM home may be computed data, with no PI
        # obligation. Omit these payloads even if some could be weights.
        use = {b["name"]: b["bytes"] for s in step for b in s["blocks"]
               if b.get("home") != "ram" and b.get("pool", b["name"]) not in work_only}
        rows.append(use)
        for name, size in use.items():
            if name in candidates and candidates[name] != size:
                raise ValueError(f"inconsistent object size: {name}")
            candidates[name] = size
    volume = sum(candidates.values()) * len(rows)
    bottom = []
    for device, budget, rate, fixed, largest in (
        ("PI", ram, pi_rate, pi_fixed, pi_largest),
        ("SD", ram + cart, sd_rate, sd_fixed if sd_largest else 0, sd_largest or max(1, volume)),
    ):
        if not rate:
            bottom.append((device, None))
            continue
        # Exclude objects whose first use is already past, keeping only live
        # names. Allow prefetch of objects before their first use.
        last = {n: max(i for i, row in enumerate(rows) if n in row) for n in candidates}
        prior = {}
        fills = []
        for i, uses in enumerate(rows):
            resident = {}
            for name, size in candidates.items():
                if last[name] < i:
                    continue
                at_start = model.new_int_var(0, size, f"{device}.{name}.{i}.initial")
                fill = model.new_int_var(0, size, f"{device}.{name}.{i}.fill")
                if linked and i:
                    model.add(at_start <= prior[name][0] + prior[name][1])
                if name in uses:
                    model.add(at_start + fill >= size)
                resident[name] = (at_start, fill)
                fills.append(fill)
            model.add(sum(a for a, _ in resident.values()) <= budget)
            prior = resident
        payload = model.new_int_var(0, volume, f"{device}.bytes")
        model.add(payload == sum(fills))
        payload_cost, starts_cost = service(model, payload, volume, rate, fixed, largest, device)
        bottom.append((device, payload_cost + 1000 * starts_cost))

    def work(stage, unit):
        return math.floor(compute_scale * NS_PER_US *
                          (stage[f"pre_{unit}"] + sum(b[unit] for b in stage["blocks"])))

    fixed = {
        "CPU": sum(work(s, "cpu") for stages in workloads for s in stages),
        "RSP": sum(work(s, "rsp") for stages in workloads for s in stages),
        # The legacy stage barriers wait for both engines. Assume that even
        # prefix work could overlap, and make no ordering claim within a stage.
        "stage compute": sum(max(work(s, "cpu"), work(s, "rsp")) for stages in workloads for s in stages),
    }
    bounds = {key: value / NS_PER_US / 1000 for key, value in fixed.items()}
    fixed_work = {"CPU": 0., "RSP": 0., "PI": 0., "SD": 0.}
    if not conservative:
        for stages in workloads:
            for stage in stages:
                if "program" in stage:
                    _, work, _ = fixed_program(stage, planner.PRICE)
                    for lane, value in work.items():
                        fixed_work[lane] += value / 1000
        for lane in ("CPU", "RSP"):
            bounds[lane] += fixed_work[lane]
    for key, expression in bottom:
        if expression is None:
            bounds[key] = None
            continue
        model.minimize(expression)
        solver, status = proven.solve(model, f"floor {key}")
        if not bounded_status(status):
            bounds[key] = None
            continue
        bounds[key] = math.floor(solver.best_objective_bound) / 1_000_000_000 + fixed_work[key]
    winner = max(fixed.keys() | {key for key, value in bounds.items() if value is not None},
                 key=lambda key: bounds[key])
    result = {"ms": bounds[winner], "resource": winner, "resources_ms": bounds,
            "missing_low_cost_classes": (["inline compute"] if not compute_scale else []) +
            [key for key, value in bounds.items() if value is None]}
    if first is not None:
        result = {"ms": result["ms"] + first["ms"], "first_token": first, "later": result}
    return result


def fixed_program(stage, prices):
    intervals = []
    pi_price = lambda key: prices.transfer({"name": stage["op"], "pi_class": key})
    sd_price = lambda key: prices.read({"sd_class": key})
    end, work, _ = run_program(stage["program"], pi_price, sd_price=sd_price, intervals=intervals)
    return end, work, intervals


def upper_schedule(planner, seconds, seed, seed_choice):
    """Static homes, ordered PI/SD engines and explicit SD group selection.

    Legacy inputs give no physical card extents, so keep their declared block
    order. Every emitted schedule is independently packed and replayed.
    """
    model = cp_model.CpModel()
    stages, blocks = planner.S, planner.B
    horizon = math.ceil(sum(b["cpu"] + b["rsp"] + planner.PRICE.transfer(b).occupancy(b["bytes"]) +
                            planner.PRICE.read(stages[b["stage"]]).occupancy(b["bytes"], True)
                            for b in blocks) + sum(s["pre_cpu"] + s["pre_rsp"] for s in stages)) + 1
    programs = {s["op"]: fixed_program(s, planner.PRICE) for s in stages if "program" in s}
    horizon += sum(math.ceil(max([end, *(hi for _, _, hi in rows)]))
                   for end, _, rows in programs.values())
    exclusive = {"PI": [], "SD": [], "CPU": [], "RSP": []}
    clocks = {}

    def clock(name):
        var = model.new_int_var(0, horizon, name)
        clocks[name] = var
        return var

    ram_room = planner.RAM[1] - planner.RAM[0] - planner.ramfix
    cart_room = sum(hi - lo for lo, hi in planner.CART) - planner.cartfix
    if ram_room < planner.SLOT or cart_room < 0:
        return "NO_BUFFER_CAPACITY", None
    max_command = planner.MC["sd"]["max_command_bytes"]
    slots = model.new_int_var(1, ram_room // planner.SLOT, "landing_count")
    pages = model.new_int_var(0, cart_room // max_command, "page_count")
    pinned = planner.HOMES or planner.POOL
    if pinned:
        if seed is None:
            return "NO_FIXED_LAYOUT_SEED", None
        seed_card = set(seed[1])
        model.add(slots == seed_choice[0])
        model.add(pages == seed_choice[2])
        if planner.HOMES:
            max_command = min((size for _, size in planner.HOMES["geometry"]["pages"]),
                              default=max_command)
    homes = {}
    for index, b in enumerate(blocks):
        if b["name"] in homes:
            continue
        modes = {tag: model.new_bool_var(f"{b['name']}.{tag}") for tag in ("ram", "cart", "card")}
        model.add_exactly_one(modes.values())
        if pinned:
            initial = "ram" if index in seed[0] else "card" if index in seed_card else "cart"
            model.add(modes[initial] == 1)
        elif b.get("home"):
            model.add(modes[b["home"]] == 1)
        homes[b["name"]] = b, modes
    if not pinned:
        model.add(sum(math.ceil(b["bytes"] / 16) * 16 * m["ram"] for b, m in homes.values()) +
                  slots * planner.SLOT <= ram_room)
    # A maximum-size page is a conservative packing choice for the incumbent.
    if not pinned:
        model.add(sum(math.ceil(b["bytes"] / SECTOR) * SECTOR * m["cart"] for b, m in homes.values()) +
                  pages * max_command <= cart_room)
    n = len(blocks)
    sd_end = [clock(f"sd.end.{i}") for i in range(n)]
    pi_end = [clock(f"pi.end.{i}") for i in range(n)]
    pi_free = [clock(f"pi.free.{i}") for i in range(n)]
    use_end = [clock(f"use.end.{i}") for i in range(n)]
    stage_end = {stage["op"]: clock(f"stage.end.{i}") for i, stage in enumerate(stages)}
    stage_index = {stage["op"]: i for i, stage in enumerate(stages)}
    incoming = [[] for _ in blocks]
    groups = []
    read_starts = [[] for _ in blocks]
    card_live, landing_live = [], []
    card_free = [clock(f"sd.free.{i}") for i in range(n + 1)]
    model.add(card_free[0] == 0)
    for i, b in enumerate(blocks):
        model.add(card_free[i + 1] >= card_free[i])
        if (pinned and i not in seed_card) or b.get("home") in ("ram", "cart"):
            continue
        total = 0
        members = []
        stage = stages[b["stage"]]
        gate = b.get("known_after") or stage.get("known_after")
        for j in range(i, n):
            next_block = blocks[j]
            if next_block["stage"] != b["stage"]:
                break
            if (pinned and j not in seed_card) or next_block.get("home") in ("ram", "cart"):
                continue
            if j != i and ("sd_sector" in b or "sd_sector" in next_block):
                break
            if ((next_block.get("known_after") or stage.get("known_after")) != gate or
                    next_block.get("known_at") != b.get("known_at") or
                    (j != i and not next_block.get("joins", True))):
                break
            total += math.ceil(next_block["bytes"] / SECTOR) * SECTOR
            if total > max_command:
                break
            members.append(j)
            presence = model.new_bool_var(f"read.{i}.{j}")
            at, end = clock(f"read.begin.{i}.{j}"), clock(f"read.end.{i}.{j}")
            length = math.ceil(planner.PRICE.read(stage).occupancy(total, True))
            model.add(end == at + length).only_enforce_if(presence)
            model.add(at >= card_free[i]).only_enforce_if(presence)
            if gate in stage_end and stage_index[gate] < b["stage"]:
                model.add(at >= stage_end[gate]).only_enforce_if(presence)
            if "known_at" in b:
                model.add(at >= math.ceil(b["known_at"])).only_enforce_if(presence)
            model.add(card_free[j + 1] >= end).only_enforce_if(presence)
            duration = clock(f"page.duration.{i}.{j}")
            card_live.append(model.new_optional_interval_var(at, duration, pi_end[j], presence, f"page.{i}.{j}"))
            groups.append((tuple(members), presence, length))
            read_starts[i].append((at, presence))
            for k in members:
                incoming[k].append(presence)
                model.add(sd_end[k] == end).only_enforce_if(presence)
    model.add_cumulative(card_live, [1] * len(card_live), pages)
    i = 0
    prior_stage = 0
    fixed_pi_tail = 0
    fixed_sd_tail = 0
    for stage_no, stage in enumerate(stages):
        cpu = prior_stage + math.ceil(stage["pre_cpu"])
        rsp = cpu + math.ceil(stage["pre_rsp"])
        if stage["op"] in programs:
            length, _, intervals = programs[stage["op"]]
            anchor = clock(f"fixed.start.{stage_no}")
            model.add(anchor >= rsp)
            lanes = {lane for lane, _, _ in intervals}
            if "PI" in lanes:
                model.add(anchor >= (pi_free[i-1] if i else 0))
                model.add(anchor >= fixed_pi_tail)
            if "SD" in lanes:
                model.add(anchor >= card_free[i])
                model.add(anchor >= fixed_sd_tail)
            for job_no, (lane, lo, hi) in enumerate(intervals):
                # Round shared endpoints consistently so adjacent intervals
                # remain adjacent in the integer solver model.
                start = math.ceil(lo)
                duration = math.ceil(hi) - start
                if duration:
                    exclusive[lane].append(model.new_fixed_size_interval_var(
                        anchor + start, duration, f"fixed.{stage_no}.{job_no}"))
                if lane == "PI":
                    fixed_pi_tail = anchor + math.ceil(hi)
                if lane == "SD":
                    fixed_sd_tail = anchor + math.ceil(hi)
            cpu = rsp = anchor + math.ceil(length)
        for b in stage["blocks"]:
            _, home = homes[b["name"]]
            model.add(sum(incoming[i]) == home["card"])
            stream = home["card"] + home["cart"]
            price = planner.PRICE.transfer(b)
            transfer = math.ceil(price.occupancy(b["bytes"]))
            handover = math.ceil(price.handover_us)
            pi_start = clock(f"pi.start.{i}")
            prev_pi = pi_free[i - 1] if i else 0
            model.add(pi_start >= prev_pi).only_enforce_if(home["ram"].Not())
            if programs:
                model.add(pi_start >= fixed_pi_tail).only_enforce_if(home["ram"].Not())
                for read_start, present in read_starts[i]:
                    model.add(read_start >= fixed_sd_tail).only_enforce_if(present)
            model.add(pi_end[i] == pi_start + transfer).only_enforce_if(home["ram"].Not())
            model.add(pi_free[i] == pi_end[i] + handover * stream).only_enforce_if(home["ram"].Not())
            model.add(pi_free[i] == prev_pi).only_enforce_if(home["ram"])
            model.add(pi_start >= sd_end[i]).only_enforce_if(home["card"])
            gate = b.get("known_after") or stage.get("known_after")
            if gate in stage_end and stage_index[gate] < stage_no:
                model.add(pi_start >= stage_end[gate]).only_enforce_if(home["ram"].Not())
            if "known_at" in b:
                model.add(pi_start >= math.ceil(b["known_at"])).only_enforce_if(home["ram"].Not())
            work_start = clock(f"work.start.{i}")
            model.add(work_start >= rsp)
            model.add(work_start >= pi_end[i]).only_enforce_if(home["ram"].Not())
            model.add(use_end[i] == work_start + math.ceil(b["rsp"]))
            if "alone_cpu_us" in b:
                raise ValueError("the joint solver has no rule for alone_cpu_us yet")
            if "handover" in b:
                stopped, beside = map(math.ceil, b["handover"])
                model.add(work_start >= cpu + stopped)
                model.add(work_start >= rsp + stopped)
                model.add(work_start >= pi_end[i] + stopped).only_enforce_if(home["ram"].Not())
                cpu = work_start + beside
            elif "parallel_cpu_us" in b:
                model.add(work_start >= cpu)
                cpu = use_end[i] + math.ceil(b["cpu"])
            else:
                model.add(use_end[i] >= cpu)
                next_cpu = clock(f"cpu.end.{i}")
                model.add_max_equality(next_cpu, [cpu, work_start])
                cpu = next_cpu + math.ceil(b["cpu"])
            rsp = use_end[i]
            duration = clock(f"landing.duration.{i}")
            landing_live.append(model.new_optional_interval_var(pi_start, duration, rsp,
                                                                home["ram"].Not(), f"landing.{i}"))
            i += 1
        model.add_max_equality(stage_end[stage["op"]], [cpu, rsp])
        prior_stage = stage_end[stage["op"]]
    model.add_cumulative(landing_live, [1] * len(landing_live), slots)
    # The tails above order the streamed packets around the fixed intervals;
    # each fixed recipe already has exclusive use of its lane internally.
    for items in exclusive.values():
        if len(items) > 1:
            model.add_no_overlap(items)
    # Elapsed time, then priced CPU work. Inline kernel work is invariant
    # here, so only start preparation and IRQs can break an elapsed tie.
    starts = sum(1 - homes[b["name"]][1]["ram"] for b in blocks) + sum(p for _, p, _ in groups)
    start_cpu = round(planner.MC.get("cpu_us_per_start", 0) * NS_PER_US) if not planner.D.get("work_source") else 0
    irq_cpu = [round((planner.PRICE.transfer(b).irq_us or 0) * NS_PER_US) for b in blocks]
    cpu = start_cpu * starts + sum(cost * (1 - homes[b["name"]][1]["ram"])
                                    for b, cost in zip(blocks, irq_cpu))
    # Keep the remaining tie deterministic in intent even where CPU costs
    # are absent. There can be at most one PI and one SD start per use.
    starts_max = 2 * n
    cpu_max = start_cpu * starts_max + sum(irq_cpu)
    model.minimize((prior_stage * (cpu_max + 1) + cpu) * (3 * n + 1) + starts)
    if seed and set(seed[1]) <= {members[0] for members, _, _ in groups}:
        seed_homes, seed_far, _ = seed
        seed_far = set(seed_far)
        initial = {b["name"]: "ram" if i in seed_homes else "card" if i in seed_far else "cart"
                   for i, b in enumerate(blocks)}
        for name, (_, modes) in homes.items():
            for mode, lit in modes.items():
                model.add_hint(lit, mode == initial[name])
        # Seed with wide legal commands and serial, non-overlapping work.
        # The replay uses its own times and can exploit the allocated ring.
        model.add_hint(slots, seed_choice[0])
        model.add_hint(pages, seed_choice[2] if seed_far or pinned else 0)

        def hint(name, value):
            model.add_hint(clocks[name], value)

        widest = {}
        for members, _, length in groups:
            if all(k in seed_far for k in members):
                widest[members[0]] = (members, length)
        used = set()
        selected = {}
        for i in sorted(seed_far):
            if i not in used:
                members, length = widest[i]
                selected[i] = (members, length)
                used.update(members)
        for members, presence, _ in groups:
            model.add_hint(presence, members[0] in selected and selected[members[0]][0] == members)
        tick = card_tail = pi_tail = i = 0
        read_for = {}
        last_read = {}
        hint("sd.free.0", 0)
        for stage_no, stage in enumerate(stages):
            cpu = tick + math.ceil(stage["pre_cpu"])
            rsp = cpu + math.ceil(stage["pre_rsp"])
            if stage["op"] in programs:
                length, _, intervals = programs[stage["op"]]
                anchor = max(rsp, pi_tail, card_tail)
                hint(f"fixed.start.{stage_no}", anchor)
                for lane, _, hi in intervals:
                    if lane == "PI":
                        pi_tail = anchor + math.ceil(hi)
                    if lane == "SD":
                        card_tail = anchor + math.ceil(hi)
                cpu = rsp = anchor + math.ceil(length)
            for b in stage["blocks"]:
                ready = max(rsp, cpu, math.ceil(b.get("known_at", 0)))
                mode = initial[b["name"]]
                stream = mode != "ram"
                pi_start = max(ready, pi_tail)
                if mode == "card":
                    if i in selected:
                        members, length = selected[i]
                        read_start = max(pi_start, card_tail)
                        card_tail = read_start + length
                        last_read[members[-1]] = (i, read_start)
                        hint(f"read.begin.{i}.{members[-1]}", read_start)
                        hint(f"read.end.{i}.{members[-1]}", card_tail)
                        for member in members:
                            read_for[member] = card_tail
                            hint(f"sd.end.{member}", card_tail)
                    pi_start = max(pi_start, read_for[i])
                if stream:
                    price = planner.PRICE.transfer(b)
                    pi_end_at = pi_start + math.ceil(price.occupancy(b["bytes"]))
                    pi_tail = pi_end_at + math.ceil(price.handover_us)
                    hint(f"pi.start.{i}", pi_start)
                    hint(f"pi.end.{i}", pi_end_at)
                    if i in last_read:
                        first, read_start = last_read[i]
                        hint(f"page.duration.{first}.{i}", pi_end_at - read_start)
                    ready = pi_end_at
                if "handover" in b:
                    ready += math.ceil(b["handover"][0])
                rsp = ready + math.ceil(b["rsp"])
                hint(f"work.start.{i}", ready)
                hint(f"use.end.{i}", rsp)
                if "handover" in b:
                    cpu = ready + math.ceil(b["handover"][1])
                elif "parallel_cpu_us" in b:
                    cpu = rsp + math.ceil(b["cpu"])
                else:
                    hint(f"cpu.end.{i}", ready)
                    cpu = ready + math.ceil(b["cpu"])
                hint(f"pi.free.{i}", pi_tail)
                hint(f"sd.free.{i + 1}", card_tail)
                if stream:
                    hint(f"landing.duration.{i}", rsp - pi_start)
                i += 1
            tick = max(cpu, rsp)
            hint(f"stage.end.{stage_no}", tick)
    solver, status = proven.solve(model, "token schedule", seconds=seconds)
    if not bounded_status(status):
        return solver.status_name(status), None
    selected = {members[0]: len(members) for members, p, _ in groups if solver.value(p)}
    assignment = {name: next(tag for tag, lit in choices.items() if solver.value(lit))
                  for name, (_, choices) in homes.items()}
    return solver.status_name(status), dict(slots=solver.value(slots), pages=solver.value(pages),
                                           page_bytes=max_command, groups=selected, homes=assignment)


def solve(planner, description, machine, args):
    if description.get("landing_at_entry"):
        raise ValueError("joint search needs a clean landing ring")
    planner.configure(description, machine)
    nominal = certificate(planner, [planner.S])
    low = certificate(planner, [planner.S], conservative=True)
    linked = certificate(planner, [planner.S] * args.repeat)
    unlinked = certificate(planner, [planner.S] * args.repeat, linked=False)
    seed_choice = tuple(args.seed[:3]) + ("first", args.seed[3])
    state, decision = upper_schedule(planner, args.seconds, planner.place(*seed_choice[:4]), seed_choice)
    from_cp = None
    if decision:
        groups = decision["groups"]
        join = seed_choice[1] if planner.POOL and not planner.HOMES else max(groups.values(), default=1)
        choice = (decision["slots"], join, decision["pages"], "first", 1)
        from_cp = planner.run(choice, True, layout=decision)
    # The live planner owns the address pack, permits replay of a known
    # incumbent during a time limit, and checks either outcome independently.
    backup = planner.run(seed_choice, True)
    good = [(kind, attempt, None) for kind, attempt in (("CP-SAT", from_cp), ("seed", backup))
            if attempt and len(attempt) == 9 and isinstance(attempt[1], tuple)]
    if planner.RESERVATIONS and not planner.HOMES:
        # A seed sized before the reservation can fail even when a smaller
        # landing ring or fewer card pages leaves a feasible placement.
        for slots in range(seed_choice[0], 0, -1):
            for pages in range(seed_choice[2], -1, -1):
                choice = (slots, seed_choice[1], pages, *seed_choice[3:])
                if choice != seed_choice:
                    trial = planner.run(choice)
                    if isinstance(trial[1], tuple):
                        good.append(("repacked", trial, None))
                if planner.POOL:
                    for budget in planner.retention_budgets(*choice[:4]):
                        options = {"keep_bytes": budget}
                        trial = planner.run(choice, layout=options)
                        if isinstance(trial[1], tuple):
                            good.append(("repacked retention", trial, options))
    if not good:
        raise ValueError(f"no checked incumbent: CP-SAT {state}, replay {backup[:2]}")
    basis, best, options = min(good, key=lambda item: planner.replay_rank(item[1][1]))
    if len(best) == 2:
        best = planner.run(best[0], True, layout=options)
    choice, result, homes, transfers, reads, ram, _, _, uses = best
    geometry = ram["geometry"]
    def name(key):
        return f"{key[0]}:{key[1]}"

    encoded_geometry = asdict(geometry)
    for lease in encoded_geometry["leases"]:
        for endpoint in ("start", "end"):
            if not math.isfinite(lease[endpoint]):
                del lease[endpoint]
    plan = {"homes": [[space, addr, size, name(key)] for space, addr, size, key in homes],
            "transfers": [dict(t, name=name(t["name"])) for t in transfers],
            "reads": [dict(r, names=[name(key) for key in r["names"]]) for r in reads],
            "uses": [dict(u, name=name(u["name"])) for u in uses],
            "memory": {space: [[*w, ""] for w in windows]
                       for space, windows in geometry.windows.items()},
            "choice": choice, "layout_basis": "packed", "geometry": encoded_geometry}
    geometry.check_schedule(plan)
    return {"model": description["model"], "phase": "later token", "inline_compute": True,
            "replay_ms": ram["elapsed_ms"], "measured_ms": description.get("measured_ms"),
            "nominal": nominal, "low": low, "gap_ms": ram["elapsed_ms"] - nominal["ms"],
            "incumbent": basis,
            **({"retained_ram_budget_bytes": options["keep_bytes"]} if options else {}),
            "cp_status": state, "cp_replay_ms": (from_cp[1][0]
                          if from_cp and len(from_cp) == 9 and isinstance(from_cp[1], tuple) else None),
            "cp_rejection": from_cp[1] if from_cp and isinstance(from_cp[1], str) else None,
            "busy_ms": result[1], "token_pieces": ram["token_pieces"],
            "reserved_work": ram["reserved_work"], "stretch_bins_ms": planner.BINS_MS, "cpu_polling": "idle",
            "reply_bound_linked_ms": linked["ms"], "reply_bound_unlinked_ms": unlinked["ms"],
            "reply_steps": args.repeat, "plan": plan}



def linked_homes(layout):
    """Build the exact home map accepted by the live replay."""
    from linked_layout import checked_geometry, geometry_dict

    geometry = checked_geometry(layout)
    data = geometry_dict(layout)
    cart = {}
    for row in layout["homes"]:
        if row["space"] == "cart":
            cart[row["object"]] = row["address"]
    data["leases"] = [row for row in data["leases"] if row["name"] not in cart
                      or row["space"] != "cart"]
    return dict(ram=list(data["resident"]), cart=cart, geometry=data,
                reservations=data["reservations"], landing=geometry.landing.ring_bytes)


def reply_floor(planner, description, machine, case):
    """All-layout service floor for every prefix of a fixed reply workload.

    Accept only prompt work declared invariant across the layout search. Later
    card/PI traffic is relaxed to fractional retention and no setup delay.
    Simultaneous resources combine by maximum, including across token cuts.
    """
    from workload import expand, expand_host_jobs, expand_packets

    totals = dict(CPU=0., RSP=0., PI=0., SD=0.)
    for lane in ("CPU", "RSP"):
        totals[lane] = sum(math.floor(j.get("work_ns", 0)) for j in case["mandatory_prompt"]
                           if j["resource"] == lane) / 1_000_000
    compute = max(totals["CPU"], totals["RSP"])
    floors = [dict(totals, **{"stage compute":compute})]
    ram = machine["memory"]["rdram_total"]
    cart = machine["cart"]["total"]
    # Refills depend on the layout, so no floor may count on them.
    layout_sensitive = any(source.get(key) for source in (description, case) for key in ("layout_memory", "cpu_refills"))
    description = {key: value for key, value in description.items() if key not in ("layout_memory", "cpu_refills")}
    for route in case["routes"]:
        doc = expand_host_jobs(expand_packets(expand(dict(description, routes=route)), machine), machine)
        planner.configure(doc, machine)
        use = {}
        for stage in planner.S:
            stage_work = {}
            for host, field in (("CPU", "cpu"), ("RSP", "rsp")):
                ns = math.floor(1000 * stage[f"pre_{field}"])
                ns += sum(math.floor(1000*b[field]) for b in stage["blocks"])
                if not layout_sensitive:
                    ns += sum(math.floor(1000*j["work_us"]) for j in stage.get("program", ())
                              if j["resource"] == host)
                stage_work[host] = ns / 1_000_000
                totals[host] += stage_work[host]
            compute += max(stage_work.values())
            for block in stage["blocks"]:
                name = block.get("pool", block["name"])
                pool = planner.POOL.get(name, {})
                if block.get("home") != "ram" and pool.get("home") != "ram":
                    use[name] = max(use.get(name, 0), block["bytes"])
        size = sum(use.values())
        pi_rate = max(price.rate_MBps for price in planner.PRICE.pi.values())
        sd_rate = max(price.rate_MBps for price in planner.PRICE.sd.values())
        totals["PI"] += math.floor(1000 * max(0, size - ram) / pi_rate) / 1_000_000
        totals["SD"] += math.floor(1000 * max(0, size - ram - cart) / sd_rate) / 1_000_000
        floors.append(dict(totals, **{"stage compute":compute}))
    return floors



def place_reply_leases(leases, windows, occupied, anchors, *, seconds):
    """Place scratch claims across the replay's actual live intervals.

    The same address variable participates in each recorded reply, with
    different deadlines and sizes for that reply. Unlisted memory is usable
    only within the linked windows.
    """
    from geometry import PlacementError

    model = cp_model.CpModel()
    descriptions = {}
    for lease in leases:
        name = lease["name"]
        size = lease["bytes"]
        align = lease.get("alignment", 16)
        slope = lease.get("bytes_per_position", 0)
        if name in descriptions or min(size, align) < 1 or slope < 0:
            raise PlacementError(f"invalid reply lease {name}")
        largest = max(size + slope * marks["position"] for marks in anchors)
        domains = [(math.ceil(lo / align), (hi-largest)//align)
                   for lo,hi in windows if hi - lo >= largest]
        domains = [(lo,hi) for lo,hi in domains if lo <= hi]
        if not domains:
            raise PlacementError(f"cannot fit {name} in a linked RDRAM window")
        slot = model.new_int_var_from_domain(cp_model.Domain.from_intervals(domains), name)
        if "address" in lease:
            address = lease["address"]
            if address % align:
                raise PlacementError(f"unaligned reply lease {name}")
            model.add(slot == address//align)
        descriptions[name] = lease, slot * align
    for existing, marks in zip(occupied, anchors, strict=True):
        intervals = []
        for name, (lease, address) in descriptions.items():
            begin, end = (marks[lease[key]] for key in ("from","to"))
            size = lease["bytes"] + marks["position"] * lease.get("bytes_per_position", 0)
            if begin >= end:
                raise PlacementError(f"empty live window for {name}")
            intervals.append((address, size, begin, end, name))
        for address, size, begin, end, name in existing:
            if any(begin < b and a < end for _,_,a,b,_ in intervals[:len(descriptions)]):
                intervals.append((address, size, begin, end, name))
        for index, (address, size, begin, end, name) in enumerate(intervals[:len(descriptions)]):
            for other, width, lo, hi, label in intervals[index+1:]:
                if end <= lo or hi <= begin:
                    continue
                lower = model.new_bool_var(f"{name} below {label}")
                model.add(address + size <= other).only_enforce_if(lower)
                model.add(other + width <= address).only_enforce_if(lower.Not())
    solver, status = proven.solve(model, "reply leases", seconds=seconds)
    if not bounded_status(status):
        raise PlacementError(f"reply lease fit: {solver.status_name(status)}")
    return {name:solver.value(address) for name, (_,address) in descriptions.items()}


def reply_occupancy(details, transfers, waits, prompt_tokens, walls):
    """Project timed reservations and physical destinations from the replay."""
    def ns(us):
        return round(us*1000)

    marks = {f"{name}.{edge}": round(value*1_000_000)
             for name, extent in details["stage_times_ms"].items()
             for edge, value in zip(("start","end"), extent)}
    marks["reply.start"], marks["reply.end"] = 0, round(walls[-1]*1_000_000)
    marks["position"] = prompt_tokens + len(walls) - 1
    epoch = [0, round(walls[0]*1_000_000), round(walls[min(1,len(walls)-1)]*1_000_000)]
    epoch_time = {-math.inf: 0, math.inf: marks["reply.end"], **dict(enumerate(epoch))}
    geometry = details["geometry"]
    regions = [(x.address, x.size, epoch_time[x.start], epoch_time[x.end], x.name)
               for x in geometry.leases if x.space == "ram"]
    align = geometry.landing.alignment
    regions.extend((t["to"], ((t["bytes"]+align-1)//align)*align,
                    ns(t["start"]), ns(t["released"]), "PI landing")
                   for t in transfers)
    regions.extend((addr, geometry.landing.fit, lo, hi, "fixed program landing")
                   for addr in geometry.landing.blocks for lo,hi in waits if hi > lo)
    return marks, regions

def solve_replies(planner, description, machine, cases, layouts, lengths, *, seconds=None):
    from geometry import reservation_rows

    cases, layouts, lengths = tuple(cases), tuple(layouts), tuple(lengths)
    result = _solve_replies(planner, description, machine, cases, layouts, lengths, seconds=seconds)

    def clean(document):
        rows = document.get("fixed", ())
        return dict(document, fixed=[row for row in rows if not reservation_rows([row])])

    def clean_homes(homes):
        return dict(homes, reservations=[]) if homes else homes

    if (reservation_rows(description.get("fixed", ())) or
            any(reservation_rows((row.get("layout") or {}).get("fixed", ())) or
                (row.get("homes") or {}).get("reservations") for row in layouts)):
        baseline_layouts = [dict(row, layout=clean(row["layout"])) if "layout" in row
                            else dict(row, homes=clean_homes(row.get("homes"))) for row in layouts]
        baseline = _solve_replies(planner, clean(description), machine, cases, baseline_layouts,
                                  lengths, seconds=seconds)
        costs = []
        for before, after in zip(baseline["layout"]["rows"], result["layout"]["rows"]):
            def times(row):
                return dict(first_ms=row["first_ms"], later_token_ms=row["later_ms"]/(row["length"]-1)
                            if row["length"] > 1 else None, reply_ms=row["wall_ms"],
                            cpu_ms=row["cpu_ms"])
            prior, current = times(before), times(after)
            costs.append(dict(prompt=after["prompt"], length=after["length"], baseline=prior,
                              reserved=current, delta={key: value-prior[key] if value is not None else None
                                                       for key, value in current.items()}))
        result["reservation_cost"] = dict(baseline_layout=baseline["layout"]["name"], rows=costs)
    return result


def _solve_replies(planner, description, machine, cases, layouts, lengths, *, seconds):
    """Score the same linked geometry across recorded replies and lengths.

    Layouts provide the checked incumbent neighborhood. Each case supplies
    its layout-specific prompt programs and the invariant prompt work used
    by the separate all-layout certificate. Reply length includes first token.
    """
    from geometry import PlacementError
    from program_images import reload_cost
    from reply import apply_expert_order, card_program, replay_case
    from replay_idle import BINS_MS, piece_count

    cases, lengths, layouts = tuple(cases), tuple(lengths), tuple(layouts)
    if (not cases or not layouts or not lengths or
            any(type(n) is not int or n < 1 for n in lengths) or
            any(len(case["routes"]) < max(lengths)-1 for case in cases)):
        raise ValueError("need layouts, cases, and enough routes for every reply length")
    floors = [reply_floor(planner, description, machine, case) for case in cases]
    records, rejected = [], {}
    if len({layout["name"] for layout in layouts}) != len(layouts):
        raise ValueError("duplicate layout name")
    variants = [(layout, False) for layout in layouts]
    for layout in layouts:
        orders = layout.get("read_ahead_orders", description.get("read_ahead_orders", ()))
        if orders:
            variants.extend((layout, order) for order in orders)
        elif description.get("read_ahead"):
            variants.append((layout, True))
    for index, (layout, read_ahead) in enumerate(variants):
        name = layout["name"]
        if read_ahead:
            name = f"{name}/read-ahead-{index}"
        try:
            homes = linked_homes(layout["layout"]) if "layout" in layout else layout.get("homes")
            reload_first, reload_later, unpriced = reload_cost(layout.get("layout", {}), machine)
            rows, occupancy, anchors = [], [], []
            for case, prefix_floors in zip(cases, floors):
                work = dict(description, homes=homes)
                linked_reads = case.get("read_ahead_layers", {}).get(layout["name"])
                if linked_reads is not None:
                    work["read_ahead_layers"] = linked_reads
                cold = case.get("cold", True)
                memory = dict(description.get("layout_memory") or {},
                              **case.get("layout_memory", {}).get(layout["name"], {}))
                if memory:
                    if "layout" in layout:
                        memory["layout"] = layout["layout"]
                    work["layout_memory"] = memory
                refills = case.get("cpu_refills", {}).get(layout["name"]) or layout.get("cpu_refills")
                if refills:
                    work["cpu_refills"] = refills
                program = case["prompts"][layout["name"]]
                order = layout.get("prompt_sd_order", {}).get(case["name"])
                if order is not None or any("sector" in j for j in program if j["resource"] == "SD"):
                    program = card_program(program, order, homes["geometry"], machine["sd"])
                from prices import prompt_pi_join_margin_us
                pi_join_ms = prompt_pi_join_margin_us(program, machine) / 1000
                routes = apply_expert_order(work, case["routes"], layout.get("expert_order", {}))
                horizons = max(lengths) - 1
                receipt = dict(occupancy=bool(layout.get("rdram_leases")))
                walls, cpu = replay_case(planner, work, machine, program, routes[:horizons],
                                         layout["choice"], receipt=receipt,
                                         read_ahead=read_ahead, cold=cold)
                if receipt["occupancy"]:
                    occupancy_input = {key: receipt[key] for key in ("details", "transfers", "waits")}
                    marks, regions = reply_occupancy(**occupancy_input, walls=walls,
                                                     prompt_tokens=case["prompt_tokens"])
                    anchors.append(marks)
                    occupancy.append(regions)
                for length in lengths:
                    details = receipt["details"]
                    prefix_walls, prefix_cpu = walls, cpu
                    if length < max(lengths) and (work.get("fixed") or
                                                 (homes or {}).get("reservations")):
                        prefix = {}
                        prefix_walls, prefix_cpu = replay_case(planner, work, machine, program,
                                                               routes[:length-1], layout["choice"],
                                                               receipt=prefix,
                                                               read_ahead=read_ahead, cold=cold)
                        details = prefix["details"]
                    first = prefix_walls[0] + reload_first + pi_join_ms
                    replay_wall = prefix_walls[length-1] + reload_first + (length-1)*reload_later
                    wall = replay_wall + pi_join_ms
                    floor = prefix_floors[length-1]
                    resource = max(floor, key=floor.get)
                    if floor[resource] > wall + 1e-8:
                        raise ValueError("resource floor exceeds checked replay")
                    rows.append(dict(prompt=case["name"], prompt_tokens=case["prompt_tokens"],
                                     length=length, wall_ms=wall, first_ms=first,
                                     **({"prompt_pi_join_margin_ms": pi_join_ms,
                                         "wall_before_pi_join_margin_ms": replay_wall} if pi_join_ms else {}),
                                     later_ms=wall-first, cpu_ms=sum(prefix_cpu[:length]),
                                     cpu_first_ms=prefix_cpu[0], cpu_later_ms=sum(prefix_cpu[1:length]),
                                     bound_ms=floor[resource], resource=resource,
                                     token_pieces=details["token_pieces"][:length], cpu_refills=details["cpu_refills"],
                                     **({"read_ahead": details["read_ahead"]}
                                        if "read_ahead" in details else {}),
                                     **({"layout_memory": [job for job in details["layout_memory"]
                                                         if job["stage"] == "prompt" or
                                                         int(job["stage"].split(".")[1]) < length - 1]}
                                        if "layout_memory" in details else {}),
                                     reserved_work=[job for job in details.get("reserved_work", ())
                                                    if job["token"] < length]))
            scratch = {}
            if anchors:
                windows = receipt["details"]["geometry"].windows["ram"]
                scratch = place_reply_leases(layout["rdram_leases"], windows,
                                             occupancy, anchors, seconds=seconds)
        except PlacementError as error:
            rejected[name] = str(error)
            continue
        records.append(dict(name=name, rows=rows, homes=homes, scratch=scratch,
                            **({"read_ahead_order": read_ahead} if read_ahead else {}),
                            **({"program_faults_unpriced": unpriced} if unpriced else {}),
                            expert_order=layout.get("expert_order", {}),
                            prompt_sd_order=layout.get("prompt_sd_order", {})))
    if not records:
        raise ValueError(f"no checked reply layout: {rejected}")

    # Each record is already a complete checked incumbent. Compare the
    # exact replay totals before considering fragmentation.
    def rank(record):
        rows = record["rows"]
        return (math.fsum(row["wall_ms"] for row in rows),
                math.fsum(row["cpu_ms"] for row in rows),
                sum(piece_count(row["token_pieces"]) for row in rows))

    winner = min(range(len(records)), key=lambda i: rank(records[i]))
    rows = records[winner]["rows"]
    bound = sum(x["bound_ms"] for x in rows)/len(rows)
    wall = sum(x["wall_ms"] for x in rows)/len(rows)
    return dict(layout=records[winner], evaluated=records, rejected=rejected, wall_ms=wall,
                bound_ms=bound, gap_ms=wall-bound, stretch_bins_ms=BINS_MS, cpu_polling="idle")

def main(planner=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", type=Path)
    parser.add_argument("machine", type=Path)
    parser.add_argument("--seed", type=int, nargs=4, metavar=("LANDINGS", "GROUP", "PAGES", "OVERLAP"),
                        required=False)
    parser.add_argument("--seconds", type=float, help="stop early; default: run until proven")
    parser.add_argument("--reply", type=Path,
                        help="recorded cases, shared linked layouts, and reply lengths")
    parser.add_argument("--repeat", type=int, default=1, help="repeat the timed sample for a carry-over check")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if planner is None:
        import plan as planner
    description, machine = read_inputs(args.description, args.machine)
    if args.reply:
        data = json.loads(args.reply.read_text())
        result = solve_replies(planner, description, machine, data["cases"], data["layouts"],
                               data["lengths"], seconds=args.seconds)
    else:
        if args.seed is None:
            parser.error("--seed is required for a single-token solve")
        result = solve(planner, description, machine, args)
    result["solves"] = proven.RUNS
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({name: value for name, value in result.items() if name not in {"plan", "evaluated", "solves"}}, indent=2))
    print("\n".join(proven.report()))


if __name__ == "__main__":
    main()
