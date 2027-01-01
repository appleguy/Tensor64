"""One physical prompt program and successive routed tokens of a reply."""
from copy import deepcopy

from geometry import PlacementError
from replay_idle import card_idle, describe, program_reads
from io_program import run_program
from prompt_reads import run_options
from cache_cost import charge
from layout_service import attach_layout_service, prefix_layout_trace
from prices import priced_banks, prompt_pi_join_margin_us
from workload import ONCE, expand


def routed_stages(description, routes):
    tokens = []
    for index, route in enumerate(routes):
        prefix = f"token.{index}."
        workload = expand(dict(description, routes=route))
        for stage_index, stage in enumerate(workload["stages"]):
            local = deepcopy(stage)
            local["op"] = prefix + local["op"]
            local["token_start"] = stage_index == 0
            for use in (local, *local["blocks"]):
                if "known_after" in use:
                    use["known_after"] = prefix + use["known_after"]
            tokens.append(local)
    return tokens


def evaluate(planner, description, machine, prompt, routes, choice):
    """Replay the same homes across a cold and a preloaded prompt.

    The prompt input supplies the two physical schedules. Each later route maps
    layer IDs to expert IDs. One scheduler pass preserves later-token carry
    across route boundaries. Addresses in a fixed prompt program must already
    have been checked by the caller.
    """
    if not routes:
        raise ValueError("reply requires at least one later route")
    tokens = routed_stages(description, routes)
    output = {}
    for state in ("cold", "preloaded"):
        workload = dict(description)
        for key in ONCE:
            workload.pop(key, None)
        first = dict(op="prompt", phase="other", pre_cpu=0, pre_rsp=0, blocks=[],
                     program=prompt[state])
        workload.update(stages=[first, *tokens], score_once=True)
        if state in prompt.get("layout_memory", {}):
            workload["layout_memory"] = prompt["layout_memory"][state]
        prefix_layout_trace(workload, len(routes))
        planner.configure(workload, machine)
        result = planner.run(choice, emit=True)
        if len(result) != 9:
            raise ValueError(f"no address-checked later-token plan: {result[1]}")
        _, stats, _, _, _, details, _, _, _ = result
        first_ms = details["stage_times_ms"]["prompt"][1]
        ends = {}
        for name, (_, end) in details["stage_times_ms"].items():
            if name.startswith("token."):
                index = int(name.split(".")[1])
                ends[index] = end
        previous = first_ms
        later = []
        for index in range(len(routes)):
            later.append(ends[index] - previous)
            previous = ends[index]
        output[state] = dict(first_ms=first_ms, later_ms=later, reply_ms=previous,
                             cpu_ms=stats[1]["cpu"], card_busy_ms=stats[1]["card"])
    return output


def prompt_program(workload, *, pi_class, sd_class, preloaded=()):
    """Adapt the first-token certificate graph to the fixed-order replay.

    Only explicit transfer IDs may be elided for the ROM variant. The
    remaining transfer and compute dependencies still constrain the replay.
    """
    from collections import defaultdict, deque

    jobs = workload["jobs"]
    by_name = {job["id"]: job for job in jobs}
    if len(by_name) != len(jobs):
        raise ValueError("duplicate prompt job")
    preloaded = set(preloaded)
    if any(name not in by_name or not by_name[name].get("bytes") for name in preloaded):
        raise ValueError("preloaded IDs must name prompt transfers")
    after = {job["id"]: tuple(dict.fromkeys(
        (*job.get("after", ()), *job.get("ordered_after", ()), *job.get("landing_after", ()))
    )) for job in jobs}
    # A producer's declaration order is the fallback issue order.
    # Event exporters can supply the actual issue sequence for each lane.
    declared = defaultdict(list)
    for job in jobs:
        if job["resource"] != "fence":
            declared[job["resource"]].append(job["id"])
    for lane, names in workload.get("issue_order", {}).items():
        if len(names) != len(set(names)) or set(names) != set(declared[lane]):
            raise ValueError(f"issue order does not cover {lane} exactly once")
        declared[lane] = names
    for names in declared.values():
        for previous, current in zip(names, names[1:]):
            after[current] = tuple(dict.fromkeys((*after[current], previous)))
    followers = defaultdict(list)
    for name, dependencies in after.items():
        for source in dependencies:
            if source not in by_name:
                raise ValueError(f"missing prompt predecessor {source}")
            followers[source].append(name)
    incoming = {name: len(dep) for name, dep in after.items()}
    available = deque(name for name, degree in incoming.items() if degree == 0)
    rows = []
    while available:
        name = available.popleft()
        source = by_name[name]
        resource = source["resource"]
        size = source.get("bytes", 0)
        row = dict(id=name, after=after[name])
        if "ready_ns" in source:
            row["ready_us"] = source["ready_ns"] / 1000
        if name in preloaded or resource == "fence" or (resource in {"SD", "PI"} and not size):
            row.update(resource="fence")
        elif resource in {"PI", "SD"}:
            if source.get("work_ns"):
                raise ValueError("prompt transfer work needs a separate job")
            starts = source.get("starts", 0) + source.get("ordered_starts", 0)
            lane_class = resource.lower() + "_class"
            key = source.get(lane_class, pi_class if resource == "PI" else sd_class)
            if resource == "PI" and not starts:
                raise ValueError("prompt PI data needs a counted start")
            row.update(resource=resource, bytes=size, starts=starts, **{lane_class:key})
            if resource == "PI" and "prompt_pi_join_members" in source:
                row["prompt_pi_join_members"] = source["prompt_pi_join_members"]
            if resource == "SD" and "jumps" in source:
                row["jumps"] = source["jumps"]
        else:
            row.update(resource=resource, work_us=source.get("work_ns", 0)/1000)
        rows.append(row)
        for follower in followers[name]:
            incoming[follower] -= 1
            if incoming[follower] == 0:
                available.append(follower)
    if len(rows) != len(jobs):
        raise ValueError("cyclic prompt graph")
    return rows

def replay_case(planner, description, machine, program, routes, choice, *, receipt=None,
                read_ahead=None, cold=True):
    """Return one prefix-scored reply using the same addresses for every token."""
    prompt_pi_join_margin_us(program, machine)
    tokens = routed_stages(description, routes)
    workload = dict(description)
    for key in ONCE:
        workload.pop(key, None)
    prefix_layout_trace(workload, len(routes))
    program = priced_copying(program, machine)
    for stage in tokens:
        if "program" in stage:
            stage["program"] = priced_copying(stage["program"], machine)
    first = dict(op="prompt", phase="other", pre_cpu=0, pre_rsp=0, blocks=[], program=program)
    if cold:
        options = run_options(description, read_ahead)
        if options:
            first["read_ahead"] = options
    if description.get("prompt_program_marks"):
        first["program_marks"] = description["prompt_program_marks"]
    has_reservations = bool(workload.get("fixed") or (workload.get("homes") or {}).get("reservations"))
    if not routes and not has_reservations:
        if receipt is not None and receipt.get("occupancy"):
            raise PlacementError("timed reply leases need a later route")
        from prices import BuildPrices
        from workload import expand_host_jobs
        prompt = expand_host_jobs(dict(workload, stages=[first]), machine)
        if "layout_memory" in prompt:
            prompt = attach_layout_service(prompt, machine)
        prompt, refills = charge(prompt)
        prices = BuildPrices(prompt, machine)
        pi = lambda key: prices.transfer({"name": "prompt", "pi_class": key})
        sd = lambda key: prices.read({"sd_class": key})
        intervals = []
        reads, trace = {}, {}
        end, work, _ = run_program(prompt["stages"][0]["program"], pi, sd_price=sd,
                                   intervals=intervals, edges=trace if receipt is not None else None,
                                   read_ahead=first.get("read_ahead"), read_receipt=reads)
        if receipt is not None:
            lanes = {lane: [(lo, hi) for kind, lo, hi in intervals if kind == lane]
                     for lane in ("CPU", "RSP")}
            details = dict(token_pieces=[describe(lanes, 0., end)], cpu_refills=refills)
            details["card_idle"] = card_idle(
                program_reads(prompt["stages"][0]["program"], trace, 0., first.get("read_ahead")),
                [(lo, hi) for kind, lo, hi in intervals if kind == "SD"], 0., end)
            if reads:
                reads["work_us"] = work
                reads["idle_us"] = {lane: end-work[lane] for lane in work}
                details["read_ahead"] = reads
            if description.get("emit_program_edges"):
                details["program_edges_us"] = {"prompt": trace}
            if "layout_memory_report" in prompt:
                details["layout_memory"] = prompt["layout_memory_report"]
            receipt.update(details=details)
        return [end / 1000], [work["CPU"] / 1000]
    for stage in tokens:
        if not stage["op"].startswith("token.0."):
            break
        stage.setdefault("known_after", "prompt")
    workload.update(stages=[first, *tokens], score_once=True, replay_epoch=0)
    planner.configure(workload, machine)
    result = planner.run(choice, emit=True)
    if len(result) != 9:
        raise PlacementError(f"no address-checked reply: {result[1]}")
    _, _, _, transfers, reads, details, _, _, _ = result
    stage_times = details["stage_times_ms"]
    ends = {}
    for stage in tokens:
        index = int(stage["op"].split(".")[1])
        ends[index] = stage_times[stage["op"]][1]
    first_ms = stage_times["prompt"][1]
    walls = [first_ms, *ends.values()]
    cpu = [0.] * len(walls)
    for stage in planner.S:
        index = int(stage["op"].split(".")[1]) + 1 if stage["op"].startswith("token.") else 0
        cpu[index] += stage["pre_cpu"] + stage.get("parallel_cpu_us", 0)
        cpu[index] += sum(b["cpu"] + b.get("parallel_cpu_us", 0) for b in stage["blocks"])
        if "program" in stage:
            pi = lambda key: planner.PRICE.transfer({"name": stage["op"], "pi_class": key})
            sd = lambda key: planner.PRICE.read({"sd_class": key})
            _, work, _ = run_program(stage["program"], pi, sd_price=sd)
            cpu[index] += work["CPU"]
    block_tokens = [int(stage["op"].split(".")[1]) + 1
                    for stage in planner.S[1:] for _ in stage["blocks"]]
    if planner.PRICE.profile == "legacy-machine" and not planner.D.get("work_source"):
        start = machine.get("cpu_us_per_start", 0.)
        for transfer in transfers:
            cpu[block_tokens[transfer["i"]]] += start
        for read in reads:
            cpu[block_tokens[read["uses"][0]]] += start
    else:
        for transfer in transfers:
            block = planner.B[transfer["i"]]
            cpu[block_tokens[transfer["i"]]] += planner.PRICE.transfer(block).irq_us or 0.
    if "read_ahead" in details:
        cpu[0] += details["read_ahead"]["cpu_us"]
    if receipt is not None:
        waits = [(round(stage_times[s["op"]][0]*1_000_000),
                  round(stage_times[s["op"]][1]*1_000_000)) for s in planner.S if "program" in s]
        receipt.update(details=details, transfers=transfers, waits=waits)
    return walls, [us / 1000 + reserved for us, reserved in zip(cpu, details["reserved_cpu_ms"])]


def card_program(jobs, order, geometry, policy):
    """Apply a permitted card issue order, preserving compute issue and data edges."""
    from collections import defaultdict
    from heapq import heapify, heappop, heappush

    by_name = {job["id"]: dict(job) for job in jobs}
    by_lane = defaultdict(list)
    for job in jobs:
        by_lane[job["resource"]].append(job["id"])
    if len(by_name) != len(jobs):
        raise PlacementError("duplicate IDs in card program")
    if order is not None:
        if len(order) != len(by_lane["SD"]) or set(order) != set(by_lane["SD"]):
            raise PlacementError("card order must cover each SD job exactly once")
        by_lane["SD"] = order

    page_release = {}
    for name in by_lane["SD"]:
        job = by_name[name]
        if "sector" not in job:
            if order is not None:
                raise PlacementError("fixed-timing card jobs cannot be reordered")
            continue
        page = job["page"]
        release = job["page_release"]
        if (type(page) is not int or not 0 <= page < len(geometry["pages"]) or
                job["bytes"] > geometry["pages"][page][1] or
                release == name or release not in by_name):
            raise PlacementError(f"invalid page lease for {name}")
        released = by_name[release]
        released["after"] = (*released.get("after", ()), name)
        if page in page_release:
            job["post_after"] = (*job.get("post_after", ()), page_release[page])
        page_release[page] = release
        job["sd_policy"] = policy
        job.setdefault("cart_address", geometry["pages"][page][0])
    dependencies = {name: set(job.get("after", ())) | set(job.get("after_start", ())) |
                    set(job.get("post_after", ())) | set(job.get("copying_from", ())) | set(job.get("bank_pi_from", ())) for name,job in by_name.items()}
    for lane, names in by_lane.items():
        if lane != "fence":
            for previous, name in zip(names,names[1:]):
                dependencies[name].add(previous)
    for name, job in by_name.items():
        dependencies[name].update(job.get("read_ahead_polls", ()))
        if "read_ahead_on_idle" in job:
            dependencies[name].add(job["read_ahead_on_idle"])
    followers = defaultdict(list)
    rank = {name: index for index,name in enumerate(by_name)}
    for name, needed in dependencies.items():
        for source in needed:
            if source not in by_name:
                raise PlacementError(f"{name} has unknown prerequisite {source}")
            followers[source].append(name)
    queue = [(rank[name],name) for name, needed in dependencies.items() if not needed]
    heapify(queue)
    result = []
    while queue:
        _, name = heappop(queue)
        result.append(by_name[name])
        for successor in followers[name]:
            dependencies[successor].remove(name)
            if not dependencies[successor]:
                heappush(queue, (rank[successor],successor))
    if len(result) != len(jobs):
        raise PlacementError("card order violates a release or data dependency")
    return result


def apply_expert_order(description, routes, orders):
    """Apply a shared listed permutation while filtering to the recorded route."""
    selected = []
    for route in routes:
        result = dict(route)
        for layer, order in orders.items():
            if layer not in route or layer not in description.get("route_layers", {}):
                raise PlacementError(f"SD order references unknown layer {layer}")
            experts = set(description["route_layers"][layer])
            if len(order) != len(experts) or set(order) != experts:
                raise PlacementError(f"SD order does not cover layer {layer}")
            active = set(route[layer])
            if not active <= experts:
                raise PlacementError(f"unknown routed expert for {layer}")
            result[layer] = [expert for expert in order if expert in active]
        selected.append(result)
    return selected

def priced_copying(jobs, machine):
    """Attach sourced PI overlap tables to explicitly classified transfers."""
    jobs = [priced_banks(job, machine) if "bank_class" in job else job for job in jobs]
    tables = machine.get("pi_overlap", {})
    result = []
    for job in jobs:
        if "overlap_class" not in job:
            result.append(job)
            continue
        key = job["overlap_class"]
        row = tables.get(key)
        if job["resource"] != "PI" or not row or not row.get("source"):
            raise PlacementError(f"missing sourced PI contention price {key}")
        if not job.get("copying_from"):
            raise PlacementError(f"{job['id']} needs counted copy intervals")
        samples = [tuple(sample) for sample in row["samples"]]
        if (not samples or len({sample[0] for sample in samples}) != len(samples) or
                any(min(size,idle,copying) <= 0 or copying < idle for size,idle,copying in samples)):
            raise PlacementError(f"invalid PI contention price {key}")
        result.append(dict(job, overlap_samples=sorted(samples)))
    return result
