"""One physical prompt program and successive routed tokens of a reply."""
from copy import deepcopy

from workload import expand


def evaluate(planner, description, machine, prompt, routes, choice):
    """Replay the same homes across a cold and a preloaded prompt.

    The prompt input supplies the two physical schedules. Each later route maps
    layer IDs to expert IDs. One scheduler pass preserves later-token carry
    across route boundaries. Addresses in a fixed prompt program must already
    have been checked by the caller.
    """
    tokens = []
    if not routes:
        raise ValueError("reply requires at least one later route")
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
    output = {}
    for state in ("cold", "preloaded"):
        workload = dict(description)
        for key in ("output", "routes", "route_layers"):
            workload.pop(key, None)
        first = dict(op="prompt", phase="other", pre_cpu=0, pre_rsp=0, blocks=[],
                     program=prompt[state])
        workload.update(stages=[first, *tokens], score_once=True)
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
