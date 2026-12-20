"""Run an N1 Keras Functional graph through the Tick event scheduler.

This path prices a one-token workload. It cannot execute model arithmetic. Input
is data only. The N1 graph reader and the M19 cost model are trusted local code.
The first scheduling policy keeps canonical compute order and permits a bounded
number of operations of PI lookahead. There are no cross-token resident weights.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

from .resource_dag import Task, chrome_trace
from .resource_frontier import schedule_frontier

WORKSPACE = Path(__file__).resolve().parents[3]
L1 = WORKSPACE / "codesign/l1-20261211"
DEFAULT_STACK = L1 / "lead/stack-20261219"
DEFAULT_PLANNER = L1 / "cycle-12b-20261212/integrated-20261214/unified-planner-20261217"
CAPACITY = {"CPU": 1, "PI": 1, "RSP": 1}
TICKS_PER_SECOND = 1_000_000   # M19's service costs are integer microseconds.


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def reader(stack):
    """Make one explicit local N1 checkout available, never a path from a graph."""
    stack = Path(stack).resolve(strict=True)
    source = stack / "n1stack/planning.py"
    require(source.is_file(), "Set --stack to the checked-out N1 graph project")
    saved = sys.path[:]
    try:
        sys.path.insert(0, str(stack))
        module = importlib.import_module("n1stack.planning")
        require(Path(module.__file__).resolve() == source, "another N1 reader is already imported")
        yield module
    finally:
        sys.path[:] = saved


def attention_contract(problem, visits):
    """Check the v1 M19 projection schedule and report logical KV ownership.

    The planner models weights and aggregate resident bytes. It has no KV
    addresses. A history key identifies a logical stream, never a physical
    address or evidence that the decoder wrote the intended bytes.
    """
    ops = {op["id"]: op for op in problem["ops"]}
    blocks = {block["id"]: block for block in problem["blocks"]}
    users = defaultdict(list)
    streams = {}
    expected = [(role, turn) for turn in (1, 2, 3) for role in "ABCDE"]
    require(len(visits) == len(expected), "incomplete attention visits")

    def chain(site, parent, parts, successor):
        for suffix, weight, count in parts:
            for index in range(count):
                name = f"{site}.{suffix}.{index}"
                block = f"{weight}.{index}"
                op = ops.get(name)
                require(op and op["group"] == site and op["unit"] == "RSP"
                        and type(op["dur"]) is int and op["dur"] > 0
                        and op["reads"] == [block] and parent in op["deps"],
                        f"{name} missing, miswired or incorrectly priced")
                users[block].append(name)
                parent = name
        require(successor in ops and parent in ops[successor]["deps"],
                f"{successor} bypasses attention")

    for site, parent in (("stem0", "embed"), ("stem1", "ngram.gate"), ("coda", "E3.final")):
        chain(site, parent, [(op, f"{site}.{op}", n) for op, n in
                             (("Q", 4), ("K", 2), ("V", 2), ("O", 4))], site + ".G.0")
        streams[site] = {"weight_group": site, "rereads": 0}

    for visit, (role, turn) in zip(visits, expected):
        site = f"{role}{turn}"
        reread = role == "E"
        require((visit["layer"], visit["visit"], visit["planner_site"]) ==
                ("core_" + role, turn, site), "attention visit has wrong weight group or history")
        expected_reread = [site + ".qkv1.0", site + ".o1.0"] if reread else None
        require(visit["last_reread"] == expected_reread, f"{site} has wrong attention reread")
        parts = [("qkv0", role + ".qkv", 4), ("o0", role + ".o", 2)]
        if reread:
            # E recomputes Q and reuses this visit's K and V.
            parts += [("qkv1", role + ".qkv", 2), ("o1", role + ".o", 2)]
        chain(site, site + ".route.1", parts, site + ".norm2")
        streams[site] = {"weight_group": role, "rereads": int(reread)}

    reads = defaultdict(list)
    for op in problem["ops"]:
        for block in op["reads"]:
            if block in users:
                reads[block].append(op["id"])
    for block, names in users.items():
        require(block in blocks and blocks[block]["kind"] == "weight"
                and blocks[block]["uses"] == names == reads[block],
                f"{block} has inconsistent projection consumers")
    # The fixed M19 ctx128 plan budgets 9,504 B/position across all 18 histories.
    require(problem["static"]["history"] == 128 * 9504, "unexpected M19 history budget")
    return {"logical_histories": streams, "history_bytes": problem["static"]["history"],
            "physical_addresses_verified": False}


def events(problem, lookahead):
    """Translate a generated M19 problem into shared-resource tasks.

    The CPU's non-preemptible issue interval is a prefix of each transfer or
    launch. Constrain the next acquisition of the primary resource to follow
    the suffix, so nothing can interrupt this service at a split boundary.
    """
    require(type(lookahead) is int and lookahead >= 0, "lookahead must be a nonnegative integer")
    operations = problem["ops"]
    blocks = {block["id"]: block for block in problem["blocks"]}
    require(len(blocks) == len(problem["blocks"]), "duplicate block")
    require(len({op["id"] for op in operations}) == len(operations), "duplicate operation")
    require(operations and lookahead <= len(operations), "lookahead exceeds the operation count")
    tasks, transfers, launches = [], [], {}
    last_compute = last_pi = None
    first_load, index = {}, Counter()
    seen = set()

    def service(name, duration, resources, hold, dependencies):
        parents = tuple(dict.fromkeys(d for d in dependencies if d is not None))
        require(type(hold) is int and 0 <= hold < duration, f"bad CPU hold for {name}")
        if hold:
            require("CPU" not in resources and len(resources) == 1, "unsupported split service")
            prefix = "issue/" + name
            tasks.append(Task(prefix, hold, (*resources, "CPU"), parents))
            launches[name] = prefix
            parents = (prefix,)
        tasks.append(Task(name, duration - hold, resources, parents))

    for number, op in enumerate(operations):
        name, unit = op["id"], op["unit"]
        require(unit in ("RSP", "CPU", "SD") and "res" not in op,
                f"unsupported operation resources for {name}")
        require(set(op["deps"]) <= seen, f"late or missing dependency of {name}")
        require(not op["flex"] or op["group"] + ".setup" not in seen,
                "this policy requires flex work before setup")
        deps = [*op["deps"], last_compute]
        for key in op["reads"]:
            block = blocks[key]
            j = index[key]
            require(j < len(block["uses"]) and block["uses"][j] == name, f"bad consumer of {key}")
            index[key] += 1
            if j and block["kind"] == "held":
                deps.append(first_load[key])
                continue
            after = block["after"]
            require(after is None or after in seen, f"premature load of {key}")
            ident = f"pi/{key}/{j}"
            earliest = number - lookahead - 1
            service(ident, block["pi"], ("PI",), problem["issue"], (
                last_pi, after, block["uses"][j-1] if j else None,
                operations[earliest]["id"] if earliest >= 0 else None,
            ))
            transfers.append((key, j, ident))
            first_load.setdefault(key, ident)
            last_pi = ident
            deps.append(ident)
        if unit == "SD":
            deps.append(last_pi)
            last_pi = name
        service(name, op["dur"], ("CPU", "PI") if unit == "SD" else (unit,),
                op.get("cpu", 0), deps)
        seen.add(name)
        last_compute = name
    require(all(index[key] == len(block["uses"]) > 0 for key, block in blocks.items()),
            "mismatched block consumer lists")
    return tasks, transfers, launches


def run_events(problem, lookahead=4):
    tasks, transfers, launches = events(problem, lookahead)
    schedule = schedule_frontier(tasks, CAPACITY)
    spans = {span.name: span for span in schedule.spans}
    for service, prefix in launches.items():
        require(spans[prefix].end == spans[service].start, f"interrupted service {service}")

    def start(name):
        return spans[launches.get(name, name)].start

    plan = {
        "start": {op["id"]: start(op["id"]) for op in problem["ops"]},
        "late": {op["id"]: 0 for op in problem["ops"] if op["flex"]},
        "loads": [[key, j, start(ident)] for key, j, ident in transfers],
    }
    return plan, schedule


def place(problem, plan):
    """First-fit whole 16-byte cache lines for this policy's within-token lifetimes."""
    starts = plan["start"]
    ends = {o["id"]: starts[o["id"]] + o["dur"] for o in problem["ops"]}
    fetches = defaultdict(dict)
    for key, j, tick in plan["loads"]:
        require(j not in fetches[key], f"duplicate load {key}/{j}")
        fetches[key][j] = tick
    intervals = []
    for block in problem["blocks"]:
        key, uses = block["id"], block["uses"]
        slots = sorted(fetches[key])
        expected = [0] if block["kind"] == "held" else list(range(len(uses)))
        require(slots == expected, f"unsupported reload pattern for {key}")
        for j, stop in zip(slots, slots[1:] + [len(uses)]):
            tick = fetches[key][j]
            require(tick + block["pi"] <= starts[uses[j]], f"late PI load {key}/{j}")
            intervals.append((tick, ends[uses[stop - 1]], len(intervals), block["bytes"]))
    addresses = [None] * len(intervals)
    live = []
    for start, end, index, size in sorted(intervals):
        live = sorted((x, y, until) for x, y, until in live if until > start)
        address, span = 0, (size + 15) & ~15
        for left, right, _ in live:
            if address + span <= left:
                break
            address = right
        require(address + span <= problem["cap"], "cache-line allocation exceeds dynamic RAM")
        live.append((address, address + span, end))
        addresses[index] = address
    return addresses


def replay_resident(problem, plan):
    """Replay a fixed steady-state reference. Never estimate its starts from Tick.

    Retain resident blocks at entry and honor the tail fetches that prepare the
    following token. Reconstruct all producer/consumer edges and CPU issue holds.
    Every issued span must land at its prescribed time without contention.
    """
    tasks, expected, sources = [], {}, defaultdict(dict)
    by_block = {item["id"]: item for item in problem["blocks"]}
    def service(name, tick, duration, resources, hold, parents):
        parents = tuple(dict.fromkeys(parents))
        require(type(hold) is int and 0 <= hold < duration, "invalid launch duration")
        if hold:
            prefix = "issue/" + name
            tasks.append(Task(prefix, hold, (*resources, "CPU"), parents, tick))
            expected[prefix] = tick
            parents = (prefix,)
        tasks.append(Task(name, duration - hold, resources, parents, tick + hold))
        expected[name] = tick + hold

    for key, j, start in plan["loads"]:
        block = by_block[key]
        require(type(j) is int and 0 <= j <= len(block["uses"]) and j not in sources[key],
                "bad resident load index")
        deps = [block["after"]] if block["after"] else []
        if j:
            deps.append(block["uses"][j - 1])
        name = f"pi/{key}/{j}"
        sources[key][j] = name
        service(name, start, block["pi"], ("PI",), problem["issue"], deps)

    for op in problem["ops"]:
        name = op["id"]
        deps = list(op["deps"])
        for key in op["reads"]:
            block = by_block[key]
            index = block["uses"].index(name)
            current = max((i for i in sources[key] if i <= index), default=None)
            if current is None:
                require(not block["force"], "missing routed weight")
            else:
                deps.append(sources[key][current])
        if op["flex"] and plan["late"][name]:
            deps.append(op["group"] + ".setup")
        start = plan["start"][name]
        resources = ("CPU", "PI") if op["unit"] == "SD" else (op["unit"],)
        service(name, start, op["dur"], resources, op.get("cpu", 0), deps)
        if op["flex"] and plan["late"][name] and op["late"]:
            reserved = "swap/" + name
            expected[reserved] = start + op["dur"]
            tasks.append(Task(reserved, op["late"], ("RSP",), (name,), expected[reserved]))
    actual = schedule_frontier(tasks, CAPACITY)
    for span in actual.spans:
        require(span.start == expected[span.name], f"scheduled start differs for {span.name}")
    return actual


def simulate_keras(graph, *, planner=DEFAULT_PLANNER, stack=DEFAULT_STACK, lookahead=4,
                   policy="cold"):
    """Return (evidence, native plan, schedule). Unsupported costs have no timing."""
    require(__debug__, "M19's checker needs Python assertions enabled")
    require(policy in ("cold", "m19", "structure"), "unknown policy")
    require(type(lookahead) is int and lookahead >= 0, "lookahead must be a nonnegative integer")
    payload = Path(graph).read_bytes()
    planner = Path(planner).resolve(strict=True)
    with reader(stack) as adapter:
        problem, inputs = adapter.lower(payload.decode("utf-8"), planner)
        require(lookahead <= len(problem["ops"]), "lookahead exceeds the operation count")
        evidence = {
            "format": "n1-keras-tick-v1", "evidence": "SIM-UNVALIDATED", "timing_qualified": False,
            "graph_sha": sha256(payload).hexdigest(), "arm": inputs["arm"],
            "problem_sha": inputs["problem_sha"], "planner_sources": inputs["planner_sources"],
            "tick_sources": {p.name: sha256(p.read_bytes()).hexdigest() for p in
                             (Path(__file__), Path(__file__).with_name("resource_dag.py"),
                              Path(__file__).with_name("resource_frontier.py"))},
            "reader_sources": {name: sha256((Path(stack) / "n1stack" / name).read_bytes()).hexdigest()
                               for name in ("graph.py", "planning.py")},
            "operations": len(problem["ops"]), "visits": len(inputs["visit_map"]),
            "blocks": len(problem["blocks"]), "held_blocks": inputs["held_block_count"],
            "attention": attention_contract(problem, inputs["visit_map"]),
            "policy": policy, "cost_case": "M19 console19 PWD0, 51.5 MB/s, 8-byte PI lead-in",
            "uncertainty": "No new console calibration, held-out validation or confidence interval.",
            "open_items": [*inputs["remaining_unknowns"],
                           "Static slots only. No measured routing, cache interference or dynamic bus contention."],
        }
        if policy == "structure":
            evidence.update(evidence="STRUCTURE-ONLY", elapsed_us=None, visit_map=inputs["visit_map"])
            return evidence, None, None
        require(inputs["arm"] != "passbias", "passbias lacks a cost model. Use --policy structure")
        with adapter.planner_modules(planner):
            checker = importlib.import_module("check")
            cartpad = importlib.import_module("cartpad")
            cart, padding, cart_bytes = cartpad.layout(problem)
            if policy == "m19":
                require(inputs["arm"] == "ctrl", "the M19 resident plan is only valid for ctrl")
                filename = problem["name"] + ".addr.json"
                addressed = (planner / "display320-20261218/run-m19/out" / filename).read_bytes()
                identity = sha256(addressed).hexdigest()
                require(identity == inputs["replay"]["inputs"][".addr.json"], "M19 plan changed")
                problem = dict(problem, cap=problem["cap"] + problem["static"]["safety"])
                record = json.loads(addressed)
                require(record["problem"] == problem, "different addressed problem")
                plan = record["plan"]
                schedule = replay_resident(problem, plan)
                evidence.update(scope="Fixed cyclic replay with resident weights and next-token prefetch.",
                                reference_sha=identity, safety_restored_bytes=problem["static"]["safety"])
            else:
                plan, schedule = run_events(problem, lookahead)
                plan["addr"] = place(problem, plan)
                plan["cart"] = cart
                held = {b["id"]: b for b in problem["blocks"] if b["kind"] == "held"}
                held_loads = Counter(key for key, _, _ in plan["loads"] if key in held)
                require(held_loads == Counter(held.keys()) and
                        all(len(b["uses"]) == 3 for b in held.values()),
                        "each held slot needs one transfer and three visits")
                evidence.update(scope="Cold single token. No cross-token carry. "
                                      "KEEP8 retains its first-pass anchors within this token only.",
                                lookahead_ops=lookahead, cross_token_carry=False,
                                held_loads=sum(held_loads.values()),
                                held_uses=sum(len(b["uses"]) for b in held.values()),
                                held_raw_bytes=sum(b["raw"] for b in held.values()))
            try:
                checked = checker.check(problem, plan, require_addr=True)
            except AssertionError as exc:
                raise ValueError(f"addressed plan rejected: {exc}") from exc
            evidence["planner_sources"] = adapter.source_receipt(planner)
    require(checked["ms"] == schedule.makespan_ticks / 1000, "checker and Tick disagree")
    blocks = {b["id"]: b for b in problem["blocks"]}
    swaps = sum(s.end - s.start for s in schedule.spans if s.name.startswith("swap/"))
    evidence.update(
        ticks_per_second=TICKS_PER_SECOND, elapsed_us=schedule.makespan_ticks,
        busy_us=dict(schedule.resource_busy_ticks), rsp_swap_reservation_us=swaps,
        pi_loads=len(plan["loads"]), memory_budget=problem["cap"],
        pi_bytes=sum(blocks[name]["bytes"] for name, _, _ in plan["loads"]),
        cart_bytes=cart_bytes, cart_padding=padding, addressed_check=checked,
        addressed_problem_sha=sha256(json.dumps(problem, sort_keys=True).encode()).hexdigest(),
    )
    if inputs["arm"] == "keep8":
        evidence["open_items"] = [v for v in evidence["open_items"] if
                                  not v.startswith("Independent schedule and addressed placement")]
        evidence["open_items"].append("An optimized plan and real ID-dependent retention costs.")
        evidence["scope"] += " Static KEEP8 slots only. Selection and mixing reuse control prices."
    return evidence, {"problem": problem, "plan": plan}, schedule

def write(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        name = Path(f.name)
        try:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        os.link(name, path)
    finally:
        name.unlink(missing_ok=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("graph", type=Path, help="N1 Functional *.keras.json")
    cli.add_argument("--stack", type=Path, default=DEFAULT_STACK)
    cli.add_argument("--planner", type=Path, default=DEFAULT_PLANNER)
    cli.add_argument("--policy", choices=("cold", "m19", "structure"), default="cold")
    cli.add_argument("--lookahead", type=int, default=4, help="earliest PI prefetch, in operations")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--plan-out", type=Path)
    cli.add_argument("--trace", type=Path)
    args = cli.parse_args(argv)
    dest = [p.resolve() for p in (args.out, args.plan_out, args.trace) if p]
    if len(set(dest)) != len(dest) or args.graph.resolve() in dest:
        cli.error("choose separate paths for graph and outputs")
    if args.policy == "structure" and (args.plan_out or args.trace):
        cli.error("structure has no schedule or plan")
    protected = (args.stack.resolve(), args.planner.resolve())
    for path in dest:
        if path.exists() or path.is_symlink() or not path.parent.is_dir() or not os.access(path.parent, os.W_OK | os.X_OK) or any(path.is_relative_to(root) for root in protected):
            cli.error("outputs must be new files in existing directories outside stack and planner")
    evidence, plan, schedule = simulate_keras(args.graph, planner=args.planner,
                                            stack=args.stack, lookahead=args.lookahead, policy=args.policy)
    if args.plan_out:
        write(args.plan_out, plan)
    if args.trace:
        write(args.trace, chrome_trace(schedule, TICKS_PER_SECOND, title="N1 Keras Tick"))
    if args.out:
        write(args.out, evidence)
    print(json.dumps(evidence, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
