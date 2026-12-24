"""Lower validated N1 graphs through the existing unified planner."""

import hashlib
import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

from .graph import arm_of, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def planner_modules(path):
    """Scope the planner's sibling imports and preserve interpreter settings."""
    require((path / "problem.py").is_file(), "planner_path must contain problem.py")
    saved_path = sys.path[:]
    saved_modules = sys.modules.copy()
    saved_bytecode = sys.dont_write_bytecode
    # The planner uses unqualified imports of sibling modules.
    names = {source.stem for source in path.glob("*.py")}
    solver = path.parent / "n1-redteam-astra-20261217" / "astra-work" / "solver"
    names.update(source.stem for source in solver.glob("*.py"))
    try:
        sys.path.insert(0, str(path))
        sys.dont_write_bytecode = True
        for name in names:
            sys.modules.pop(name, None)
        yield importlib.import_module("problem")
    finally:
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_bytecode
        for name in names:
            sys.modules.pop(name, None)
            if name in saved_modules:
                sys.modules[name] = saved_modules[name]


def check_visits(problem, visits, expected_kept):
    ops = {op["id"]: op for op in problem["ops"]}
    blocks = {block["id"]: block for block in problem["blocks"]}
    require(len(ops) == len(problem["ops"]), "duplicate planner operation IDs")
    require(len(blocks) == len(problem["blocks"]), "duplicate planner block IDs")
    expected_groups = [group for group, *_ in visits]
    actual_groups = [op["group"] for op in problem["ops"]
                     if op["id"].endswith(".select")]
    require(len(set(expected_groups)) == len(expected_groups) and
            actual_groups == expected_groups, "planner visits differ from graph order")
    # Only the canonical enumeration is topological. The scheduler can still
    # interleave independent work once this dependency list has been checked.
    seen = set()
    for op in problem["ops"]:
        missing = set(op["deps"]) - seen
        require(not missing, f"{op['id']} has missing or late predecessors: {sorted(missing)}")
        seen.add(op["id"])
    held_uses = {}
    visit_map = []
    predecessor = "stem1.sum"
    preceding_visit = None
    for group, role, top_k, keep, call, extra_read in visits:
        select = group + ".select"
        route0 = group + ".route.0"
        route1 = group + ".route.1"
        require(ops[route0]["reads"] == [role + ".route.0"] and
                predecessor in ops[route0]["deps"] and
                ops[route1]["reads"] == [role + ".route.1"] and route0 in ops[route1]["deps"] and
                ops[select]["unit"] == "CPU" and route1 in ops[select]["deps"],
                f"{group} selection must follow the matching layer router")
        visit_ops = [op for op in problem["ops"] if op["group"] == group]
        pairs = [op for op in visit_ops if op["id"].startswith(group + ".pair")]
        adapter = group + ".adapter"
        reread_qkv, reread_o = group + ".qkv1.0", group + ".o1.0"
        require((adapter in ops) == (call.visit > 0),
                f"{group} has an unexpected adapter mapping")
        require((reread_qkv in ops) == extra_read and (reread_o in ops) == extra_read,
                f"{group} has an unexpected reread mapping")
        require(len(pairs) == top_k // 2, f"{group} has the wrong pair count")
        previous = group + ".setup"
        for index, pair in enumerate(pairs):
            require(pair["id"] == f"{group}.pair{index}" and pair["unit"] == "RSP"
                    and {previous, select} <= set(pair["deps"]),
                    f"{group} pair must wait for setup or prior pair and current selection")
            held = index < keep // 2
            prefix = role + ".hold" if held else group + ".x"
            expected = [f"{prefix}{index}{suffix}" for suffix in "ab"]
            require(pair["reads"] == expected, f"{pair['id']} has wrong expert blocks")
            for name in expected:
                block = blocks[name]
                readiness = role + "1.select" if held else select
                require(block["force"] and block["after"] == readiness and
                        block["kind"] == ("held" if held else "expert"),
                        f"{name} has invalid routing readiness")
                if held:
                    held_uses.setdefault(name, []).append(pair["id"])
                else:
                    require(block["uses"] == [pair["id"]], f"{name} escapes its visit")
            previous = pair["id"]
        visit_map.append({
            "layer": call.layer,
            "visit": call.visit + 1,
            "planner_site": group,
            "preceding_visit": preceding_visit,
            "graph_activation_source": list(call.inputs[0]),
            "planner_predecessor": predecessor,
            "anchor_source": list(call.inputs[-1]) if keep and call.visit else None,
            "adapter": adapter if adapter in ops else None,
            "last_reread": [reread_qkv, reread_o] if extra_read else None,
            "operation_count": len(visit_ops),
            "current_select": select,
            "first_pair": pairs[0]["id"],
            "first_pair_dependencies": pairs[0]["deps"],
        })
        preceding_visit = group
        predecessor = group + ".final"
        require(previous in ops[predecessor]["deps"],
                f"{group} final mix must wait for the expert pairs")
    actual_held = {name: block["uses"] for name, block in blocks.items()
                   if block["kind"] == "held"}
    require(len(actual_held) == expected_kept and actual_held == held_uses,
            "held blocks do not match ordered per-layer consumer lists")
    return visit_map


def replay_control(problem, path):
    receipt = path / "display320-20261218" / "run-m19" / "out"
    reference = json.loads((receipt / (problem["name"] + ".json")).read_text())
    require(reference["problem"] == problem, "control differs from saved M19 problem")
    placed = json.loads((receipt / (problem["name"] + ".addr.json")).read_text())
    physical = dict(problem, cap=problem["cap"] + problem["static"]["safety"])
    require(placed["problem"] == physical, "control differs from saved M19 placement problem")
    checker = importlib.import_module("check")
    schedule = checker.check(problem, reference["plan"])
    placement = checker.check(physical, placed["plan"], require_addr=True)
    require(schedule["ms"] == placement["ms"], "M19 schedule and placement durations differ")
    return dict(ms_per_token=schedule["ms"], inputs={
        suffix: hashlib.sha256((receipt / (problem["name"] + suffix)).read_bytes()).hexdigest()
        for suffix in (".json", ".addr.json")
    })


def source_receipt(path):
    """Record the solver and planner files actually loaded, including local changes."""
    solver = path.parent / "n1-redteam-astra-20261217" / "astra-work" / "solver"
    roots = {path: "planner", solver: "solver"}
    sources = {}
    for mod in tuple(sys.modules.values()):
        source = getattr(mod, "__file__", None)
        if not source or not source.endswith(".py"):
            continue
        file = Path(source)
        if file.parent in roots:
            sources[roots[file.parent] + "/" + file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    require("planner/problem.py" in sources, "planner source was not identified")
    return sources


def lower(raw: str, planner_path: Path) -> tuple[dict, dict]:
    """Return a unified-planner problem and a summary of the evidence it supports."""
    calls = read(raw)
    core_calls = calls[1:-1]
    arm = arm_of(raw)
    layers = {layer["name"]: layer["config"]
              for layer in json.loads(raw)["config"]["layers"]}
    passes = max(call.visit for call in core_calls) + 1
    visits = []
    first_anchors = {}
    previous_activation = calls[0].outputs[0]
    for call in core_calls:
        require(call.inputs[0] == previous_activation,
                f"{call.layer} activation does not follow the preceding graph call")
        previous_activation = call.outputs[0]
        config = layers[call.layer]
        role, top_k, keep = (config[key] for key in ("role", "top_k", "keep"))
        require(call.layer == "core_" + role, "graph call does not match its layer role")
        if call.visit == 0 and keep:
            first_anchors[role] = call.outputs[2]
        elif keep:
            require(call.inputs[-1] == first_anchors[role],
                    f"{call.layer} consumes a different layer's anchor")
        visits.append((f"{role}{call.visit + 1}", role, top_k, keep, call, config["extra_read"]))

    routing = tuple(visit[2] for visit in visits)
    first_keeps = tuple(visit[3] for visit in visits[:len(visits) // passes])
    require(len(set(routing)) == 1 and len(set(first_keeps)) == 1,
            "M19 comparison requires matched routing geometry at each visit")
    expected_kept = sum(first_keeps)
    path = planner_path.resolve()
    try:
        with planner_modules(path) as planner:
            problem = planner.make(k=routing[0], passes=passes, keep=first_keeps[0],
                                   case="console19", rate=51.5, free_code=-32768)
            problem["name"] += "-m32"
            visit_map = check_visits(problem, visits, expected_kept)
            replay = replay_control(problem, path) if arm == "ctrl" else None
            sources = source_receipt(path)
    except (AssertionError, ImportError, KeyError, OSError) as exc:
        raise ValueError(f"M19 planner or evidence rejected {arm}: {exc}") from exc

    statuses = {"ctrl": "exact_m19_replay", "keep8": "keep_candidate",
                "passbias": "pass_bias_unpriced"}
    unknowns = ["Physical console timing for this arm."]
    if arm == "keep8":
        unknowns.extend([
            "Concrete anchor identities, masks, and current-pass mix weights.",
            "Anchor memory and measured constrained selection and mixing costs.",
            "Independent schedule and addressed placement for the KEEP candidate.",
        ])
    elif arm == "passbias":
        unknowns.extend([
            "Storage, precision, and application cost for 2,560 pre-sigmoid biases.",
            "Effect of bias on selected experts, mix weights, and runtime scheduling.",
        ])
    return problem, {
        "problem_sha": hashlib.sha256(json.dumps(problem, sort_keys=True).encode()).hexdigest(),
        "arm": arm,
        "replay": replay,
        "planner_sources": sources,
        "status": statuses[arm],
        "passes": passes,
        "visit_map": visit_map,
        "operations": len(problem["ops"]),
        "blocks": len(problem["blocks"]),
        "held_block_count": expected_kept,
        "remaining_unknowns": unknowns,
        "timing_qualified": False,
    }
