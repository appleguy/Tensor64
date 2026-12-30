"""Shard and resume sweeps of explicitly bound Q4 whole-decision candidates."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import linked_pages_v8
from time import monotonic

from codesign.tick_e2e import resident_handoff, workload
from codesign.tick_e2e.cpsat import compute_critical_path
from resident_cuts_v6 import opportunities
from whole_token_v6 import project


def load(path):
    return json.loads(path.read_text())


def candidates(spec):
    axes = spec["axes"]
    if axes.keys() != {"launch", "fold", "sd_depth", "placement", "pi_landings", "resident_pi"}:
        raise ValueError("unsupported sweep axes")
    if not axes or any(not values or len(set(values)) != len(values) for values in axes.values()):
        raise ValueError("axes must contain unique choices")
    bound = {}
    for binding in spec["bindings"]:
        key = tuple(binding["choices"][axis] for axis in axes)
        if key in bound or binding["choices"].keys() != axes.keys() or any(
            value not in axes[axis] for axis, value in zip(axes, key)
        ):
            raise ValueError("duplicate or undeclared binding")
        bound[key] = binding
    for index, values in enumerate(product(*axes.values())):
        yield index, dict(zip(axes, values)), bound.get(values)


def evaluate(root, binding):
    config = root / binding["config"]
    bundle = root / binding["bundle"]
    policy = binding.get("handoffs", "compiled")
    services = load(root / binding["cpu_services"]) if "cpu_services" in binding else None
    doc = load(bundle)
    files = doc["inputs"]
    linked = load(bundle.parent / files["imem-plan"])
    session = load(bundle.parent / files["session-plan"])["selected"]
    issue = load(bundle.parent / files["mixed-issue-plan"])
    choices = binding["choices"]
    actual = dict(launch=linked_pages_v8.q4s_choice(linked)[0],
                  fold="ordered-cpu", sd_depth=session["credits"],
                  pi_landings=len(issue["layout"]), resident_pi=policy)
    if any(choices[key] != value for key, value in actual.items()):
        raise ValueError("choices differ from the linked ABI, controller or replay policy")
    if choices["placement"] != files["placement"]:
        raise ValueError("placement choice differs from the bundle input")
    start = monotonic()
    token = project(config, bundle, use_handoffs=policy == "compiled", cpu_services=services)
    if policy in ("first", "all"):
        if services is not None:
            raise ValueError("explicit handoffs require drained preparation")
        waves = load(bundle.parent / load(bundle)["inputs"]["token-waves"])
        eligible = opportunities(token, waves)
        if not eligible:
            raise ValueError("no adjacent resident PI opportunities")
        enabled = tuple(eligible)[:1] if policy == "first" else tuple(eligible)
        token, _ = resident_handoff.bind(token, enabled)
    elif policy not in ("compiled", "drain"):
        raise ValueError("unknown handoff policy")
    built = monotonic()
    model = token.model
    result = workload.run(model.graph, model.event_prices, identity=model.identity,
                          bindings=model.bindings, witness=token.witness, resource_attribution=True)
    report = result["resource_attribution"]
    wall = result["makespan_ticks"]
    rails = {name: {**row["ticks"], "dependency_blocked": row.get("dependency_blocked", 0),
                    "resource_blocked": row.get("resource_blocked", 0),
                    "utilization": row["ticks"]["work"] / wall}
             for name, row in report["resources"].items()}
    critical = compute_critical_path(model.graph, model.event_prices)
    lower = max(critical, max(row["work"] for row in rails.values()))
    observed = binding.get("observed_reference")
    if observed:
        observed = {**observed, "delta_is_diagnostic": True,
                    "modeled_minus_observed_ticks": wall - observed["wall_ticks"]}
    return dict(status="valid", wall_ticks=wall, fixed_graph_precedence_ticks=critical,
                fixed_graph_floor_ticks=lower, rails=rails, activities=result["attribution"],
                evidence_classes=Counter(q.evidence_class for q in model.event_prices.values()),
                occupancy_scope="Modeled resource reservations; inclusive RSP/SP-DMA claims "
                                "do not describe separate device-active intervals.",
                overlap_ticks=report["overlap"], events=len(token.witness),
                observed_reference=observed, reconstruction_seconds=built-start,
                replay_seconds=monotonic()-built)


def run_candidate(manifest, binding, timeout):
    command = [sys.executable, __file__, str(manifest), "--evaluate"]
    try:
        result = subprocess.run(command, input=json.dumps(binding), capture_output=True,
                                text=True, timeout=timeout, check=True)
    except subprocess.TimeoutExpired:
        return dict(status="timeout", reason=f"{timeout:.3f} seconds")
    except subprocess.CalledProcessError as exc:
        return dict(status="error", reason=(exc.stderr or exc.stdout).strip().splitlines()[-1:])
    return json.loads(result.stdout)


def journal(path, header):
    """Validate ownership and completed rows before recovering a partial write."""
    if path.exists():
        with path.open("r+b") as stream:
            first = stream.readline()
            if not first.endswith(b"\n") or json.loads(first) != header:
                raise ValueError("journal belongs to a different manifest or shard")
            spec = header["spec"]
            axes = spec["axes"]
            history = {}
            torn_at = None
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    torn_at = stream.tell() - len(line)
                    break
                row = json.loads(line)
                index = row["index"]
                remaining = index
                expected = {}
                for axis in reversed(header["axis_order"]):
                    remaining, ordinal = divmod(remaining, len(axes[axis]))
                    expected[axis] = axes[axis][ordinal]
                if (remaining or row["choices"] != expected
                        or index % header["shards"] != header["shard"]):
                    raise ValueError("saved candidate does not match its indexed shard")
                history[index] = row
            if torn_at is not None:
                stream.truncate(torn_at)
            return history
    with path.open("x") as stream:
        stream.write(json.dumps(header) + "\n")
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--max-evals", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--case-seconds", type=float, default=20)
    parser.add_argument("--enumerate", action="store_true")
    parser.add_argument("--retry-timeouts", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    spec = load(manifest)
    if (spec["schema"] != "tinybrain-q4-sweep-v1" or not 0 <= args.shard < args.shards
            or args.max_evals < 0 or min(args.seconds, args.case_seconds) <= 0):
        parser.error("invalid manifest, shard or budget")
    if args.evaluate:
        try:
            result = evaluate(manifest.parent, json.load(sys.stdin))
        except ValueError as exc:
            result = dict(status="invalid", reason=str(exc))
        print(json.dumps(result))
        return
    if not args.enumerate and args.journal is None:
        parser.error("full replay requires a separate journal per shard")
    history = {} if args.enumerate else journal(args.journal, dict(
        manifest=str(manifest), spec=spec, axis_order=list(spec["axes"]),
        shard=args.shard, shards=args.shards))
    deadline = monotonic() + args.seconds
    counts, attempted = Counter(), 0
    selected = None if args.indices is None else set(args.indices)
    for index, choices, binding in candidates(spec):
        if index % args.shards != args.shard:
            continue
        if index in history and not (args.retry_timeouts and history[index]["status"] == "timeout"):
            continue
        if binding is None or "unknown" in binding:
            counts["unknown"] += 1
            continue
        if selected is not None and index not in selected:
            counts["pruned"] += 1
            continue
        counts["bound"] += 1
        if args.enumerate or attempted >= args.max_evals or monotonic() >= deadline:
            continue
        row = run_candidate(manifest, binding, max(0.001, min(args.case_seconds, deadline-monotonic())))
        row.update(index=index, choices=choices)
        with args.journal.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        history[index] = row
        attempted += 1
    counts.update(row["status"] for row in history.values())
    valid = sorted((row["wall_ticks"], i) for i, row in history.items() if row["status"] == "valid")
    print(json.dumps(dict(shard=args.shard, shards=args.shards, counts=dict(counts),
                          incumbent=valid[0] if valid else None, replayed=attempted)))


if __name__ == "__main__":
    main()
