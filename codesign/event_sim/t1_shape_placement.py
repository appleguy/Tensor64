"""Price cached T1 expert retention through the shared slot planner and reader.

Only the expert windows are assigned. The projected bands use object-relative
sectors, never physical LBAs. Projection totals also include dense and head reads.
"""
import argparse
import json
from pathlib import Path
import sys

from benchmarks.n64.tinybrain_staged_native.joint_placement_reader import (
    compile_placement, layout_c,
)
from codesign.tick_e2e import shape_placement, window_pack
from codesign.tick_e2e.joint_residency import Band
from codesign.tick_e2e.model_description import Packet
from codesign.tick_e2e.rank_values import marginal_values, prompt_order
from .t1_cached_traffic import declared_fanout, declared_layer_fanout, replay
from .t1_traffic import EXPERTS, INNER, LAYERS, SECTOR, WIDTH
from .v8_packed_schedule import TILES


def describe(trace, binding):
    """Build one complete expert template per layer from candidate row runs."""
    layout = trace["candidate_layout"]
    if layout["sector_bytes"] != SECTOR or set(layout["per_expert"]) != {"gate", "up", "down"}:
        raise ValueError("expected the T1 gated expert layout")
    identity = f"projected:{trace['comparator_zhash']}:{trace['compact_tied']}"
    widths = declared_layer_fanout(trace)
    doc = dict(schema="tick-model-v1", architecture="T1", image=identity,
               layers=LAYERS, experts=EXPERTS, top_k=max(widths))
    groups = []
    for layer in range(LAYERS):
        packets, offset = [], 0
        for role in ("gate", "up", "down"):
            row = 0
            rows, cols = (WIDTH, INNER) if role == "down" else (INNER, WIDTH)
            tile = TILES["v6c-q4-k-slab8-be-half-v1"]
            for run in layout["per_expert"][role]:
                valid, size = run["valid_bytes"], run["padded_bytes"]
                if (run["row_start"] != row or run["count"] < 1 or run["rows"] < 1
                        or run["cols"] != cols or run["rows"] % 8
                        or valid != run["rows"] // 8 * (cols // 256) * tile
                        or size != (valid+SECTOR-1)//SECTOR*SECTOR):
                    raise ValueError("incomplete row sequence or wrong sector padding")
                for _ in range(run["count"]):
                    key = f"{role}.{row}"
                    band = Band(key, identity, layer, None, role, row, offset,
                                offset // SECTOR, size // SECTOR, size, valid)
                    packets.append(Packet(key, band, offset, ("consume",), "route"))
                    row += run["rows"]
                    offset += size
            if row != rows:
                raise ValueError("missing or excess expert rows")
        groups.append((layer, "t1-expert", offset, packets))
    model = shape_placement.describe(doc, groups, {i: binding for i in range(LAYERS)})
    for spec in model["expert_layers"]:
        spec["top_k"] = widths[spec["layer"]]
    return model


def emit_header(header, reader, model):
    """Give a variable-width consumer the actual route lengths, in layer order."""
    source = layout_c(reader)
    widths = [spec["top_k"] for spec in model["expert_layers"]]
    if len(set(widths)) > 1:
        source += "\n#define MRP_LAYER_FANOUT 1\n"
        source += "static const unsigned mr_fanout[MRP_LAYERS] = {"
        source += ", ".join(map(str, widths)) + "};\n"
    header.write_text(source)


def reserve_dense(layout, layers, binding, scenario):
    """Price a separate, explicitly supplied cart map with resident dense weights.

    The old expert-only grant stays unchanged. First place the two guarded
    objects inside their named pools. Only exposed tails may then hold experts.
    """
    pools = scenario["dense_windows"]
    if set(pools) != {"head", "attention"} or set(layout["per_layer"]) != {"q", "k", "v", "o"}:
        raise ValueError("expected an output table and four attention matrices")
    windows = [dict(id=k, start=lo, end=hi) for k, (lo, hi) in pools.items()]
    ranges = [*scenario["windows"], *pools.values()]
    window_pack.validate([], [dict(id=str(i), start=a, end=b)
                              for i, (a, b) in enumerate(ranges)], scenario["exclusions"], {})
    spans = {}
    for name in pools:
        pieces = [("head", layout["head"])] if name == "head" else [
            (f"{i}.{role}", layout["per_layer"][role])
            for i in range(layers) for role in ("q", "k", "v", "o")]
        offset = 0
        runs = []
        for key, matrix in pieces:
            row = 0
            for part in matrix:
                n, rows = part["count"], part["rows"]
                valid, padded = part["valid_bytes"], part["padded_bytes"]
                if (part["row_start"] != row or min(n, rows, valid) < 1
                        or padded != (valid + SECTOR - 1) // SECTOR * SECTOR):
                    raise ValueError("inconsistent dense runs or padding")
                runs.append(dict(matrix=key, offset=offset, count=n, stride=padded))
                row += n * rows
                offset += n * padded
        spans[name] = dict(size=offset, runs=runs)
    objects = [dict(id=k, size=s["size"], windows=[k], **binding) for k, s in spans.items()]
    anchors = window_pack.pack(objects, windows, scenario["exclusions"])
    excluded = list(scenario["exclusions"])
    for name, span in spans.items():
        base = anchors[name]
        end = base + span["size"] + binding["guard_after"]
        span.update(base=base, end_with_guard=end)
        # Reserve all leading space, alignment and the final guard of the
        # last live dense band. Neither guard can double as a slot guard.
        excluded.append([pools[name][0], end])
    return dict(scenario, windows=ranges, exclusions=excluded), spans


def solve(model, grant, limits=None, *, incumbent=None):
    """Use decreasing marginal rank values, without seeing evaluation routes."""
    if grant["address_space"] != "cart_pi_absolute" or grant["publication"] != "prefill_once_through_stop":
        raise ValueError("requires an expert cart grant for the length of one answer")
    values = {}
    for spec in model["expert_layers"]:
        i = spec["layer"]
        # A prompt can visit more experts than a single decode. Keep capacity
        # independent of the number chosen for each token.
        bound = model["experts"] if limits is None else limits[i]
        values[i] = [spec["payload_bytes"]*k for k in range(bound, 0, -1)]
    plan, audit = shape_placement.compile_slots(model, grant, values, incumbent=incumbent)
    reader = compile_placement(plan, model, grant)
    counts = [b-a for a, b in zip(reader.starts, reader.starts[1:])]
    if limits is not None and counts != limits:
        raise ValueError("requested control quotas do not fit")
    return reader, audit["status"], plan


def pins(prefill, reader):
    """Bind the highest prompt fanouts to each layer's actual ordered slot slice."""
    held = {}
    for i, (start, end) in enumerate(zip(reader.starts, reader.starts[1:])):
        for slot, e in zip(range(start, end), prompt_order(row[i] for row in prefill)):
            held[i, e] = reader.slots[slot]
    return held


def account(trace, cases, model, reader):
    sizes = [s["payload_bytes"] for s in model["expert_layers"]]
    by_case = {}
    for name, case in cases.items():
        phases = case["phases"]
        rows = trace["routes"][name]
        resident = pins(rows[:phases[0]["kv_after"]], reader)
        hits, sd, pi = [], [], []
        for step, phase in enumerate(phases):
            active = {(i, e) for row in rows[phase["kv_before"]:phase["kv_after"]]
                      for i, rank in enumerate(row) for e in rank}
            # First touch fills retained experts. Do not credit those as hits.
            reuse = active.intersection(resident) if step else set()
            demand = sum(sizes[i] for i, _ in active)
            expected = sum(phase["projection"][role]["padded_bytes"]
                           for role in trace["candidate_layout"]["per_expert"])
            if demand != expected or len(active) != phase["expert_bundles"]:
                raise ValueError("expert demand differs from cached projection trace")
            hits.append(len(reuse))
            pi.append(demand)
            sd.append(demand-sum(resident[k].size for k in reuse))
        by_case[name] = dict(hits=hits[1:], prefill_sd=sd[0], decode_sd=sd[1:],
                             expert_pi=sum(pi), terminal=case["terminal"])
    decode = [n for r in by_case.values() for n in r["decode_sd"]]
    return dict(slots=len(reader.slots), starts=reader.starts,
                addresses=[s.base for s in reader.slots], prompts=len(by_case),
                prefill_sd=sum(r["prefill_sd"] for r in by_case.values()),
                decode_steps=len(decode), decode_sd=sum(decode), peak_sd=max(decode, default=0),
                hits=sum(sum(r["hits"]) for r in by_case.values()),
                expert_pi=sum(r["expert_pi"] for r in by_case.values()), cases=by_case)


def score_disjoint(trace, cases, model, grant, seed, calibration, scoring, header=None):
    """Learn which layer ranks to retain without consulting the scored rows."""
    if not calibration or not scoring or set(calibration).intersection(scoring):
        raise ValueError("need disjoint nonempty calibration and scoring prompts")
    widths = {s["layer"]: s["experts"] for s in model["expert_layers"]}
    costs = {s["layer"]: s["payload_bytes"] for s in model["expert_layers"]}

    def observed():
        for name in calibration:
            start = cases[name]["phases"][0]["kv_after"]
            rows = trace["routes"][name]
            for i in widths:
                yield i, [r[i] for r in rows[:start]], [r[i] for r in rows[start:]]

    values = marginal_values(widths, costs, observed())
    plan, audit = shape_placement.compile_slots(
        model, grant, values, incumbent=seed, fixed_mix=True)
    reader = compile_placement(plan, model, grant)
    if len(reader.slots) != len(seed["slots"]):
        raise ValueError("retained capacity changed in equal-budget solve")
    if header is not None:
        emit_header(header, reader, model)
    result = account(trace, {k: cases[k] for k in scoring}, model, reader)
    return dict(calibration=calibration, values=values, status=audit["status"], **result)


def evaluate(trace, binding, grant, control, *, header=None, crossfit=False):
    model = describe(trace, binding)
    dense = {}
    if "dense_windows" in grant:
        grant, dense = reserve_dense(trace["candidate_layout"], model["layers"], binding, grant)
    quotas = {x["layer"]: len(x["slots"]) for x in control["layers"]}
    if len(quotas) != len(control["layers"]) or set(quotas) != set(range(model["layers"])):
        raise ValueError("control layer set differs")
    limits = [quotas[i] for i in range(model["layers"])]
    # Repack the control quotas using T1 sizes. On equal marginal value prefer
    # preserving its layer prefixes, with no knowledge of the future routes.
    cases = replay(trace)
    if len(cases) != len(trace["records"]) or not cases:
        raise ValueError("missing or duplicate trajectory")
    baseline = solve(model, grant, limits)
    choices = dict(control=baseline, unseeded=solve(model, grant),
                   planned=solve(model, grant, incumbent=baseline[2]))
    projected_pi = sum(x["padded_bytes"] for case in cases.values()
                       for p in case["phases"] for x in p["projection"].values())
    results = {k: dict(status=status, **account(trace, cases, model, reader))
               for k, (reader, status, _) in choices.items()}
    if header is not None:
        emit_header(header, choices["planned"][0], model)
    if "layer_fanout" in trace.get("adaptation", {}):
        results["layer_fanout"] = declared_layer_fanout(trace)
        results["mean_fanout"] = declared_fanout(trace)
    if crossfit:
        names = sorted(cases)
        split = len(names) // 2
        halves = names[:split], names[split:]
        results["folds"] = [
            score_disjoint(trace, cases, model, grant, choices["planned"][2],
                           halves[1-i], halves[i],
                           header.with_suffix(f".fold{i}.inc") if header else None)
            for i in range(2)]
    return dict(image=model["image"], scope="conditional expert SD only, no physical addresses issued",
                top_k=model["top_k"], projection_pi=projected_pi,
                **({"dense": dense} if dense else {}), **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("binding", "grant", "control"):
        parser.add_argument("--"+opt, required=True, type=Path)
    parser.add_argument("--header", type=Path, help="emit the shared C reader layout for host replay")
    parser.add_argument("--crossfit", action="store_true", help="score each half of sorted IDs using the other half")
    args = parser.parse_args()
    inputs = {k: json.loads(getattr(args, k).read_text()) for k in ("binding", "grant", "control")}
    result = evaluate(json.load(sys.stdin), header=args.header, crossfit=args.crossfit, **inputs)
    print(json.dumps(result, indent=2))

# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
