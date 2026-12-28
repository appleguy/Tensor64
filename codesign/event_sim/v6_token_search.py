"""Search a single later V6 prediction with its real prefix and signed readout."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
import gzip
import json
import multiprocessing
from pathlib import Path

from . import v6_early_slates as s, v6_signed_readout as signed, v6_attribution as gaps
from .v6_pi_lookahead import simulate, RankBridge
from .v6_schedule import TICK_HZ

MS = TICK_HZ / 1000

LABEL = "ringvalue611+row32.lookup__all"
DONOR = "resident1"


def inputs(root, workers):
    data, control = s.inputs(root, "body", 53715, [LABEL], workers, False,
                             panel4=True, folded=True, decode_value="scheduled", qkv_aligned=True)
    opts = data["decode"]
    parent = root/"body/value/exact/decode/ordered/qk/stripe/physical/color/idle/train/scheduled/owned/ordered"
    read = s.runner.read
    clock = s.projection.position.install(opts["projection_clock"], root, "t")
    opts["projection_clock"] = s.projection.v6_layer_window.install(
        clock, read(parent/"concurrent/physical/score.json"), "c", "qd-regular",
        read(parent/"context/branch/matched/physical/score.json"))
    heads, _ = signed.calibrate(read(root/"head/bounded/dual/score.json"),
                                read(root/"early/folded/readout/pipeline/stream/score.json"))
    data["head"] = heads["32000"]["strips"]
    return data, control


def position(data, target, capture, plan=None, *, lookup=True, checks=1, entry=100, fee=256):
    name, step = target
    opts = dict(data["decode"])
    clock = opts["projection_clock"]
    opts["projection_clock"] = dict(clock, owned=dict(clock["owned"], o_checkpoints=checks,
                                                      entry_wire_pct=entry, o_probe_cost=fee))
    pos = [p for p in opts["positions"] if tuple(p[:2]) == target]
    if len(pos) != 1:
        raise ValueError("select an existing later prediction (step 1 follows prefill)")
    opts.update(positions=pos, lengths=[r for r in opts["lengths"] if r["id"] == name])
    case, probe = s.configuration(LABEL)
    _, order, fill = s.schedule_parts(LABEL)
    release = s.release_for(case)
    key = s.KEY.format(DONOR)+"/"+release
    # Replay earlier visits for admission, ring cursor and forecast state only.
    visits = s.visits(case, DONOR, [name], probe, order if lookup else "", fill,
                      target=target, capture=capture)
    rows = visits["rows"][-s.LAYERS:]
    if plan is not None:
        visits["trace"] = [rebuild(i, row, problem, plan) for i, (row, problem)
                           in enumerate(zip(rows, capture, strict=True))]
    detail = dict(id=name, step=step, route_source=data["path"], results={key: visits["trace"]})
    ledger = dict(schema="broad64-native-release-v1", release_variant="d-prefix888-taper-v1",
                  pin_sectors=111, cohort=[name], training_prompts=s.STATE["training_prompts"],
                  route_source=data["path"], position_index=[list(target)],
                  results={key: dict(rows=rows, arm="retain38", donor=DONOR)})
    out = s.joined.replay(ledger, **opts, detail=detail, release=release)
    t = out["results"][s.KEY.format(DONOR)]["trace"]
    label = LABEL if lookup else LABEL.replace(".lookup", "")
    t.update(reader="body", policy=label, arm=s.KEY.format(DONOR)+"/"+label,
             coverage_note="Ordered V6 later prediction.", evidence="SIM-CONDITIONAL")
    return signed.replace_trace(t, dict(count=t["ticks"]-t["readout_start"]), data["head"]), rows


PROBLEMS = []
CONTROL = (15, -1, "row32", 2344, True, False)
AXES = ("largest_first_mask", "cross_rank_mask", "fragment", "idle_pause", "activation", "first_gate")


def grid(quick):
    # Always price the inherited policy, each isolated change and all crosses.
    masks = [15, 0] if quick else range(16)
    ranks = [-1, 0, 7] if quick else range(-1, 8)
    pieces = ["row32", "group"] if quick else ["row32", "single", "group", "inline"]
    pauses = [2344, 586] if quick else [2344, 293, 586, 1172, 4688]
    return list(product(masks, ranks, pieces, pauses, (True, False), (False, True)))


def configure(problem, plan):
    service, depths, policy, options = problem
    mask, ranks, piece, pause, activation, first = plan
    opts = dict(options, idle_pause=pause)
    if first:
        opts["input_bridge"] = RankBridge()
    if ranks != -1:
        opts["bridge"] = RankBridge(mask=ranks, first_fragment=1) if ranks else None
    if piece != "row32":
        opts["row_probe"] = None
    if piece in ("group", "inline"):
        opts.update(reentry=512, inline=piece == "inline")
    if not activation and opts["prep"]:
        opts["prep"] = replace(opts["prep"], activation_carry=None)
    return service, depths, replace(policy, rank_mask=mask), opts


def rebuild(i, row, captured, plan):
    problem, release = captured
    service, depths, policy, opts = configure(problem, plan)
    info = simulate(service, depths, policy, **opts)
    stats = info["stats"]
    if stats.get("terminal_window", 0) != row["terminal_window"]:
        raise ValueError("terminal overlap changed")
    info["demand_dat"] = [service.dat[r*10+j] for r, d in enumerate(depths) for j in range(10-d)]
    info["visibility"] = service.visibility
    rankset = row.get("service_keys", row["keys"])
    owners = row["owners"]
    native = s.broad.native_trace((info["ticks"], (), row["terminal_window"]), info, s.DOWNS[i],
                                  s.SOURCES[i], rankset, depths, row["cursor"], row["early_jobs"],
                                  owners, release=release)
    row["expert_count"] = info["ticks"] + row["controller_count"]
    row["embedded_prep"] += stats.get("activation_prep_delta", 0)-row["components"].get("activation_prep_delta", 0)
    row["components"].update({k: stats.get(k, 0) for k in (*s.p.TERMS, "activation_prep_delta")})
    native.update({k: row[k] for k in ("layer", "controller_count", "body_wrap_count", "keys",
                                      "service_keys", "service_to_logical", "logical_to_service",
                                      "order_fee", "order_selector") if k in row})
    return native


FIELDS = ("ticks", "idle_wait", "read_cost", "work", "host_gap", "exposed", "sync_bytes",
          "sync_requests", "polls", "carried_service", "sync_service", "publish", "gate_cost")


def evaluate(problem, plan):
    service, depths, policy, opts = configure(problem, plan)
    row = simulate(service, depths, policy, **dict(opts, detail=False))
    stats = row["stats"]
    return (row["ticks"], *(stats.get(k, 0) for k in FIELDS[1:]))


def search_layer(i):
    problem, plans, expected = PROBLEMS[i]
    control = evaluate(problem, CONTROL)
    if control[0] != expected:
        raise ValueError(("baseline mismatch", i, control[0], expected))
    return [evaluate(problem, plan) for plan in plans]


def sweep(data, lookup):
    problems = []
    target = tuple(data["target"])
    trace, rows = position(data, target, problems, lookup=lookup)
    plans = grid(data["quick"])
    PROBLEMS[:] = [(problem, plans, row["expert_count"]-row["controller_count"])
                   for (problem, _), row in zip(problems, rows, strict=True)]
    with multiprocessing.get_context("fork").Pool(data["workers"]) as pool:
        layers = pool.map(search_layer, range(len(rows)))
    scores = [tuple(map(sum, zip(*ls))) for ls in zip(*layers)]
    base = plans.index(CONTROL)
    win = min(range(len(plans)), key=lambda j: (scores[j][0], plans[j] != CONTROL))
    best, _ = position(data, target, [], plans[win], lookup=lookup)
    if best["ticks"]-trace["ticks"] != scores[win][0]-scores[base][0]:
        raise ValueError("winning detailed replay differs from search")
    return trace, best, plans, scores, layers, win, problems


def response(problems, plan):
    """Factorial service sensitivities, each re-running every HEAD and join."""
    result = {}
    for sd, wire, visible, cpu in product((0, 1), repeat=4):
        label = "+".join(k for k, yes in zip(("sd", "pi", "visibility", "work"),
                                              (sd, wire, visible, cpu)) if yes) or "reference"
        sums = [0]*len(FIELDS)
        dat = 0
        for (service, depths, policy, opts), _ in problems:
            if sd:
                service = replace(service, dat=tuple(round(x*.9) for x in service.dat))
            if visible:
                service = replace(service, visibility=0)
            opts = dict(opts)
            if wire:
                if opts["wire_delta"] is not None:
                    raise ValueError("unexpected wire adjustment")
                opts["wire_delta"] = lambda *args: -round(.1*args[-1])
            if cpu:
                # Leave the terminal consume unchanged to preserve the next Q0
                # lease. Keep paired contention deltas and all probe charges.
                clock = opts["timing"]
                work = tuple(round(x*.9) for x in clock.consume[:-1])+clock.consume[-1:]
                opts["timing"] = s.broad.PricedClock(clock.base, work, clock.delta, clock.matched)
            dat += sum(service.dat[10*r+j] for r, d in enumerate(depths) for j in range(10-d))
            result_row = evaluate((service, depths, policy, opts), plan)
            sums = [a+b for a,b in zip(sums, result_row, strict=True)]
        result[label] = dict(zip(FIELDS, sums, strict=True), sd_service=dat)
    for item in result.values():
        item["saved_ms"] = (result["reference"]["ticks"]-item["ticks"])/MS
    return result


def execute(data, stream):
    s.initialize(data, stream)
    target = tuple(data["target"])
    runs = [sweep(data, lookup) for lookup in (True, False)]
    trace = runs[0][0]
    lookup = runs[0][1]["ticks"] <= runs[1][1]["ticks"]
    _, best, plans, scores, layers, win, problems = runs[int(not lookup)]
    # O is before the expert barrier. Its time includes re-observing early
    # work. Verify additivity on the winning replay, not by summing waits.
    probes = {}
    for checks, fee in [(1,256), (2,256), (4,256), (8,256), (2,512), (4,512), (8,512)]:
        candidate, _ = position(data, target, [], checks=checks, fee=fee)
        probes[f"{checks}/{fee}"] = dict(ticks=candidate["ticks"],
            saved_ms=trace["ms"]-candidate["ms"], waits=candidate["attribution"]["totals"]["wait_cause"])
    checks = min((1,2,4,8), key=lambda i: probes[f"{i}/256"]["ticks"])
    chosen, _ = position(data, target, [], plans[win], lookup=lookup, checks=checks)
    if chosen["ticks"]-best["ticks"] != probes[f"{checks}/256"]["ticks"]-trace["ticks"]:
        raise ValueError("projection and expert clocks interacted")
    chosen["arm"] += "/searched"
    chosen["search"] = dict(zip(AXES, plans[win]), lookup=lookup, o_groups=checks)
    entry = {}
    for check in sorted({1, checks}):
        other, _ = position(data, target, [], entry=90, checks=check)
        entry[check] = (probes[f"{check}/256"]["ticks"]-other["ticks"])/MS
    response_grid = dict(control=response(runs[0][-1], CONTROL), selected=response(problems, plans[win]))
    if response_grid["selected"]["reference"]["ticks"]!=scores[win][0]:
        raise ValueError("control sensitivity mismatch")
    common = dict(trace=trace, best=chosen, winner=chosen["search"], checks=probes, entry_ms=entry,
                  sensitivity=response_grid, compare=gaps.compare(trace,chosen), axes=AXES,
                  fields=FIELDS, plans=plans, control=CONTROL, orders={})
    for name, (prior, _, _, results, costs, index, _) in zip(("lookup","logical"), runs):
        fixed = prior["ticks"]-results[plans.index(CONTROL)][0]
        common["orders"][name] = dict(fixed=fixed, scores=results, layers=costs, winner=index)
    common["metrics"] = dict(control_ms=trace["ms"], winner_ms=chosen["ms"],
        saved_ms=trace["ms"]-chosen["ms"], plans=2*len(plans), layer_trials=2*len(plans)*len(layers))
    return common


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--id", default="b01")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    a = parser.parse_args()
    data, control = inputs(a.root.resolve(), a.workers)
    data.update(target=[a.id, a.step], quick=a.quick)
    result = json.loads(gzip.decompress(s.runner.remote("token", data, control.read_bytes())))
    a.out.mkdir(exist_ok=True, parents=True)
    save(result,a.out)
    print(result["metrics"])


def save(result, out):
    for field in ("trace", "best"):
        (out/(field+".json")).write_text(json.dumps(result.pop(field),separators=(",", ":")))
    with gzip.open(out/"grid.json.gz", "wt", compresslevel=2) as f:
        json.dump(result, f, separators=(",", ":"))
    from .v6_token_report import render
    render(out,result)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
