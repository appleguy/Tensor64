"""Local, standalone inspection of matched token traces and schedule grids."""
import gzip
import json
from pathlib import Path

from .v6_schedule import TICK_HZ

MS = TICK_HZ / 1000


def pareto(items):
    """Per-resource time frontier. Other resource trades survive in the full grid."""
    low = float("inf")
    for ticks, cost, key in sorted(items):
        if cost < low:
            yield dict(ms=ticks/MS, cost=cost, key=key)
            low = cost


def opening(trace):
    """Try issuing after the image upload and draining before the first consumer."""
    first = [s for s in trace["spans"] if s[0]>=trace["readout_start"]][:4]
    if len(first)!=4 or [s[3] for s in first[1:]]!=[
            "Prepare one Q6 vocabulary vector", "Open first output PI", "Read first output band"]:
        return dict(eligible=False)
    _, prep, issue, wire = first
    if prep[1]!=issue[0] or issue[1]!=wire[0]:
        raise ValueError("changed first output issue")
    p, w = prep[1]-prep[0], wire[1]-wire[0]
    trials = []
    for slowdown in (0, 20, 50):
        for fee in (256, 512):
            elapsed = max(round(p*(100+slowdown)/100),w)+fee
            trials.append(dict(prep_penalty_pct=slowdown, extra_count=fee,
                               saved_ms=(p+w-elapsed)/MS))
    return dict(eligible=True, prep_ms=p/MS, wire_ms=w/MS, upper_ms=min(p,w)/MS,
                trials=trials, condition="Private output slot and unchanged image and PI issue costs. "
                "Requires compatible prep and PI access. Separate sensitivity only.")


def analysis(grid, trace, best, reference_plan=None):
    fields, plans = grid["fields"], grid["plans"]
    orders = grid["orders"]
    names = ["lookup", *grid["axes"]]
    reference = [True, *grid["control"]]
    chosen = [grid["winner"][k] for k in names]
    indices = {tuple(p): j for j,p in enumerate(plans)}
    def price(key):
        record = orders["lookup" if key[0] else "logical"]
        return record["fixed"]+record["scores"][indices[tuple(key[1:])]][0]
    base, selected = price(reference), price(chosen)
    body_gain = grid["checks"][str(grid["winner"]["o_groups"])+"/256"]["saved_ms"]
    if base!=trace["ticks"] or abs(selected/MS-body_gain-best["ms"])>1e-7:
        raise ValueError("grid does not reproduce trace")
    axes = {}
    for i,name in enumerate(names):
        vals = [True,False] if not i else sorted({p[i-1] for p in plans})
        cost, value = min((price(reference[:i]+[v]+reference[i+1:]),v) for v in vals)
        undone = price(chosen[:i]+[reference[i]]+chosen[i+1:])
        axes[name] = dict(best_single=value, single_ms=(base-cost)/MS,
                          selected=chosen[i], remove_ms=(undone-selected)/MS)
    o = grid["winner"]["o_groups"]
    gain = grid["checks"][str(o)+"/256"]["saved_ms"]
    axes["o_groups"] = dict(best_single=o, selected=o, single_ms=gain, remove_ms=gain)
    items = [(r["fixed"]+row[0], row, (k,j)) for k,r in orders.items()
             for j,row in enumerate(r["scores"])]
    frontiers = {field:list(pareto((t,row[n],key) for t,row,key in items))
                 for n,field in enumerate(fields[1:],1)}
    # Preserve the least-work choice even if it lengthens this prediction.
    # Report milliseconds and byte/request counts in separate units.
    resources = {}
    for k,points in frontiers.items():
        point = points[-1]
        order, index = point["key"]
        unit = "count" if k in ("sync_requests","polls") else "bytes" if k=="sync_bytes" else "ms"
        div = MS if unit=="ms" else 1
        start = orders["lookup"]["scores"][indices[tuple(grid["control"])]][fields.index(k)]
        resources[k] = dict(unit=unit, baseline=start/div, minimum=point["cost"]/div,
                            wall_ms=point["ms"], plan=dict(zip(grid["axes"],plans[index]), order=order))
    curves = []
    for i,(a,b) in enumerate(zip(trace["layers"], best["layers"], strict=True)):
        def layer_cost(layer):
            return (layer["end"]-layer["start"])/MS
        curves.append(dict(layer=i, baseline=layer_cost(a), selected=layer_cost(b),
                           saved_ms=layer_cost(a)-layer_cost(b), keys=a["keys"]))
    summary = {k:v for k,v in grid.items() if k not in ("orders","plans")}
    summary.update(schema="v6-token-search-v1", id=trace["id"], step=trace["step"], live=trace["live"],
                   evidence="SIM-UNVALIDATED", isolated=axes, layers=curves, frontiers=frontiers,
                   resource_minima=resources, opening=opening(trace), output=trace["attribution"]["readout_probe"],
                   limits=["One later position with prior admission and forecast state. No prefill or answer averaging.",
                           "O checks and first-gate overlap are proposals. No measured joint console timing.",
                           "Resource service changes are conditional, separate from the schedule ranking.",
                           "Mixed CPU/RSP and SP DMA spans cannot identify internal stalls. RDRAM clocks unresolved."])
    for name,t in (("control",trace),("selected",best)):
        att = t["attribution"]
        summary[name+"_account"] = dict(waits=att["totals"]["wait_cause"], sync=att["synchronous_pi"]["by_gate"],
                                         demand=att["demand"], resources=att["totals"])
        summary["metrics"][name+"_wait_ms"] = sum(att["totals"]["wait_cause"].values())
    summary["metrics"].update(standalone_sum_ms=sum(x["single_ms"] for x in axes.values()),
                              min_layer_gain_ms=min(x["saved_ms"] for x in curves),
                              max_layer_gain_ms=max(x["saved_ms"] for x in curves))
    summary["coverage"] = coverage(summary)
    if reference_plan is not None:
        # Every expert trial ends in a drain and preserves the final consumer.
        # Use its actual recorded layer costs with the independent O replay.
        key = [reference_plan[k] for k in names]
        check = str(reference_plan["o_groups"])+"/256"
        predicted = price(key)/MS-grid["checks"][check]["saved_ms"]
        summary.update(fixed_plan=reference_plan)
        summary["metrics"].update(fixed_ms=predicted, fixed_saved_ms=trace["ms"]-predicted)
    return summary


def coverage(summary):
    # Link evidence to the schedules that can move each constraint. Additional
    # trace labels stay visible until a new producer supplies a causal model.
    levers = {
        "Synchronous read must join before use": "first_gate, cross_rank_mask, fragment, lookup",
        "SD transfer pending": "lookup and release timing, SD service sensitivity",
        "Next legal HEAD poll": "idle_pause, inline handoff",
        "HEAD visibility delay": "idle_pause, visibility sensitivity",
        "Consumer finished before PI": "largest_first_mask, fragment, PI and work sensitivity",
        "Activation ready before PI": "activation, first_gate",
        "Q6 strip ready before PI": "row32 versus grouped joins",
        "Waiting for complete O input": "o_groups with both probe fees",
        "No preceding W8": "V0 wire sensitivity only, startup ownership unresolved",
        "Opening output transfer": "prep overlap sensitivity only, concurrency unverified",
    }
    a, b = (summary[k+"_account"]["waits"] for k in ("control", "selected"))
    return {k:levers.get(k, "Unmodeled dependency") for k in sorted(a.keys() | b.keys())}


def render(out, grid=None, reference_plan=None):
    out = Path(out)
    if grid is None:
        with gzip.open(out/"grid.json.gz","rt") as f:
            grid = json.load(f)
    trace, best = (json.loads((out/(s+".json")).read_text()) for s in ("trace","best"))
    summary = analysis(grid, trace, best, reference_plan)
    (out/"score.json").write_text(json.dumps(summary, indent=1, allow_nan=False)+"\n")
    page = Path(__file__).with_name("v6_token_view.html").read_text()
    data = json.dumps([summary, trace, best], ensure_ascii=True, separators=(",",":")).replace("<", "\\u003c")
    (out/"index.html").write_text(page.replace("/* TOKEN_DATA */",data))
    return summary["metrics"]


if __name__=="__main__":
    from argparse import ArgumentParser
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--reference", type=Path, help="Price the winner of another token score.json here")
    args = cli.parse_args()
    frozen = json.loads(args.reference.read_text())["winner"] if args.reference else None
    print(render(args.out, reference_plan=frozen))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
