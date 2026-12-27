"""Paired marginal demand of the recorded v6 priced decisions.

Same pre-router programs at each depth and no retention. Measured short
windows and the model's coupled attention windows are separate experiments.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from statistics import mean

from . import v6_horizon as h
from . import v6_prefix_depth as depth
from .buffer_feedback import Budget
from .v6_priced_feedback import BENCH
from .v6_schedule import LAYERS, MS, summarize
from .v6_prefetch_table import PATCH
from .v6_window import DEPTH, window

PROFILES = depth.PROFILES
CAPS = (2, 4)
PAIRS = ((0, 1), (3, 2))
PERIOD = 10


def inputs(root):
    search = root / "console-cycle-20261227/search"
    frozen = json.loads((search / "depth/search.json").read_bytes())
    observed = search / "decision/measured/comparison.json"
    data = h.inputs(root)
    data["frozen"] = frozen["step_gain_count_vs_fixed8"]["fixed"]
    if observed.is_file():
        capture = json.loads(observed.read_bytes())
        data["observed"] = physical(capture.get("result", capture))
    return data


@dataclass(frozen=True)
class Layer:
    # Indexed by the number of omitted slots, starting at the frozen list.
    vectors: tuple
    omitted: tuple
    full: tuple


def layer(row, warm, keys, cap):
    """Remove in reverse order so a page is lost only after its children."""
    actions, ready, _ = depth.slate(row, warm, cap)
    vector = tuple(ready[k] for k in keys)
    vectors, omitted = [vector], []
    for k, page in reversed(actions[-2:]):
        role = keys.index(k) if k in keys else None
        omitted.append((page + 1, role))
        if role is not None:
            if vector[role] != page + 1:
                raise ValueError("non-prefix omission")
            vector = vector[:role] + (page,) + vector[role+1:]
        vectors.append(vector)
    return Layer(tuple(vectors), tuple(omitted), tuple(p+1 for _,p in actions))


def routes(model, samples, engines, data):
    """Fit the archived post-input tables, then condition only on past reveals."""
    weights = depth.values(engines)
    result = {cap: [] for cap in CAPS}
    for hold, (pins, spec, fold) in enumerate(samples):
        tables = depth.Tables([seq for j, seq in enumerate(model.prompts) if j != hold], weights)
        warm = [[(mask >> k) & 1 for k in range(h.KEYS)] for mask in pins]
        if sum(map(sum, warm)) != 69 or sum(spec["counts"]) != 8*LAYERS:
            raise ValueError("not the fixed 69+8 control")
        seq = model.prompts[hold]
        orders = list(tables.causal(seq))
        for cap in CAPS:
            route = []
            for rows, step in zip(orders, seq[1:], strict=True):
                route.extend(layer(row, cache, group, cap)
                             for row, cache, group in zip(rows, warm, step.layers, strict=True))
            result[cap].append(route)
    for cap, prompts in result.items():
        if sum(map(len, prompts)) != 535*LAYERS:
            raise ValueError("incomplete route stream")
        for name, price in engines.items():
            # Run the original accounting on the entire frozen selection.
            gains = []
            for (_, spec, fold), prompt in zip(samples, prompts, strict=True):
                replay = h.Replay(model, fold, spec, name, data)
                steps = []
                for j in range(0, len(prompt), LAYERS):
                    rows = prompt[j:j+LAYERS]
                    steps.append(dict(codes=[r.vectors[0] for r in rows], checks=0,
                                      deep=sum(page >= 3 for r in rows for page in r.full)))
                gains.extend(depth.run_arm(replay, price, steps, False, None, cap)["gain"])
            if gains != data["frozen"][name][str(cap)]:
                raise ValueError(f"fixed eight changed at depth {cap}, {name}")
    return result


def histogram(prompts, counts):
    """Phase at the first actual demand descriptor, after joined early jobs."""
    bins = Counter()
    for prompt in prompts:
        sent = 0
        for j, row in enumerate(prompt):
            n = counts[j % len(counts)]
            v = row.vectors[8-n]
            sent += n
            bins[(*v, sent % DEPTH)] += 1
            sent += 40 - sum(v)
    return [list(key) + [count] for key, count in sorted(bins.items())]


def export(routes, blocks=None):
    sequences = {"fixed8": (8,)}
    if blocks:
        for a, b in PAIRS:
            counts = tuple(row["issued"] for row in blocks[b])
            for offset in range(PERIOD):
                sequences[f"pair{a}_offset{offset}"] = counts[offset:] + counts[:offset]
    bins, index = {}, {}
    for cap, prompts in routes.items():
        cache = {}
        index[cap] = {}
        for method, counts in sequences.items():
            if counts not in cache:
                key = f"d{cap}_{method}"
                bins[key] = histogram(prompts, counts)
                cache[counts] = key
            index[cap][method] = cache[counts]
    # Given the same observed actions, job counts are service-independent.
    return dict(histograms=bins, index={name: index for name in PROFILES})


def physical(result):
    """Use Console's decoded capture. Verify the past-only state transition."""
    from .sc64_tail.window_score import measure
    if (result["mode"] != "image_c" or not result["trace_usable"] or
            not result["timing_usable"] or len(result["cases"]) != 4*PERIOD):
        raise ValueError("expected the accepted forty-case capture")
    blocks = []
    for b, policy in enumerate(("fixed8", "priced", "priced", "fixed8")):
        state = Budget(8)
        block = []
        for i, case in enumerate(result["cases"][PERIOD*b:PERIOD*(b+1)]):
            f = case["feedback"]
            n = state.count
            ready = case["first_head"]
            wait = case["guest_count"] - case["polls"][0]["hi"]
            after = BENCH.after(state, ready, wait) if policy == "priced" else Budget(8)
            expected = dict(policy=policy, block=b, position=i, issued=n, clean=state.clean,
                            strikes=state.strikes, ready=ready, wait=wait, next_n=after.count,
                            next_clean=after.clean, next_strikes=after.strikes, pattern="j")
            if any(f[k] != v for k,v in expected.items()):
                raise ValueError("recorded choice differs from accepted policy")
            if [p["cart"] for p in case["pages"]] != depth.SLOTS[-8:][:n]:
                raise ValueError("landing changed")
            measured = measure(case, dict(controls={}, observe=f["target"],
                                           pi_ends=[1047420, 2086583]), issued=n)
            if (measured["retry"] != wait or case["polls"][-1]["head"] != n or
                    not case["guest_count"] <= f["decision_lo"] <= f["decision_hi"] <= measured["elapsed"]):
                raise ValueError("unfinished or inconsistent drain")
            block.append(dict(expected, elapsed=measured["elapsed"], stage=measured["stage"],
                              post=measured["post"], ends=measured["ends"],
                              last_upper=max(measured["bounds"][-1]),
                              decision=f["decision_count"], first=measured["first_sample"]))
            state = after
        blocks.append(block)
    return blocks


def dispatch(price, vector, sent, count):
    """Exact ring costs. The early list is always observed before demand."""
    crossed = int(sent % DEPTH + count > DEPTH)
    first = sent + count
    actual, split = price(vector, first)
    nominal = price(vector)[0]["ticks"]
    delta = crossed * price.wrap + actual["ticks"] - nominal
    return first + actual["jobs"], delta, crossed, split


def marginal(price, layer, trim, counts):
    """Unwrapped wall cost, attributed in reverse removal order."""
    for j in range(trim):
        page, rank = layer.omitted[j]
        diff = price(layer.vectors[j+1])[0]["ticks"] - price(layer.vectors[j])[0]["ticks"]
        if rank is None and diff:
            raise ValueError("lost demand without a hit")
        slot = 8 - j
        counts["removed"] += 1
        counts["useful"] += int(rank is not None)
        counts["demand"] += diff
        counts["deep_patch"] += PATCH * int(page >= 3)
        for tag in (f"page{page}", f"slot{slot}"):
            counts[tag+"_removed"] += 1
            counts[tag+"_hits"] += int(rank is not None)
            counts[tag+"_demand"] += diff
        if rank is not None:
            counts[f"rank{rank}_demand"] += diff


def effects(price, prompts, sequences, remap):
    """Recompute each arm's cumulative ring offset until the prompt ends."""
    rows = []
    for hold, (prompt, issues) in enumerate(zip(prompts, sequences, strict=True)):
        if len(prompt) != len(issues) or len(prompt) % LAYERS:
            raise ValueError("step alignment")
        fixed = priced = 0
        for k, (item, n) in enumerate(zip(prompt, issues)):
            if k % LAYERS == 0:
                counts = Counter()
            trim = 8 - n
            if not 0 <= trim <= 2:
                raise ValueError("unsupported issue count")
            marginal(price, item, trim, counts)
            fixed, x, first, second = dispatch(price, item.vectors[0], fixed, 8)
            priced, y, post, demand = dispatch(price, item.vectors[trim], priced, n)
            counts["fixed_wraps"] += first + second
            counts["priced_wraps"] += post + demand
            counts["post_wrap_delta"] += post - first
            counts["demand_wrap_delta"] += demand - second
            counts["ring"] += x - y
            if k % LAYERS == LAYERS - 1:
                counts["patch"] = counts["removed"] * PATCH
                counts["remap"] = counts["removed"] * remap
                counts["hold"] = hold
                rows.append(counts)
    total = Counter()
    for row in rows:
        total.update(row)
    total.pop("hold", None)
    return rows, total


def paired(blocks, a, b):
    """Elapsed includes the decision and excludes stage in both arms."""
    return [dict(issued=y["issued"], elapsed=x["elapsed"]-y["elapsed"],
                 fee=y["decision"]-x["decision"], fixed_fee=x["decision"],
                 priced_fee=y["decision"], stage=x["stage"]-y["stage"],
                 wait=x["wait"]-y["wait"], post=x["post"]-y["post"])
            for x,y in zip(blocks[a], blocks[b], strict=True)]


def rotate(prompts, prices, phase):
    """Replay independent recorded blocks, including the fixture's reset.

    An offset starts partway through an already running measured block. The
    last probe can request seven for a successor the fixture never measured.
    """
    return [[prices[(i+phase) % PERIOD] for i in range(len(p))] for p in prompts]


def summarize_effects(rows, totals, windows):
    """Report matched elapsed, stage-for-patch and uninstrumented fixed8."""
    values = Counter()
    gains = []
    holds = defaultdict(list)
    offset = 0
    for history in windows:
        for start in range(0,len(history),LAYERS):
            step = rows[offset]
            offset += 1
            for w in history[start:start+LAYERS]:
                values.update(w)
            elapsed = sum(w["elapsed"] for w in history[start:start+LAYERS])
            gain = elapsed - step["demand"] + step["ring"] + step["patch"] + step["remap"] + step["deep_patch"]
            gains.append(gain*MS)
            holds[step["hold"]].append(gain*MS)
    if len(gains) != len(rows):
        raise ValueError("mismatched steps")
    scale = MS / len(rows)
    per_step = {key+"_ms":values[key]*scale for key in
                ("elapsed","fee","fixed_fee","priced_fee","stage","wait","post")}
    per_step.update({key+"_ms":totals[key]*scale for key in
                     ("demand","patch","deep_patch","remap","ring")})
    net = mean(gains)
    pages = {}
    for k in ("page1","page2","page3","page4","slot8","slot7"):
        pages[k] = dict(omissions=totals[k+"_removed"], useful=totals[k+"_hits"],
                        demand_ms=totals[k+"_demand"]*scale)
    return dict(net_ms=net, per_ten_ms=net*PERIOD/LAYERS, steps=len(gains),
                stage_replaces_patch_ms=net+(values["stage"]-totals["patch"])*scale,
                native_fixed_ms=net-values["fixed_fee"]*scale,
                elapsed_excluding_decisions_ms=(values["elapsed"]+values["fee"])*scale,
                faster=sum(t>0 for t in gains), slower=sum(t<0 for t in gains),
                added_ms=summarize([-t for t in gains]), per_prompt=[mean(x) for x in holds.values()],
                price_ms_per_omission=totals["demand"]*MS/totals["removed"] if totals["removed"] else None,
                transfer_ms_per_omission=values["elapsed"]*MS/totals["removed"] if totals["removed"] else None,
                by_page=pages, rank_ms=[totals[f"rank{i}_demand"]*scale for i in range(4)],
                **{key:totals[key] for key in ("removed","useful","fixed_wraps","priced_wraps",
                                              "post_wrap_delta","demand_wrap_delta")}, **per_step)



def coupled(model, name, blocks, a, b):
    """Move only the observed media endpoints into the ordinary attention plan.

    Verify all ten possible alignments independently of the routed demand.
    The decision is made after each window, using observed readiness only.
    """
    plans = model.costs(name)["attention"]
    service = model.services[name]
    prices, margins, direct = [], [], []
    for fixed, priced in zip(blocks[a], blocks[b], strict=True):
        clean = []
        for plan in plans:
            pair = [window(service, plan, p["issued"], "nominal", endpoints=p["ends"])
                    for p in (fixed, priced)]
            margins.extend(w["slack"] for w in pair)
            clean.append(pair[0]["count"] - pair[1]["count"])
            for p, w in zip((fixed, priced), pair):
                if p["issued"] == 8:
                    choice = BENCH.after(Budget(8), w["ready"], w["drain"])
                    direct.append(choice)
        prices.append(clean)
    # Exhaustive over the measured endpoints x layer positions. Since every
    # next state is the initial clean eight, induction covers any alignment.
    first = min(p["count"] for p in plans)
    latest = max(p["last_upper"] for block in (a, b) for p in blocks[block])
    conservative = first - latest - service.visibility
    if set(direct) != {Budget(8)} or min(margins) < 0 or conservative < 0:
        raise ValueError("new service, replay coupled choices before valuing them")
    fixed_dec, priced_dec = [mean(p["decision"] for p in blocks[block]
                                  if p["issued"] == p["ready"] == 8)
                             for block in (a, b)]
    return dict(min_slack=min(margins), max_slack=max(margins),
                checks=len(direct), min_first=first, latest_upper=latest,
                visibility=service.visibility, lower_slack=conservative,
                max_raw=max(p["ends"][-1] for block in (a,b) for p in blocks[block]),
                issued=8, removed=0, clean_fixed_count=fixed_dec, clean_priced_count=priced_dec,
                matched_ms=(fixed_dec-priced_dec)*LAYERS*MS,
                native_fixed_ms=-priced_dec*LAYERS*MS,
                forced_transport_delta=prices)


def across_offsets(cases):
    """Pool each case once per offset. A route therefore loses slot 8 four times."""
    steps = sum(c["steps"] for c in cases)
    skipped = sum(c["removed"] for c in cases)
    hits = sum(c["useful"] for c in cases)
    def avg(key):
        return sum(c["steps"] * c[key] for c in cases) / steps

    pages = {}
    for d in range(1, 5):
        key = f"page{d}"
        saved = [c["by_page"][key] for c in cases]
        removed = sum(p["omissions"] for p in saved)
        useful = sum(p["useful"] for p in saved)
        demand = sum(p["demand_ms"] * c["steps"] for p, c in zip(saved, cases, strict=True))
        pages[key] = dict(omissions=removed, useful=useful, demand_ms=demand/steps,
                          cost_per_omission_ms=demand/removed if removed else None)
    if sum(p["useful"] for p in pages.values()) != hits or skipped != sum(
            p["omissions"] for p in pages.values()):
        raise ValueError("unattributed page loss")
    cutoff = (avg("elapsed_ms") - avg("net_ms")) * steps / skipped
    return dict(steps=steps, omissions=skipped, useful=hits, pages=pages,
                break_even_ms=cutoff, break_even_count=cutoff/MS,
                transfer_ms_per_omission=avg("elapsed_ms") * steps/skipped,
                demand_ms_per_omission=avg("demand_ms") * steps/skipped,
                **{k: avg(k) for k in ("elapsed_ms", "demand_ms", "net_ms", "fee_ms",
                   "stage_ms", "patch_ms", "remap_ms", "deep_patch_ms", "ring_ms",
                   "forced_ms", "native_fixed_ms", "stage_replaces_patch_ms")})


def study(model, engines, prepared, blocks):
    report = dict(metrics={}, profiles={}, measured={})
    metrics = report["metrics"]
    for a,b in PAIRS:
        events = paired(blocks,a,b)
        report["measured"][a] = dict(fixed=a, priced=b, events=events,
            fixed_rows=blocks[a], priced_rows=blocks[b],
            counts=[p["issued"] for p in events],
            saved_count=sum(p["elapsed"] for p in events),
            stage_saved_count=sum(p["stage"] for p in events),
            decision_added_count=sum(p["fee"] for p in events))
    for name, price in engines.items():
        profile = report["profiles"][name] = {}
        for a,b in PAIRS:
            profile[a] = dict(coupled=coupled(model,name,blocks,a,b), depths={}, pooled={})
            metrics[f"{name}_pair{a}_coupled_slack_count"] = profile[a]["coupled"]["lower_slack"]
        for cap,prompts in prepared.items():
            cache = {}
            for a,b in PAIRS:
                cases = []
                events = report["measured"][a]["events"]
                for phase in range(PERIOD):
                    windows = rotate(prompts, events, phase)
                    sig = tuple(w["issued"] for w in events), phase
                    if sig not in cache:
                        choices = [[w["issued"] for w in seq] for seq in windows]
                        cache[sig] = effects(price, prompts, choices, model.remap)
                    rows, totals = cache[sig]
                    summary = summarize_effects(rows, totals, windows)
                    # Diagnostic only. Preserve the measured omissions and
                    # incremental fee but restore the real body time budget.
                    forced = profile[a]["coupled"]["forced_transport_delta"]
                    if any(delta for row in forced for delta in row):
                        raise ValueError("nonzero normal body transfer difference")
                    summary["forced_ms"] = summary["net_ms"]-summary["elapsed_excluding_decisions_ms"]
                    cases.append(summary)
                profile[a]["depths"][cap] = cases
                pooled = profile[a]["pooled"][cap] = across_offsets(cases)
                prefix = f"{name}_pair{a}_depth{cap}"
                for k in ("net_ms", "useful", "demand_ms"):
                    metrics[prefix+"_"+k] = cases[0][k]
                for k in ("net_ms", "break_even_count"):
                    metrics[prefix+"_pooled_"+k] = pooled[k]
    for cap in CAPS:
        rows = [r for profile in report["profiles"].values() for pair in profile.values()
                for r in pair["depths"][cap]]
        for k in ("net_ms","demand_ms","forced_ms","stage_replaces_patch_ms"):
            metrics[f"depth{cap}_{k}_min"] = min(r[k] for r in rows)
            metrics[f"depth{cap}_{k}_max"] = max(r[k] for r in rows)
    return report



def verify(model, engines, prepared, blocks):
    """Cross-check the independent two-page adapter on every distinct alignment."""
    from .v6_depth_value import Prompt
    prompts = prepared[2]
    selections = {tuple(w["issued"] for w in blocks[b]) for _, b in PAIRS}
    checked = Counter()
    for name, price in engines.items():
        refs = [Prompt(model, i, name, [0]*(len(p)//LAYERS)) for i, p in enumerate(prompts)]
        for seq in selections:
            for phase in range(PERIOD):
                choices = rotate(prompts, seq, phase)
                for ref, prompt, issues in zip(refs, prompts, choices, strict=True):
                    selected = tuple(tuple(issues[j:j+LAYERS]) for j in range(0, len(issues), LAYERS))
                    legacy, wraps = ref.compare(selected)
                    rows, totals = effects(price, [prompt], [issues], model.remap)
                    if totals["priced_wraps"] - totals["fixed_wraps"] != wraps:
                        raise ValueError("wrap mismatch")
                    for r, old in zip(rows, legacy, strict=True):
                        if (r["demand"], r["ring"], r["patch"] + r["remap"], r["useful"]) != (
                                old["demand8"] + old["deeper"], old["ring"],
                                old["host"], old["useful8"] + old["useful_more"]):
                            raise ValueError("two-page adapter mismatch")
                        checked[name] += 1
    return dict(matched_steps=checked)


def evaluate(stream, data, args):
    model, samples = h.setup(stream, data)
    engines = {name: depth.Price(model.services[name]) for name in PROFILES}
    prepared = routes(model, samples, engines, data)
    if args == ["fixed"]:
        result = export(prepared)
    elif args == ["histograms"]:
        result = export(prepared, data["observed"])
    elif args == ["verify"]:
        result = verify(model, engines, prepared, data["observed"])
    elif args == ["score"]:
        result = study(model, engines, prepared, data["observed"])
    else:
        raise ValueError("expected fixed, histograms, verify or score")
    print(json.dumps(result, separators=(",", ":")))
