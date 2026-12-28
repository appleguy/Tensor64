"""Join paired c128 cache, head, body and display replays at legal boundaries.

All signed gains are bare minus policy. No extra bandwidth, bypass, or
arithmetic credit. The two head mirrors are reported separately. After
inspection neither is a fresh validation sample.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import fmean

from .v6_cache_map import PLANS
from .v6_cache_search import DONORS
from .v6_schedule import MS, LAYERS

MIRRORS = ("P0", "P1")
HEAD_LOOKUP = 16 * 250
REFERENCE = "layer4"
POLICIES = ("exposure4", "exposure8", "exposure10")


def read(path):
    return json.loads(path.read_bytes())


def deadlines(terminals, combine, thresholds, n):
    """Require whole predecessor ACK and observed readiness from last_window."""
    counts = Counter()
    admitted = Counter()
    minimum = {}
    for layer, window, residual, freq in terminals:
        if freq <= 0 or not 1 <= layer < LAYERS:
            raise ValueError("invalid window histogram")
        row = thresholds[layer]
        if row["layer"] != layer or row["predecessor"] != layer-1:
            raise ValueError("next-reader index")
        first = window - row["terminal_min_count"]
        after = row["post_consumer_min_count"]
        tail = residual + combine[layer-1] - after if after is not None else None
        counts[layer] += freq
        if first >= 0:
            admitted["first"] += freq
            if tail is not None and tail >= 0:
                admitted["second"] += freq
        for key, value in (("first", first), ("second", tail)):
            if value is not None:
                minimum[key] = min(value, minimum.get(key, value))
    if counts != Counter({i:n for i in range(1, LAYERS)}):
        raise ValueError("incomplete terminal coverage")
    return dict(first_pieces=admitted["first"], second_pieces=admitted["second"],
                min_slack_count=minimum)


def q0_price(arm, windows, combine, n, *, wide=False):
    """Only use a saved body price if the same pieces actually get through."""
    eligible = deadlines(windows, combine, arm["thresholds"], n)
    timing = arm["wo"]["0"] if wide else arm
    saved = timing["saved_calendars"]["none"]
    for name in ("first_pieces", "second_pieces"):
        if eligible[name] != saved[name]:
            raise ValueError(f"need a new body replay for {name}")
    expected = sum(r["post_consumer_min_count"] is not None for r in arm["thresholds"])
    if eligible["first_pieces"] != (LAYERS-1)*n or eligible["second_pieces"] not in (0, expected*n):
        raise ValueError("mixed coverage cannot use an aggregate body price")
    # The isolated price supplies a mean, not a new individual position clock.
    return dict(**eligible, mean_ms=-saved["mean_ms"], cold_ms=-saved["first_decode_ms"],
                ordinary_ms=-timing["ordinary"]["mean_ms"],
                ordinary_cold_ms=-timing["ordinary"]["first_decode_ms"])


def exit_join(reference, proof, positions):
    """One issue/join charge, then pay any wire still left at combine exit."""
    if (not isclose(-reference["mean_ms"], proof["fallback_ms"], abs_tol=1e-9)
            or reference["second_pieces"] or reference["min_slack_count"]["second"] >= 0):
        raise ValueError("exit join must replace the same deferred splits")
    ns = [v for v in proof["layers"].values()]
    if any(v["changed_retries"] or v["min_last_visible_to_sample_count"]<=0 for v in ns):
        raise ValueError("body visibility changed")
    extra = [-x*MS for x in proof["paired_incremental_count"]]
    if not isclose(fmean(extra), -proof["net_incremental_ms"], abs_tol=1e-9):
        raise ValueError("unpaired incremental join")
    first = fmean(x for (_,step),x in zip(positions,extra,strict=True) if step==1)
    return dict(reference,mean_ms=reference["mean_ms"]+fmean(extra),
                cold_ms=reference["cold_ms"]+first,
                exit_joins=len(ns)*len(positions),incremental_ms=fmean(extra))


def by_prompt(positions, gains):
    """Describe actual prompt starts. Drop a complete prompt without refitting."""
    sums, sizes = Counter(), Counter()
    first = {}
    for (fold, step), gain in zip(positions, gains, strict=True):
        if step != sizes[fold] + 1:
            raise ValueError("first decode or step missing")
        if step == 1:
            first[fold] = gain
        sums[fold] += gain
        sizes[fold] += 1
    total, n = sum(sums.values()), len(positions)
    if len(sizes) < 2:
        raise ValueError("need more than one prompt")
    return dict(mean_ms=total/n, first_ms=fmean(first.values()),
                warm_ms=(total-sum(first.values()))/(n-len(first)),
                first_per_prompt_ms=first,
                per_prompt_ms={k:sums[k]/v for k,v in sizes.items()},
                omit_prompt_ms={k:(total-sums[k])/(n-v) for k,v in sizes.items()},
                faster=sum(g>0 for g in gains))


def gains(positions, row, head):
    """Charge one descriptor lookup per head band, including first decode."""
    return [expert - (HEAD_LOOKUP + head["first_count" if step == 1 else "warm_count"])*MS
            for (_, step), expert in zip(positions, row["positions_ms"], strict=True)]


def differences(a, b):
    return [x-y for x,y in zip(a,b,strict=True)]


def summarize_series(positions, audit, compare, name):
    """Use decisions fixed on the matched tape. No elapsed comparisons across answers."""
    series = {}
    for d, b in product(DONORS,(0,1)):
        key = f"{d}/0/{b}"
        series[key] = {p:audit["results"][p]["search"][key]["with_head_ms"] for p in PLANS}
    return dict(name=name, positions=len(positions), cold=sum(s==1 for _,s in positions),
                unmodified_ms=compare, cache_ms=series,
                counts={p:audit["results"][p]["totals"] for p in PLANS})


def trajectories(directory, original):
    affine = read(directory/"affine/scored.json")
    out = {}
    for mode in ("matched", "free"):
        native = original if mode == "matched" else read(directory/"free-audit.json")
        raw = read(directory.parent/"linked"/f"v8-{mode}.json")
        other = affine["runs"][mode]
        if mode == "matched" and other["positions"] != raw["positions"]:
            raise ValueError("native and affine matched histories do not align")
        for a,label in ((True,"affine"),(False,"native")):
            pos = other["positions"] if a else raw["positions"]
            data = other["cache"] if a else native
            if data["positions"] != len(pos):
                raise ValueError("wrong denominator")
            base = {d:[other["base"][f"{d}/nominal/p{m}"]["mean_ms"] if a else
                       raw["results"][f"{d}/nominal"][f"wo0_av_exit_head0_p{m}"]["token_ms"]["mean"]
                       for m in range(2)] for d in DONORS}
            key = f"{label}_{mode}"
            out[key] = summarize_series(pos,data,base,key)
    return out


def fixed_comparisons(audit):
    """DAT pressure affects expert demand only. Each arm gets its own control."""
    result = {}
    for name in (*PLANS,"static4","admit4","layer3"):
        r = audit["results"][name]
        row = dict(totals=r["totals"], reuse=r["hits_per_fill"], capacity=r["capacity"],
                   copy=r["copy_sensitivity"], clocks={})
        for tag,x in r["search"].items():
            row["clocks"][tag] = dict(cache_and_head=x["with_head_ms"],
                                     parts=x["cost_ms"],counters=x["counters"])
        for suffix in ("page","swap"):
            alt = audit["results"].get(name+"_"+suffix)
            if alt:
                row[suffix] = dict(lines=alt["capacity"]["lines"],
                                   nominal=alt["search"]["resident1/0/1"]["with_head_ms"])
        result[name]=row
    return result

def schedule(directory, audit, wide):
    host = read(directory.parent/"linked/v8-matched.json")
    witness = read(directory.parent/"linked/v8-matched-traces.json")
    head = read(wide/"head/price.json")
    expert = read(wide/"experts.json")
    body = read(wide/"body/price.json")
    late = read(wide/"late/price.json")["donors"]
    positions = host["positions"]
    n = len(positions)
    if positions != expert["positions"] or audit["positions"] != n or body["positions"] != n:
        raise ValueError("different input calendars")
    combine = {e["layer"]:e["end"]-e["start"]
               for e in witness["wo0_av_exit_head0_p0"]["events"] if e["kind"]=="layer_combine"}
    folds = [i for i,(_,s) in enumerate(positions) if s == 1]
    out = {}
    for d,mirror in product(DONORS,MIRRORS):
        key = f"{d}/{mirror}"
        baseline = host["results"][d+"/nominal"]["wo0_av_exit_head0_"+mirror.lower()]["positions_ms"]
        if len(baseline)!=n:
            raise ValueError("invalid baseline")
        s = out[key] = dict(bare_ms=fmean(baseline), plans={}, paired={})
        vectors = {}
        for name,plan in expert["plans"].items():
            rows = plan["donors"][d]
            candidate = audit["results"][name]
            if folds != [r["first"] for r in candidate["folds"]]:
                raise ValueError("first-decode mismatch")
            if plan["layout"]["totals"] != candidate["totals"]:
                raise ValueError("placement altered admission")
            for b in (0,1):
                if candidate["search"][f"{d}/0/{b}"]["positions_ms"] != rows[f"{b}/separate"]["positions_ms"]:
                    raise ValueError("non-shared outcome differs from donor")
            fixed = head["primary"][name][mirror]
            stress = head["disjoint_50_vs_51_5_frame2"][name][mirror]
            alt = {k+"_count":stress[k]["vs_slower_bare"] for k in ("first","warm")}
            arms = s["plans"][name] = {}
            # First plan changes the cache only. Subsequent arms share the same
            # selections. Q0 issue is independent of first-band cache hits.
            for label, row_key, frame in (
                    ("ordinary","0/separate","frame0"),
                    ("bridge","1/separate","frame0"),
                    ("boot0","1/separate","frame0"),
                    ("boot1","1/field","frame1"),
                    ("boot1_after","1/field_after","frame1"),
                    ("boot1_raised","1/separate","frame1"),
                    ("moved","1/separate","frame2"),
                    ("wide_rate","1/separate","frame2"),
                    ("wide_exit","1/separate","frame2")):
                row = rows[row_key]
                shifted = label.startswith("wide_")
                values = gains(positions,row,alt if shifted else fixed[frame])
                vectors[name,label] = values
                agg = by_prompt(positions,values)
                if label in ("ordinary","bridge"):
                    q = dict(mean_ms=0, cold_ms=0,ordinary_ms=0,ordinary_cold_ms=0)
                else:
                    arm = (body["scenarios"]["wide_disjoint"]["donors"][d]
                           if shifted else body["primary"][d])
                    q = q0_price(arm, row["terminal_histogram"], combine, n,wide=shifted)
                    if label == "wide_exit":
                        q = exit_join(q, late[d], positions)
                debit = stress["bare_extra"]*MS if shifted else 0
                net = agg["mean_ms"] + q["mean_ms"] - debit
                # Same-clock ordinary includes the revised body cuts and the
                # disjoint bare head. Expert prices here stay at donor service.
                same = agg["mean_ms"] + q["mean_ms"] - q["ordinary_ms"]
                ordinary = s["bare_ms"] - q["ordinary_ms"] + debit
                if not isclose(ordinary-same,s["bare_ms"]-net,abs_tol=1e-9):
                    raise ValueError("unpaired baseline")
                arms[label] = dict(gain_ms=net, mean_ms=s["bare_ms"]-net,
                                   cold_gain_ms=agg["first_ms"]+q["cold_ms"]-debit,
                                   same_clock_ms=same, ordinary_elapsed_ms=ordinary,
                                   same_clock_cold_ms=agg["first_ms"]+q["cold_ms"]-q["ordinary_cold_ms"],
                                   q0_same_clock_ms=q["mean_ms"]-q["ordinary_ms"],
                                   head_and_expert=agg, body=q, head_base_debit_ms=debit,
                                   expert_ms=row["gain_ms"])
            if not isclose(arms["boot0"]["gain_ms"],arms["moved"]["gain_ms"],abs_tol=1e-9):
                raise ValueError("moved framebuffer not disjoint")
        for p in (*POLICIES,"admit3","exposure39"):
            paired=s["paired"][p]={}
            for variant in ("ordinary","bridge","boot1","wide_rate","wide_exit"):
                arm,ref=(s["plans"][plan][variant] for plan in (p,REFERENCE))
                if (arm["body"] != ref["body"] or arm["head_base_debit_ms"] != ref["head_base_debit_ms"]):
                    raise ValueError("non-common cost needs position-level prices")
                x=differences(vectors[p,variant],vectors[REFERENCE,variant])
                paired[variant]=by_prompt(positions,x)
    return out


def receipt(directory):
    audit=read(directory/"expanded-audit.json")
    wide=directory.parents[2]/"joint/placement/wide"
    ladder={}
    for tag in ("v8","v8-matched-padded","v8-matched-slow","v8-free","q8","q8-free"):
        chosen=read(directory/(tag+"-refine.json"))["selected"]
        ladder[tag]={k:{q:chosen[k][q] for q in ("plan","score","clocks")}
                     for k in ("one_pass","iterated","grid")}
    return dict(unit="ms / decode position, positive gain means faster",
                formula="bare - reissued four ranks - control + cached head gain - lookup + body gain",
                limits="Paired modeled effects. Excludes prefill elapsed and new unpack kernels. "
                       "Wide rate changes body and head only. Dwell fractions are scenarios.",
                ladder=ladder, ordinary_top=audit["winners"]["0"][:6],
                early_top=audit["winners"]["1"][:6], count=len(audit["results"]),
                fill_ties=audit["comparisons"], audit=fixed_comparisons(audit),
                routes=trajectories(directory,audit),
                paired=schedule(directory,audit,wide))


def metrics(summary):
    row=summary["paired"]["resident1/P0"]
    z=dict(positions=summary["routes"]["native_matched"]["positions"],
           plans=summary["count"],v8_base_ms=row["bare_ms"])
    for precision in ("v8","q8"):
        for stage,record in summary["ladder"][precision].items():
            z[f"{precision}_{stage}_ms"]=record["score"]
    for name in PLANS:
        for metric in ("fills","hits","zero_evictions","evictions","zero_at_reset"):
            z[f"{name}_{metric}"]=summary["audit"][name]["totals"][metric]
        for m in MIRRORS:
            clock=summary["paired"]["resident1/"+m]
            for k,r in clock["plans"][name].items():
                z[f"{name}_{m}_{k}_gain_ms"]=r["gain_ms"]
                if name=="exposure8":
                    z[f"{name}_{m}_{k}_paired_ms"]=r["same_clock_ms"]
                    z[f"{name}_{m}_{k}_cold_ms"]=r["same_clock_cold_ms"]
            if name in POLICIES:
                pair=clock["paired"][name]["bridge"]
                z[f"{name}_{m}_vs_layer_ms"]=pair["mean_ms"]
                z[f"{name}_{m}_vs_layer_omit_min_ms"]=min(pair["omit_prompt_ms"].values())
    for tag,r in summary["routes"].items():
        z[tag+"_n"]=r["positions"]
        z[tag+"_exposure8_ms"]=r["cache_ms"]["resident1/0/1"]["exposure8"][0]
    return z


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="search/c128/iterate evidence directory")
    directory=parser.parse_args().directory.resolve()
    result=receipt(directory)
    for name,row in (("decision",result),("tracking-metrics",metrics(result))):
        (directory/(name+".json")).write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.20.5 / .22
