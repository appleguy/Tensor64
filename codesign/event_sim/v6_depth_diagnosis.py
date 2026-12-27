"""Split host, release and carry residuals in the matched v6 depth fixture.

Use the frozen arm and the prior rank guest for independent sensitivity.
The observed read and publication clocks are conditional diagnostics only.
All counts are relative to the first demand issue, including the guest lead-in.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, median

from . import v6_handoff_decisions as diag
from .v6_depth_score import ORDER
from .v6_prefix_depth import simulate
from .v6_prefix_score import BREAKDOWN, difference, measured
from .v6_rank_handoff import read
from .v6_schedule import BANDS, BUNDLE, IDLE_COUNT, SECTOR, profiles
from .v6_sector_service import by_sector


def clocks(arm, service):
    """Adapt the saved depth events to the shared handoff ledger."""
    events, pi, posts, descriptors = [], [], [], []
    for e in arm["events"]:
        kind = e["kind"]
        row = dict(e, start=e["lo"], end=e["hi"])
        if kind == "head":
            row["after"] -= 8
        elif kind == "pi":
            row["carried"] = e["carry"]
            row["issued"] = e["lo"] - service.launch * e["carry"]
            pi.append(row)
            row = dict(row, required=e["required"]-8)
        elif kind == "post":
            posts.append(row)
        elif kind == "sd":
            descriptors.append(dict(row, job=len(descriptors)+8))
        events.append(row)
    raw = diag.endpoints(service, descriptors, posts)
    if any(diag.visibility(raw[d["job"]+1]) != d["visible"] for d in descriptors):
        raise ValueError("frozen service clock changed")
    return events, pi, posts, descriptors, raw


def verdict(poll, visible, observed):
    if visible > poll["hi"]:
        return "earlier" if observed else "match"
    if visible <= poll["lo"]:
        return "match" if observed else "later"
    return "uncertain"


def release_clocks(polls, desc, terms):
    rows = {}
    for d in desc:
        need = d["job"]+1
        lo, hi = diag.head_bracket(polls, need)
        visible = diag.visibility(terms[need])
        rows[need] = dict(rank=d["rank"], sectors=d["sectors"], model=d["visible"],
                          anchored=visible, bracket=[lo, hi], outside=not lo <= visible <= hi,
                          dat_pct=[diag.threshold(terms[need], t) for t in (lo, hi)])
    return rows


def carry_checks(rows, physical, frozen, ledgers, clocks):
    """Only a prior read, possibly retained, can justify launching the next PI."""
    totals = defaultdict(Counter)
    changed = []
    for i, r in rows.items():
        need = r["required"]
        p = diag.window(frozen, r["forecast_cut"], 8)
        q = diag.window(physical, r["actual_cut"], 8)
        if ((p["head"] >= need) != r["modeled"] or
                (q["head"] >= need) != r["observed"]):
            raise ValueError(f"carry {i} disagrees with completed HEAD")
        if need <= 8:
            continue
        compare = {}
        for k, source in clocks.items():
            visible = source[need]
            compare[k] = verdict(q, visible, r["observed"])
            totals[k][compare[k]] += 1
        if r["modeled"] == r["observed"]:
            continue
        model, actual = ledgers
        delta = difference(diag.segments(actual, q["lo"]), diag.segments(model, p["lo"]))
        if sum(delta.values()) != q["lo"]-p["lo"]:
            raise ValueError("poll shift decomposition")
        changed.append(dict(band=i, need=need, gained=r["observed"], poll=p, observed=q,
                            prior_join=r["prior_join"], retained=q["hi"] < r["prior_join"],
                            model_slack=(p["lo"]+p["hi"])//2-clocks["frozen"][need],
                            slack={k:[q[t]-v[need] for t in ("lo","hi")] for k,v in clocks.items()},
                            verdict=compare, shift=delta, pi=r["exposed"]))
    return changed, totals


def schedule(case):
    """Physical PI spans. Keep issue, LEN timestamp and join distinct."""
    return [dict(band=p["index"], size=p["bytes"], issued=p.get("launch_lo",p["start"]),
                 start=p["start"], joined=p["end"], carried="launch_lo" in p)
            for p in case["transfers"]]


def decisions(transfers, consumers, polls, posts):
    """Clock at each band's dispatch point after the prior consume/join poll.

    An uncaught release may use a previous read. Do not use a subsequent
    idle-poll or the last synchronous piece of the new band as evidence.
    """
    by_band = defaultdict(list)
    for t in transfers:
        by_band[t["band"]].append(t)
    out = {}
    for i, group in by_band.items():
        if i % BANDS == 0:
            ack = 0
        first = group[0]
        if first["carried"]:
            ack += first["size"]//SECTOR
        if i:
            end = max(consumers[i-1], first["joined"] if first["carried"] else 0)
            after = next((p for p in polls if p["lo"] >= end), None)
            before = diag.window(polls, end, 8)
            sent = max(p["first"] + p["jobs"] for p in posts if p["start"] < end)
            if before["head"] < sent:
                if not after or after.get("reason", "model") not in ("consume", "join", "model"):
                    raise ValueError("missing poll after joined boundary")
                before = after
            out[i] = dict(band=i, ack=ack, finished=end, poll=before, first=first)
        for p in group[int(first["carried"]):]:
            ack += p["size"]//SECTOR
        if i % BANDS == BANDS-1 and ack != BUNDLE:
            raise ValueError("incomplete joined ACK")
    return out


def release_detail(case, arm, pi, mpolls, clocks):
    """Compare the physical release and the free model at the SAME band."""
    actual = decisions(schedule(case), [p["end"] for p in case["consumer_spans"]],
                       case["poll_spans"], case["publications"])
    predicted = decisions([dict(band=p["band"], size=p["size"], issued=p["issued"],
                                start=p["lo"], joined=p["joined"], carried=p["carry"]) for p in pi],
                          [e["hi"] for e in arm["events"] if e["kind"] == "consume"], mpolls,
                          [dict(p, start=p["lo"]) for p in arm["posts"]])
    answer = []
    for rank, j in enumerate((1,3,5)):
        ob = case["publications"][j]
        free = arm["posts"][j]
        need = 8 + sum(10-d for d in arm["depths"][:rank]) + min(8,10-arm["depths"][rank])
        i = ob["band"]
        seen, old = actual[i], predicted[i]
        raw = predicted[free["band"]]
        if raw["poll"]["head"] != free["head"] or raw["ack"] != free["ack"]:
            raise ValueError("wrong frozen release boundary")
        if (seen["ack"] != ob["ack_sectors"] or seen["ack"] < 1424 or
                seen["poll"]["head"] != ob["head"] or seen["poll"]["hi"] > ob["start"] or
                seen["poll"]["head"] < need or seen["finished"] > ob["start"]):
            raise ValueError(f"unexplained publication {case['case']} at {i}: {seen}, {ob}")
        if any(v["ack"] >= 1424 and v["poll"]["head"] >= need for k,v in actual.items()
               if rank*BANDS < k < i):
            raise ValueError("missed earlier observed permission")
        times = {k:t[need] for k,t in clocks.items()}
        answer.append(dict(rank=rank, need=need, physical=seen, model_same_band=old,
                           free_band=free["band"], free_head=free["head"], free_ack=free["ack"],
                           free_post=free["hi"], actual_post=ob["end"], shift=ob["end"]-free["hi"],
                           old_margin=old["poll"]["hi"]-times["frozen"],
                           poll_shift=seen["poll"]["lo"]-old["poll"]["lo"],
                           slack={k:[seen["poll"][t]-at for t in ("lo","hi")] for k,at in times.items()}))
    return answer

def waits(case):
    """Count requested idle quanta at the next uncached PI, plus the gap to it."""
    result = defaultdict(list)
    transfers = schedule(case)
    for p in case["poll_spans"]:
        if p["reason"] == "idle":
            target = next(t for t in transfers if t["issued"] >= p["hi"])
            if target["carried"]:
                raise ValueError("idle wait before a carry")
            result[target["band"]].append(p)
    return {i:dict(n=len(ps), first=ps[0]["lo"], last=ps[-1]["hi"], head=ps[-1]["head"])
            for i, ps in result.items()}


def exposed(case):
    rows = {}
    for p in schedule(case):
        i = p["band"]
        ledger = []
        ticks = diag.charge(ledger, i, p["carried"], p["issued"], p["joined"],
                            {i-1: (case["consumer_spans"][i-1]["start"], case["consumer_spans"][i-1]["end"])})
        row = rows.setdefault(i, dict(carried=p["carried"], ticks=0, bytes=p["size"]))
        row["ticks"] += ticks
    if sum(r["ticks"] for r in rows.values()) != case["exposed_pi_count"]:
        raise ValueError("exposed residual")
    return rows


def host_prior(guest, service):
    """Independent rank/hit transfer. Use means over donor transfer classes.

    Lump the off-ledger host cost into one delay per consumed band. This is
    a phase sensitivity, not an assertion about the location of those cycles.
    No observed wait count or decision from the target enters the free run.
    """
    ts = [t for t in guest["transfers"] if "nested_band" in t]
    spans = guest["consumer_spans"]
    launch = round(mean(spans[t["nested_band"]]["start"] - t["launch_lo"] for t in ts))
    join = round(mean(t["end"] - spans[t["nested_band"]]["end"] for t in ts))
    idle = sum(p["reason"] == "idle" for p in guest["poll_spans"])
    outside = round((guest["unmarked_count"] - idle*IDLE_COUNT) / len(spans))
    ordinary = replace(service, consumer=tuple(p["count"] for p in spans),
                       gates=tuple(g["count"] for g in guest["gate_spans"]),
                       poll=round(guest["observe_count"]/len(guest["poll_spans"])),
                       post=tuple(p["count"] for p in guest["publications"]))
    carried = replace(ordinary, launch=launch, join=join)
    phase = replace(carried, consumer=tuple(t+outside for t in carried.consumer))
    return dict(base=service, guest=ordinary, joins=carried, phase=phase), dict(
        case=guest["case"], issue_to_consume=launch, consume_to_join=join, outside_per_band=outside,
        poll=ordinary.poll, original_issue=service.launch, original_join=service.join)


def free_runs(services, arm, case):
    result = {}
    depths = tuple(arm["depths"])
    services = dict(services, sector=by_sector(services["base"], depths),
                    sector_phase=by_sector(services["phase"], depths))
    for name, service in services.items():
        trial = simulate(service, depths)
        if name == "base" and (trial["ticks"] != arm["ticks"] or trial["launches"] != arm["launches"]):
            raise ValueError("default replay changed")
        result[name] = dict(wall=trial["ticks"], error=trial["ticks"]-case["total_count"],
                            posts=[p[4] for p in trial["posts"]], carry=len(trial["launches"]),
                            wrong=sorted(set(trial["launches"]) ^ set(case["launch_ids"])),
                            idle=trial["totals"].get("idle",0)//IDLE_COUNT)
    return result


def diagnose(case, arm, services, score):
    service = services["base"]
    events, pi, posts, desc, original = clocks(arm, service)
    model, actual, polls, checks, errors, envelope = diag.ledgers(case, dict(pi=pi), service, events)
    prior = diag.segments(model, arm["ticks"])
    observed = diag.segments(actual, case["total_count"])
    if any(measured(case)[k] != observed[k] for k in BREAKDOWN):
        raise ValueError("physical wall ledger")
    anchored = diag.endpoints(service, desc, case["publications"])
    shifted = by_sector(service, tuple(arm["depths"]))
    alternate = []
    for d in desc:
        r = d["rank"]
        offset = d["job"] - 8 - sum(10-depth for depth in arm["depths"][:r])
        alternate.append(dict(d, end=d["start"]+shifted.dat[10*r+offset]))
    sector = diag.endpoints(shifted, alternate, case["publications"])
    times = {k:{i:diag.visibility(v) for i,v in t.items()} for k,t in (
        ("frozen",original), ("anchored",anchored), ("sector",sector))}
    changes, totals = carry_checks(checks, case["poll_spans"], polls, (model, actual), times)
    if [r["band"] for r in changes] != sorted(score["gained"]+score["lost"]):
        raise ValueError("mismatched carry changes")
    releases = release_detail(case, arm, pi, polls, times)
    visibility = release_clocks(case["poll_spans"], desc, anchored)
    free = free_runs(services, arm, case)
    if free["sector"]["wall"] != score["sector"]:
        raise ValueError("sector forecast changed")
    delay = waits(case)
    return dict(case=case["case"], profile=service.name, changes=changes, matches=totals,
                releases=releases, visibility=visibility, clocks=times, free=free,
                measured=observed, model=prior, error=difference(observed,prior),
                pi_error=errors, retained=envelope, waits=delay,
                unmarked_net=observed["outside"]-IDLE_COUNT*sum(w["n"] for w in delay.values()))


def matched(a, b, da, db):
    """A3B2 minus A2B3. Positive saves with B's third page."""
    x, y = exposed(a), exposed(b)
    amounts = Counter()
    parts = []
    for i, left in x.items():
        right = y[i]
        if left["bytes"] != right["bytes"]:
            raise ValueError("different PI cuts")
        delta = left["ticks"]-right["ticks"]
        if left["carried"] != right["carried"]:
            tag = "only32" if left["carried"] else "only23"
            parts.append(dict(band=i, group=tag, size=left["bytes"], delta=delta))
        else:
            tag = "both" if left["carried"] else "neither"
        amounts[tag] += delta
    actual = difference(da["measured"],db["measured"])
    frozen = difference(da["model"],db["model"])
    if sum(amounts.values()) != actual["pi_exposed"]:
        raise ValueError("exposure mismatch")
    idle = {i:da["waits"].get(i,{}).get("n",0)-db["waits"].get(i,{}).get("n",0)
            for i in sorted(set(da["waits"]) | set(db["waits"]))}
    return dict(first=a["case"], second=b["case"], observed=actual, frozen=frozen,
                pi_groups=amounts, changed=parts, idle=idle, nominal_idle=sum(idle.values())*IDLE_COUNT,
                unmarked_net=da["unmarked_net"]-db["unmarked_net"],
                post_delta=[x["end"]-y["end"] for x,y in zip(a["publications"], b["publications"])],
                milestones={k:a[k]-b[k] for k in ("early_count","total_count","combined_count",
                            "a_end","b_end","c_end","d_last_head")})


def study(root):
    base = root/"console-cycle-20261227"
    d = base/"search/depth"
    capture = read(d/"bench/measured/comparison.json")
    freeze = read(d/"freeze.json")
    score = read(d/"bench/measured/score.json")
    donors = profiles(read(root/"chain-resident-watch-measured/comparison.json"),
                      read(root/"chain-resident-measured/comparison.json"))
    prior = read(base/"v6/rank/measured/comparison.json")
    if capture["mode"] != "image_c" or not capture["timing_usable"]:
        raise ValueError("expected accepted physical cases")
    cases = capture["cases"]
    rows, host = [], {}
    for j, donor in enumerate(donors):
        guest = prior["cases"][4+j]
        if guest["arm"] != "hit":
            raise ValueError("wrong rank prior")
        services, host[donor.name] = host_prior(guest, donor)
        for i, key in enumerate((ORDER if not j else ORDER[::-1]), start=6*j):
            obs = score["rows"][key][j]
            if cases[i]["case"] != obs["case"]:
                raise ValueError("case mismatch")
            rows.append(diagnose(cases[i],freeze["profiles"][donor.name]["arms"][key],services,obs))
    pairs = [matched(cases[i], cases[j], rows[i], rows[j]) for i,j in ((1,5),(10,6))]
    metrics = dict(cases=len(rows), changes=sum(len(r["changes"]) for r in rows))
    metrics["outside_head_bracket"] = sum(v["outside"] for r in rows for v in r["visibility"].values())
    metrics["observed_equal_five"] = mean(p["milestones"]["total_count"] for p in pairs)
    for k in rows[0]["matches"]:
        total = sum((Counter(r["matches"][k]) for r in rows),Counter())
        metrics.update({k+"_"+name:n for name,n in total.items()})
        metrics[k+"_changes_explained"] = sum(c["verdict"][k] == "match"
                                             for r in rows for c in r["changes"])
    for k in rows[0]["free"]:
        metrics[k+"_wrong"] = sum(len(r["free"][k]["wrong"]) for r in rows)
        metrics[k+"_mae"] = mean(abs(r["free"][k]["error"]) for r in rows)
        metrics[k+"_prefix_errors"] = sum(r["free"][k]["posts"][1+2*i] != p["physical"]["band"]
                                        for r in rows for i,p in enumerate(r["releases"]))
        metrics[k+"_equal_five"] = mean(rows[i]["free"][k]["wall"]-rows[j]["free"][k]["wall"]
                                       for i,j in ((1,5),(10,6)))
    return dict(metrics=metrics, rows=rows, equal_five=pairs, host_prior=host)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(study(parser.parse_args().root),separators=(",",":")))

# Author · tensor64-sim · Codex GPT-6.3 Astra Extra High · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.11.7.4
