"""Select a diagnostic layer-zero schedule from the fitted v6 react8 replay."""
from collections import Counter
import json
from pathlib import Path
import sys
from .sc64_tail.window_score import DEADLINE
from .v6_prefetch import resolve
from .v6_prefetch_table import LOOKUP, MATCH, PATCH, SAVE
from .v6_schedule import MS, PAGE, PI_PAGE_BYTES, replay
from .v6_search_adapter import load
from .v6_window import DEPTH

SCRATCH = 0x02000000
OFFSETS = dict(zip("ABCDEF",range(4896,19584,2448)))
RANKS = "ABAB"
LABELS = {15:"A", 4:"B", 5:"C", 7:"D", 9:"F"}


def examples(model, plans):
    rows = []
    for record in plans["folds"]:
        held = record["hold"]
        data = record["data"]["full_usb"]
        trial = data["react8"]
        pins = tuple(trial["pins"])
        if (pins != tuple(data["fixed8"]["pins"]) or trial["plan"]["counts"][0] != 8
                or any(trial["runs"][name]["issues"] != {"8": 12*trial["runs"][name]["steps"]}
                       for name in model.services)):
            raise ValueError("expected fixed8 layer zero")
        static = {k for k in range(24) if pins[0] >> k & 1}
        method = trial["plan"]["methods"][0]
        for step in model.fold(held,pins)["steps"]:
            layer = step["layers"][0]
            slate = [divmod(v,2) for v in layer["slates"][method][:8]]
            group = layer["keys"]
            code, mask = resolve(slate, static, group)
            matches = [i for i in range(8) if mask >> i & 1]
            rows.append(dict(fold=held, step=step["index"], token=step["input_id"],
                             pins=sorted(static), method=method, code=code, mask=mask,
                             lookup=step["lookup"][method], extra=layer["extra"][method],
                             slate=slate, keys=group, matches=matches,
                             resident=[k for k in group if k in static]))
    return rows


def landing(selected, capture):
    # Bench labels A and B at ranks 2 and 3 do not confer additional hits.
    pages = []
    for slot, (key,page) in enumerate(selected["slate"]):
        label = LABELS[key]
        sector = OFFSETS[label]+page*PAGE
        pages.append(dict(slot=slot, key=key, page=page, label=label+str(page),
                          file_sector=sector, lba=capture["file_lba"]+sector,
                          cart=0x03700000+slot*PI_PAGE_BYTES, sectors=PAGE,
                          hit=slot in selected["matches"]))
    return pages


def demand(service, pages, n, use, file_lba, *, scratch=SCRATCH):
    """Issue after joined HEAD=n. The fixture starts at ring zero."""
    sources = []
    for rank, expert in enumerate(RANKS):
        ready = [p for p in pages if p["hit"] and p["label"][0] == expert]
        if rank < use and [p["page"] for p in ready] != list(range(len(ready))):
            raise ValueError("hot pages must form a contiguous logical prefix")
        hot = tuple(p["cart"] for p in ready)
        sources.append((PAGE*len(hot), hot) if hot and rank < use else (0,0))
    run = replay(service, sources, scratch, detail=True)
    posts, descriptors, pi = [], [], []
    head = sent = n
    for event in run["events"]:
        kind = event["kind"]
        if kind == "post":
            if n+event["first"] != sent or head != n+event["head"]:
                raise ValueError("publication before observed handoff")
            sent += event["jobs"]
            posts.append(dict(event, first=n+event["first"], head=head, tail=sent))
        elif kind == "sd":
            sector = OFFSETS[RANKS[event["rank"]]]+event["sector"]
            descriptors.append(dict(event, job=n+event["job"], file_sector=sector,
                                    lba=file_lba+sector))
        elif kind == "head":
            if not head == event["before"]+n <= event["after"]+n <= sent:
                raise ValueError("illegal ring advance")
            for job in descriptors[head-n:event["after"]]:
                job["read"] = [event["start"],event["end"]]
            head = event["after"]+n
        elif kind == "pi":
            if head != event["head"]+n or head < event["required"]+n:
                raise ValueError("transfer without release")
            pi.append(dict(event, head=head, required=event["required"]+n))
    skipped = sum(sectors // PAGE for sectors, _ in sources)
    if not head == sent == n+40-skipped or len(pi) != 148:
        raise ValueError("incomplete matched demand")
    count = run["count"]
    return dict(count=count, posts=posts, descriptors=descriptors, pi=pi, head=head,
                launches=run["launches"], first_ready=pi[0]["end"],
                first_head=descriptors[0]["read"][1], b_ready=pi[37]["end"],
                b_post=posts[1]["end"])


def study(model, plans, capture, score, matched):
    rows = examples(model, plans)
    selected = next(r for r in rows if (r["fold"],r["step"]) == (4,21))
    pages = landing(selected,capture)
    if (selected["keys"] != (15,4,22,13) or selected["resident"]
            or [p["label"] for p in pages] != "A0 B0 A1 B1 C1 D0 D1 F0".split()
            or selected["matches"] != [0,1,2,3]):
        raise ValueError("benchmark mapping changed")
    counts = Counter(r["code"] for r in rows if not r["resident"])
    duplicates = sum(not r["resident"] and r["code"] == 8 and
                     r["slate"] == selected["slate"] for r in rows)
    metrics = dict(steps=len(rows), unpinned=sum(counts.values()), two_two=counts[8],
                   same_slate=duplicates, first_two_only=counts[2],
                   warm_first_two=sum(r["code"]==2 for r in rows))
    result = dict(selected=selected, pages=pages, metrics=metrics, profiles={},
                  alternatives=[r for r in rows if r["code"] in (2,8) and len(r["resident"])<2],
                  unpinned_codes=counts, hits=Counter(len(r["matches"]) for r in rows))
    held = next(t for t in plans["folds"] if t["hold"] == selected["fold"])
    react = held["data"]["full_usb"]["react8"]
    fold = model.fold(selected["fold"],tuple(react["pins"]))
    for j,(name,s) in enumerate(model.services.items()):
        fees = model.costs(name)
        # The measured-route nominal policy never throttled in this fold.
        historical = model.replay(fold,react["plan"],name)["layers"][selected["step"]-1][0]
        if historical["code"] != selected["code"] or historical["mask"] != selected["mask"]:
            raise ValueError("fitted step has different useful pages")
        first = fees["windows"][0][8]
        observed = [c for c in score["cases"] if c["case"].startswith("r8_")][j]
        if first["ready"] != 8 or first["polls"] != 1:
            raise ValueError("expected one successful HEAD")
        costs = dict(probe=selected["lookup"]-SAVE, choose=LOOKUP+selected["extra"],
                     patch=PATCH*8, remap=model.remap*8, match=MATCH*4,
                     maintain=SAVE, adapt=128)
        if sum(costs.values()) != selected["lookup"]+selected["extra"]+fees["host"]["table128"][8]+128:
            raise ValueError("host accounting differs")
        profile = result["profiles"][name] = dict(host=costs, prefetch=first, history=historical,
                history_phase=historical["first"]%DEPTH,
                coupled_head=[first["first"],first["first"]+s.poll],
                measured_proxy=observed["case"], stage=observed["stage"], post=observed["post"],
                fixed_head=[DEADLINE, DEADLINE+s.poll], arms={})
        base = fees["body"][0][0]
        for label,n,use in (("cold",0,0), ("miss",8,0), ("a_only",8,1), ("hit",8,2)):
            run = demand(s, pages, n, use, capture["file_lba"])
            if run["count"]["wall"] != fees["prefix"][(0,2,8)[use]]:
                raise ValueError("page placement changed the price")
            # Keep actual .9 staging separate from the adapter's ten-job proxy.
            # Switch is legal after successful HEAD. No stop/reopen cost is assumed.
            host = sum(costs.values()) if n else 0
            elapsed = fees["body"][0][n]+host+run["count"]["wall"]
            fixed = DEADLINE+run["count"]["wall"]
            if n:
                fixed += observed["stage"]+observed["post"]+s.poll
            run.update(integrated=elapsed, fixture=fixed,
                       demand_start_from_tail=base+(s.poll+costs["match"]+costs["remap"] if n else 0),
                       useful=2*use*PI_PAGE_BYTES, wasted=(n-2*use)*PI_PAGE_BYTES)
            profile["arms"][label] = run
            control = profile["arms"]["cold"]
            for field in ("integrated","fixture"):
                run[field+"_gain_ms"] = (control[field]-run[field])*MS
            for k,v in dict(wall=run["count"]["wall"], carry=run["count"]["carries"],
                            b_post=run["b_post"], gain_ms=run["integrated_gain_ms"],
                            fixture_gain_ms=run["fixture_gain_ms"]).items():
                metrics[f"{name}_{label}_{k}"] = v
        cold = profile["arms"]["cold"]["count"]["wall"]
        profile["cold_residual"] = matched["cases"][3*j]["total_count"]-cold
        profile["menu_gain_ms"] = {}
        for code in counts:
            savings = [(cold-fees["prefix"][code]-r["lookup"]-r["extra"]-128
                        -fees["host"][r["method"]][8]-first["post"]-s.poll)*MS
                       for r in rows if not r["resident"] and r["code"]==code]
            profile["menu_gain_ms"][code] = sum(savings)/len(savings)
    return result


def main():
    root = Path(sys.argv[1])
    base = root/"console-cycle-20261227"
    plans = json.loads((base/"search/baseline/full.json").read_text())
    score = json.loads((base/"v6/early-window/measured/score.json").read_text())
    model = load(sys.stdin, root, media=score["media"]["r"])
    capture = json.loads((base/"v6/early-window/measured/comparison.json").read_text())
    matched = json.loads((base/"v6/prefix-measured/comparison.json").read_text())
    print(json.dumps(study(model,plans,capture,score,matched)))


if __name__ == "__main__":
    main()
