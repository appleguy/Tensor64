"""Measure range release at fixed addresses. The input is verified sd-range replay.

HEAD timestamps are observations, not media events. Descriptor publication can
move by many milliseconds without removing that interval from consumer time.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from .v6_pi_order_score import MS, detail, identity
from .v6_prefix_score import BREAKDOWN

ORDER = ("g43_0", "r43_1", "g32_2", "r32_3", "g33_4", "r33_5",
         "r33_6", "g33_7", "r32_8", "g32_9", "r43_10", "g43_11")
PREFIX = (1, 3, 5)


def posts(c):
    """Reconstruct contiguous reads in logical order, including high-first holes."""
    transfers = c["transfers"]
    readers = [sorted((x for x in transfers if x["index"] // 28 == r),
                      key=lambda x: (x["index"], x["part"])) for r in range(4)]
    prior = c["job_starts"]
    pages = c["landed_pages"]
    if len(c["publications"]) != 7:
        raise ValueError("expected A and split B, C, D")
    result = []
    for i, p in enumerate(c["publications"]):
        if not i:
            if (p["first"], p["head"], p["ack_sectors"]) != (8, 8, pages[0]*256):
                raise ValueError("wrong initial hot advertisement")
            continue
        r = (i-1)//2
        tail = i % 2 == 0
        need = 2448 if tail else 1424
        full = prior[r+1]
        old = full if tail else min(prior[r]+8, full)
        gate = full if tail else full-4
        if c["case"][0] == "g":
            gate = old
        # Stop at the first unjoined logical interval regardless of issue order.
        ack = last = 0
        for x in readers[r]:
            if x["end"] > p["start"]:
                break
            ack += x["bytes"]
            last = max(last, x["end"])
        if ack//512 != p["ack_sectors"] or ack < 512*need:
            raise ValueError("successor published with missing or incorrect PI acknowledgement")
        seen = max((q["head"] for q in c["poll_spans"] if q["hi"] <= p["start"]), default=8)
        if p["head"] != seen or seen < gate:
            raise ValueError("successor published before observed range HEAD")
        result.append(dict(rank="BCD"[r], tail=tail, band=p["band"], head=seen, gate=gate,
                           shortfall=max(0, old-seen), ack=ack//512, used=need,
                           last_join=last, posted=p["end"], credit=seen-gate))
    return result


def summarize(c, forecast):
    row = detail(c)
    choice = c["handoff"]["choice"]
    if (choice["ranks"] != forecast["ranks"] or choice["code"] != forecast["code"]
            or choice["mask"] != forecast["mask"] or c["landed_pages"] != forecast["depths"]):
        raise ValueError("wrong policy or landing")
    releases = posts(c)
    row.update(releases=releases, terminal=c["handoff"]["timing"]["end_head"],
               peak=max(p["first"]+p["jobs"]-p["head"] for p in c["publications"]),
               errors=dict(wall=c["total_count"]-forecast["wall"],
                           combined=c["combined_count"]-forecast["combined"],
                           carry=c["look_count"]-forecast["carries"],
                           bands=[x["band"]-y["band"] for x, y in
                                  zip(releases,forecast["posts"][1:],strict=True)]))
    return row


def score(measured, forecast):
    if measured["mode"] != "image_c" or not measured["timing_usable"]:
        raise ValueError("expected verified physical timing")
    cases = measured["cases"]
    prices = forecast["cases"]
    if any(tuple(x["case"] for x in group) != ORDER for group in (cases,prices)):
        raise ValueError("expected the mirrored physical range comparison")
    rows = {c["case"]:summarize(c,p) for c,p in zip(cases,prices,strict=True)}
    pairs = []
    for i, j in ((0,1),(2,3),(4,5),(7,6),(9,8),(11,10)):
        if identity(cases[i]) != identity(cases[j]):
            raise ValueError("changed addresses, jobs or arithmetic")
        a,b = rows[ORDER[i]], rows[ORDER[j]]
        delta = {k:x-b["times"][k] for k,x in a["times"].items()}
        if delta["combined"] != delta["early"]+sum(delta[k] for k in BREAKDOWN):
            raise ValueError("overlap accounting discrepancy")
        pred = prices[i]["combined"]-prices[j]["combined"]
        pairs.append(dict(guard=a["case"], test=b["case"], depth=a["case"][1:3],
                          prediction=pred, error=delta["combined"]-pred, delta=delta,
                          saved_ms=delta["combined"]*MS,
                          prefix_advance=[a["post_ends"][k]-b["post_ends"][k] for k in PREFIX],
                          carries_added=sorted(set(b["carried"])-set(a["carried"])),
                          carries_lost=sorted(set(a["carried"])-set(b["carried"]))))
    m = dict(cases=len(rows), pairs=len(pairs), gain_ms=mean(p["saved_ms"] for p in pairs),
             positive=sum(p["saved_ms"]>0 for p in pairs),
             pair_mae=mean(abs(p["error"]) for p in pairs),
             predicted_ms=mean(p["prediction"] for p in pairs)*MS,
             peak=max(r["peak"] for r in rows.values()),
             high_first=sum(len(r["high"]) for r in rows.values()),
             old_guard_short=sum(p["shortfall"]>0 for r in rows.values() for p in r["releases"]),
             missed_prefix_bands=sum(v!=0 for r in rows.values() for v in r["errors"]["bands"][::2]))
    for depth in ("43","32","33"):
        group = [p for p in pairs if p["depth"]==depth]
        m["gain_"+depth+"_ms"] = mean(p["saved_ms"] for p in group)
    for k in (*BREAKDOWN, "early", "wall"):
        m[k+"_ms"] = mean(p["delta"][k] for p in pairs)*MS
    return dict(metrics=m, pairs=pairs, rows=rows,
                scope="Paired Counts, guard minus range. One routed layer fixture, no raw SD timestamps.")


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("leases", type=Path)
    ap.add_argument("--metrics", type=Path)
    args = ap.parse_args()
    result = score(json.loads((args.leases/"bench/measured/comparison.json").read_text()),
                   json.loads((args.leases/"prior/freeze.json").read_text()))
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"], indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
