"""Reduce a V6GP or V6OP capture without treating late observations as wire time."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_receipt import validate as split
from output.check_receipt import validate as output

UNKNOWN = [
    "exact DMA busy edges between samples, including post-to-LEN latency",
    "CPU, RSP, SP DMA and RDRAM arbitration within consumer work",
    "unobserved slot bookkeeping, cache refills and interrupt effects",
]


def records(lines, prefix):
    for line in lines:
        if line.startswith(prefix):
            yield {k: int(v, 0) for k, v in (p.split("=", 1) for p in line.strip().split(",")[2:])}


def split_detail(lines, cases):
    stamps = list(records(lines, "V6GP,STAMP,"))
    pi = list(records(lines, "V6GP,PI,"))
    for c, s, p in zip(cases, stamps, pi, strict=True):
        a, b = ("low", "high") if c["arm"] == "g" else ("high", "low")
        cut = c["arm"] == "g" or c["hit"]
        first = (s["probe_lo"]-p[a+"_len"]) & 0xffffffff if p["probe"] & 1 else 0
        last = ((s["work_end"]-p[(b if cut else a)+"_len"]) & 0xffffffff
                if p["terminal"] & 1 else 0)
        busy = {a: first if cut else max(first, last), b: last if cut else 0}
        c["pi_after_len"] = {k: [busy[k], c[k+"_observed"]] for k in (a, b)}
        if any(low > high for low, high in c["pi_after_len"].values()):
            raise ValueError("invalid split observation")
        if sum(c[k] for k in ("front", "work", "seam", "tail")) != c["total"]:
            raise ValueError("split wall does not close")
    return dict(bytes=26880, issues=2, cases=cases)


def output_detail(lines, cases):
    diagnostics = []
    for c in cases[8:]:
        i = c["id"]
        pi = c["pi"][24:]
        start, end = c["phases"]["o"], c["total"]
        joined = [p["band"]-20 for p in pi if p["clear"] <= start]
        posted = [p["band"]-20 for p in pi if p["len"] <= start < p["clear"]]
        bands = list(records(lines, f"V6OP,O,id={i},"))
        work = sum((b["hi"]-b["lo"]) & 0xffffffff for b in bands)
        paid_hit = sum(p["paid_hit"] for p in c["probes"])
        paid_busy = sum(p["paid_busy"] for p in c["probes"])
        # Clip to the actual timed O window. Successful checkpoints inside
        # work already charge join/clear and the next issue in paid_hit.
        def clip(lo, hi):
            return max(0, min(end, hi)-max(start, lo))

        intervals = []
        for p in pi:
            inside = any(c["retired"][b+20]-((row["hi"]-row["lo"]) & 0xffffffff)
                         <= p["join"] <= c["retired"][b+20] for b, row in enumerate(bands))
            intervals.append(dict(
                band=p["band"]-20, slot=p["slot"], inside=inside,
                busy_floor=clip(p["len"], p["join"]) if p["busy"] else 0,
                observed=clip(p["len"], p["idle"]), join_poll=clip(p["join"], p["idle"])))
        polling = sum(p["join_poll"] for p in intervals if not p["inside"])
        wall = dict(consumer_mixed=work-paid_hit-paid_busy, hit_with_dispatch=paid_hit,
                    busy_checks=paid_busy, boundary_join_poll=polling,
                    other_boundary=c["o_wall"]-work-polling)
        if min(wall.values()) < 0 or sum(wall.values()) != c["o_wall"]:
            raise ValueError("output wall does not close")
        diagnostics.append(dict(
            id=i, arm=c["arm"], joined_at_entry=joined, pending_at_entry=posted,
            model_prefix=joined == [1, 2, 3] and not posted,
            checks=sum(p["checked"].bit_count() for p in c["probes"]),
            advances=sum(p["hit"].bit_count() for p in c["probes"]),
            o_wall=c["o_wall"], exclusive=wall,
            pi_after_len=[sum(p[k] for p in intervals) for k in ("busy_floor", "observed")],
            pi=intervals))
    lean = [{k: c[k] for k in ("id", "arm", "total", "qkv", "after_qkv", "o_wall")}
            for c in cases[:8]]
    return dict(timed_bytes=923904, timed_issues=37, o1_to_o11_bytes=312576,
                o1_to_o11_issues=13, lean=lean, diagnostics=diagnostics)


def analyze(lines, physical=True):
    if any(line.startswith("V6GP,") for line in lines):
        data = split(lines, physical=physical)
        pairs = data["grouped_minus_control"]
        details = split_detail(lines, data["cases"])
    else:
        data = output(lines, physical=physical)
        pairs = data["output_minus_control"]
        details = output_detail(lines, data["cases"])
    return dict(origin="physical" if physical else "ares-functional-only", units="Count",
                candidate_minus_control=pairs,
                paired_median={k: median(pair[k] for pair in pairs) for k in pairs[0]},
                unknown=UNKNOWN, **details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--ares", action="store_true")
    args = cli.parse_args()
    print(json.dumps(analyze(args.receipt.read_text().splitlines(), not args.ares), indent=2))
