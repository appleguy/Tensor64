"""Separate SC64 submissions, firmware CMD18 runs and PI cuts on native b18.

Reference: SummerCart64 v2.20.2 sw/controller/src/sd.c lines 36 and 532-561.
These are successful-path counts only. No bus rate is assigned to merged requests.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from .v8_native_buffers import PAGE, SECTOR, STEPS, chains, projection_runs
from .v8_sd_profile import observations

DAT_LIMIT = 256
POLICIES = ("maximal", "wire", "no_extra_pi")


def partition(chain, pages, policy):
    """Return boundaries of contiguous reads, without changing callback order.

    Maximal reproduces .349. Wire minimizes CMD18 count, then extra PI pieces,
    then console read requests. No-extra-PI forbids splitting a callback.
    """
    if pages < 1 or policy not in POLICIES:
        raise ValueError("unsupported grouping")
    for i, c in enumerate(chain):
        if not 0 < c.sectors <= PAGE or (i and chain[i-1].sector+chain[i-1].sectors != c.sector):
            raise ValueError("invalid or noncontiguous native callback")
    n = len(chain)
    best = [(0, 0, 0)]*(n+1)
    end = [0]*n
    for i in range(n-1, -1, -1):
        size = seams = 0
        for j in range(i, n):
            width = chain[j].sectors
            if size+width > PAGE*pages:
                break
            seams += int(size % PAGE + width > PAGE)
            if policy == "no_extra_pi" and seams:
                break
            size += width
            wire, cuts, console = best[j+1]
            cost = (wire+(size+DAT_LIMIT-1)//DAT_LIMIT, cuts+seams, console+1)
            if policy == "maximal" or not end[i] or cost <= best[i]:
                best[i] = cost
                end[i] = j+1
    at = 0
    while at < n:
        yield chain[at:end[at]]
        at = end[at]


def bill(chain, pages, policy):
    out = Counter()
    for group in partition(chain, pages, policy):
        sectors = sum(c.sectors for c in group)
        runs = (sectors+DAT_LIMIT-1)//DAT_LIMIT
        out["sc_reads"] += 1
        out["cmd18"] += runs
        out["cmd12"] += runs
        out["multi_run"] += int(runs > 1)
        out["extra_pi"] += 0
        out["payload_sectors"] += sectors
        out["before_first_ready_sectors"] += sectors-group[0].sectors
        out["front_loaded_groups"] += int(len(group) > 1)
        offset = 0
        for c in group:
            out["native_callbacks"] += 1
            out["extra_pi"] += int(offset % PAGE+c.sectors > PAGE)
            offset += c.sectors
    return out


def price(census, physical, tape, routes, scalar, reference):
    parts, _ = projection_runs(census, observations(physical), tape, routes, scalar)
    result, metrics = {}, {}
    for pages in (1, 2, 4, 8, 16):
        for policy in POLICIES:
            key = f"{128*pages}KiB_{policy}"
            groups = {}
            for step in STEPS:
                charges = Counter()
                for ch in chains(parts[step], "within"):
                    charges.update(bill(ch, pages, policy))
                groups[step] = dict(charges)
            total = sum((Counter(x) for x in groups.values()), Counter())
            total["extra_pi"] += 0
            prior = reference["wider"][str(pages)]
            if (total["payload_sectors"] != prior["sectors"]
                    or total["native_callbacks"] != prior["callbacks"]
                    or policy == "maximal" and (total["sc_reads"] != prior["sd_commands"]
                    or total["native_callbacks"]+total["extra_pi"] != prior["pi_pieces"])):
                raise ValueError("the archived two-slot geometry changed")
            total["two_slots_b"] = 2*pages*SECTOR*PAGE
            total["cmd18_saved"] = total["native_callbacks"]-total["cmd18"]
            total["sc_reads_saved"] = total["native_callbacks"]-total["sc_reads"]
            total["pi_pieces"] = total["native_callbacks"]+total["extra_pi"]
            total["pi_b"] = total["sd_b"] = SECTOR*total["payload_sectors"]
            result[key] = dict(total=total, phases=groups)
            for metric in ("cmd18", "sc_reads", "pi_pieces", "before_first_ready_sectors"):
                metrics[key+"_"+metric] = total[metric]
    return dict(evidence="SIM-UNVALIDATED", task="trial-dlq.12.45.24.360",
                scope="projection traffic only, unchanged native bands, two independent slots",
                firmware="v2.20.2", limit=DAT_LIMIT, results=result, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("census", "physical", "tape", "routes", "scalar", "reference"):
        parser.add_argument(k, type=Path)
    args = vars(parser.parse_args())
    result = price(*(p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
                     for k, p in args.items()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.360
