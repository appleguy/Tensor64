"""Reduce firmware SPI-to-storage windows for the native TinyBrain b18 transfer shapes.

These are controller register sequences on synthetic pins. No FAT, N64
command dispatch, STM32 execution, RDRAM or CPU/cache time is inferred.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from .ledger import check
from .replay_score import records
from .run import read_log

FIRST = 6888736
SIZES = (204, 158, 25)
EXTRA = (2, 5, 8, 13, 14, 20, 38, 143, 157, 203, 205)
SETTINGS = {"base": (10000, 3, 10), "low": (1000, 3, 10), "high": (20000, 3, 10),
            "slow": (5000, 2, 10), "gaps": (10000, 3, 1024)}
FIELDS = ("case offset lba sectors staged error response rx store ack dma dat sync end pi polls "
          "rx_bytes stores accepts seen peak stalls blocks cmds stops").split()


def requests(reps, full):
    """Match the guest's order and label size/error controls separately."""
    for index in range(24):
        rep = (index % 8) // 2
        if rep < reps:
            yield index, SIZES[index // 8], int("dssdsdds"[index % 8] == "s"), rep, 0
    extra = [(1, 0, 0), (1, 1, 0), (256, 1, 0), (16, 0, 1), (16, 0, 0),
             (25, 1, 1), (25, 1, 0)]
    if full:
        extra.extend((n, staged, 0) for n in EXTRA for staged in (0, 1))
    for i, (n, staged, error) in enumerate(extra, 24):
        yield i, n, staged, 0, error


def check_transfer(row, key):
    fields = ("case", "offset", "lba", "sectors", "staged", "error")
    check(tuple(row[f] for f in fields) == key, "wrong card order, destination or block count")
    n = row["sectors"]
    check(row["cmds"] == 2 and row["stops"] == 1 and row["polls"] > 0,
          "missing multiblock command or stop")
    check(row["response"] < row["rx"] <= row["dat"] <= row["sync"] < row["end"] and
          0 < row["store"] <= row["sync"] and 0 < row["ack"] <= row["dma"] <= row["sync"],
          "inconsistent completion")
    check(row["rx_bytes"] == 512*n and row["blocks"] >= n, "missed receive data")
    if row["error"]:
        check(row["seen"] == row["pi"] == 0, "failed transfer exposed to PI")
    else:
        check(row["stores"] == row["accepts"] == row["seen"] == n*256 and row["pi"] > 0,
              "partial readback")
    row["late"] = int(row["store"] > max(row["dat"],row["dma"]))
    row["sync_margin"] = row["sync"]-row["store"]
    row["extra_blocks"] = row["blocks"]-n


def parse(text, settings, reps, full):
    metadata, = records(text, "FW_OK", "lat reps commands stops violations".split())
    selected = records(text, "FW_SETTINGS", ["rate", "gap"])
    if not full and not selected:
        # The initial 24-case bench used fixed rate and gap without metadata.
        selected = [dict(rate=3, gap=10)]
    mode, = selected
    check((metadata["lat"], mode["rate"], mode["gap"]) == settings and
          metadata["reps"] == reps and not metadata["violations"], "wrong controls or SDRAM timing")
    raw = records(text, "FW", FIELDS)
    rows = iter(raw)
    cases = []
    for idx, size, staged, rep, fault in requests(reps, full):
        jobs = []
        step = 256 if staged else 16
        for offset in range(0, size, step):
            job = next(rows)
            check_transfer(job, (idx, offset, FIRST+256*rep+offset, min(size-offset, step), staged, fault))
            jobs.append(job)
        cases.append(dict(case=idx, size=size, staged=staged, fault=fault, rep=rep,
                          ticks=sum(j["end"] for j in jobs), jobs=len(jobs),
                          extra=sum(j["extra_blocks"] for j in jobs), pi=sum(j["pi"] for j in jobs)))
    check(next(rows, None) is None and 2*len(raw)==metadata["commands"]==2*metadata["stops"],
          "unmatched commands")
    by_size = defaultdict(dict)
    for c in cases:
        if c["case"] in range(26,31):
            continue
        by_size[c["size"]].setdefault(c["rep"], {})[c["staged"]] = c
    pairs = {}
    for size, reps_by_id in by_size.items():
        differences = []
        for group in reps_by_id.values():
            direct, staged = group[0], group[1]
            differences.append(dict(rep=direct["rep"], direct=direct["ticks"], staged=staged["ticks"],
                                    saved=direct["ticks"]-staged["ticks"],
                                    pi_delta=staged["pi"]-direct["pi"], removed=direct["jobs"]-1,
                                    fewer_blocks=direct["extra"]-staged["extra"]))
        pairs[size] = {k:mean(d[k] for d in differences)
                       for k in ("direct", "staged", "saved", "pi_delta", "removed", "fewer_blocks")}
        pairs[size]["pairs"] = differences
    valid = [r for r in raw if not r["error"]]
    failed = [r for r in raw if r["error"]]
    main = [r for r in raw if r["case"] < 24]
    metrics = dict(commands=metadata["commands"], transfers=len(raw), successful=len(valid),
                   failed=len(failed), violations=metadata["violations"],
                   main_direct=sum(1-r["staged"] for r in main),
                   main_staged=sum(r["staged"] for r in main),
                   main_pi_bytes=sum(r["seen"]*2 for r in main),
                   main_extra_blocks=sum(r["extra_blocks"] for r in main),
                   full_on_error=sum(r["stores"] == 256*r["sectors"] for r in failed),
                   error_pi=sum(r["seen"] for r in failed),
                   peak_rx=max(r["peak"] for r in valid), stalled=sum(r["stalls"] for r in valid),
                   late=sum(r["late"] for r in valid), min_margin=min(r["sync_margin"] for r in valid),
                   main_saved=sum((1-2*r["staged"])*r["end"] for r in main))
    for n in SIZES:
        metrics[f"saved_{n}"] = pairs[n]["saved"]
    return dict(metrics=metrics, settings={**mode, **metadata}, pairs=pairs, cases=cases, records=raw)


def histogram(row):
    counts = Counter({int(k.split("_")[-1]):v for k,v in row.items() if k.startswith("calls_size_")})
    check(sum(counts.values()) == row["sector_calls"] and
          sum(n*v for n,v in counts.items()) == row["sectors"] and
          sum(((n+15)//16)*v for n,v in counts.items()) == row["sc64_read_pi_pairs"],
          "callback histogram mismatch")
    return counts


def weight(pairs, stages):
    totals = {}
    check(set(pairs) == set(histogram(stages["all"]["all"])), "missing measured length")
    for name, data in stages.items():
        freq = histogram(data["all"])
        result = {key:sum(pairs[n][key]*count for n,count in freq.items())
                  for key in ("direct", "staged", "saved", "removed", "fewer_blocks")}
        result["above_16_saved"] = sum(pairs[n]["saved"]*c for n,c in freq.items() if n>16)
        result["above_16_calls"] = sum(c for n,c in freq.items() if n>16)
        check(result["direct"] - result["staged"] == result["saved"], "stage totals")
        totals[name] = result
    for key, value in totals["all"].items():
        check(value == sum(v[key] for n,v in totals.items() if n!="all"), "phase totals differ")
    return totals


def study(directory, score):
    if not score:
        return parse(read_log(directory/"nominal.log", "FW_OK,"), SETTINGS["base"], 4, False)
    stages = json.loads(score.read_text())["original"]
    variants, metrics = {}, {}
    for label, settings in SETTINGS.items():
        model = parse(read_log(directory/(label+".log"), "FW_OK,"), settings, 1, True)
        model["weighted"] = weight(model["pairs"], stages)
        variants[label] = model
        for key, value in model["weighted"]["all"].items():
            metrics[f"{label}_b18_{key}"] = value
        for key, value in model["metrics"].items():
            metrics[f"{label}_{key}"] = value
    return dict(metrics=metrics, variants=variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    data = study(args.directory, args.score)
    with args.output.open("x") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
    print(json.dumps(data["metrics"]))
