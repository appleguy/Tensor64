"""Score mixed Image C Verilator logs for the SD/PI row policy study."""
import argparse
import json
from pathlib import Path
import re

FIELDS = ("cart", "park", "group32", "elapsed_edges", "activate", "pi_activate",
          "sd_activate", "precharge_all", "precharge_one", "refresh", "reads",
          "writes", "visits", "writes_under_pi", "rx_peak_bytes", "stopped_clocks",
          "pi_min_words")
SECTORS = (102, *([256] * 8), 230, 68) * 3
WRITE_WORDS = 256 * sum(SECTORS)


def one(lines, name):
    marker = name + ","
    row, = [line for line in lines if line.startswith(marker)]
    return tuple(map(int, row.split(",")[1:]))


def parse(log, pause, placement, policy):
    """A failed PI assertion is diagnostic only and cannot earn timing credit."""
    lines = log.splitlines()
    meta = dict(gap_ns=pause, placement=placement, policy=policy)
    bad = [s for s in lines if "%Fatal:" in s and "incorrect AD data" in s]
    if bad and not any(s.startswith("SDTAIL_DONE,") for s in lines):
        return dict(**meta, correct=False, failure=bad[0][bad[0].index("incorrect AD"):])
    if any("MODEL fifo overflow" in s or "%Fatal:" in s for s in lines):
        raise ValueError("incomplete transfer or invalid data")
    stats = dict(zip(FIELDS, one(lines, "ROW_STATS"), strict=True))
    check = one(lines, "SDCHECK")
    done, _ = one(lines, "SDTAIL_DONE")
    simultaneous, origin, post, polls, elapsed = one(lines, "MIX_CASE")
    begin, end, chunks, hits, fallbacks = one(lines, "MIX_DENSE")
    if (check != (1, 1, 33, 0, 64 * 104448 // 2, 0, stats["pi_min_words"], 66, 33, 0, 0x80210021)
            or done != 33 or simultaneous != 1 or chunks != 114 or hits + fallbacks != 50
            or elapsed != stats["elapsed_edges"] + 1 or not post <= begin < end <= elapsed):
        raise ValueError("invalid PI, terminal or memory check")
    expected_base = {"same": 0x00800000, "separate": 0x02000000, "shifted": 0x02000200}[placement]
    if (stats["cart"] != expected_base or stats["park"] != (policy in ("park", "both"))
            or stats["group32"] != (policy in ("wide", "both"))
            or stats["writes"] != WRITE_WORDS or stats["writes_under_pi"] > stats["writes"]
            or stats["visits"] * (16 if stats["group32"] else 8) != WRITE_WORDS
            or stats["activate"] != stats["pi_activate"] + stats["sd_activate"]):
        raise ValueError("experimental treatment or command accounting mismatch")
    jobs = [tuple(map(int, s.split(",")[1:])) for s in lines if s.startswith("SDTAIL,")]
    for i, (job, sectors) in enumerate(zip(jobs, SECTORS, strict=True)):
        if (len(job) != 23 or job[1:5] != (1, 1, i, sectors)
                or job[13] != sectors * 256 or not job[5] < job[12] <= job[20] <= job[21]):
            raise ValueError("invalid per-job delivery or retirement")
    return dict(**meta, **stats, correct=True, case_clocks=elapsed, elapsed_ms=elapsed / 100_000,
                sd_retire_clocks=jobs[-1][21]-origin, post_clocks=post, polls=polls, hits=hits,
                pi_end_clocks=end, max_collector_words=max(j[14] for j in jobs),
                worst_write_to_status=max(j[21]-j[12] for j in jobs))


def study(folder):
    rows = []
    for file in sorted(folder.glob("row_*_*.log")):
        match = re.fullmatch(r"row_(\d+)_(same|separate|shifted)_(stock|park|wide|both)", file.stem)
        if not match:
            continue
        pause, place, policy = match.groups()
        rows.append(parse(file.read_text(), int(pause), place, policy))
    if not rows:
        raise ValueError("no row study logs")
    paired = []
    for gap in sorted({r["gap_ns"] for r in rows}):
        comparisons = {(r["placement"], r["policy"]): r for r in rows
                       if r["correct"] and r["gap_ns"] == gap}
        key = ("separate", "stock")
        if key not in comparisons:
            continue
        base = comparisons[key]
        for (placement, policy), row in comparisons.items():
            if (placement, policy) == key:
                continue
            paired.append(dict(gap_ns=gap, placement=placement, policy=policy,
                               delta_clocks=row["case_clocks"]-base["case_clocks"],
                               delta_retire=row["sd_retire_clocks"]-base["sd_retire_clocks"],
                               activations_saved=base["activate"]-row["activate"],
                               fraction_saved=1-row["activate"]/base["activate"]))
    return dict(evidence="RTL simulation, externally paced pins, 64 dense bands and 33 independent jobs",
                clock_hz=100_000_000, baseline="separate stock per gap", rows=rows, contrasts=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--metrics", action="store_true")
    args = p.parse_args()
    data = study(args.folder)
    if args.metrics:
        rows = [r for r in data["rows"] if r["correct"]]
        selected = {r["policy"]: r for r in rows if r["gap_ns"] == 450 and r["placement"] == "separate"}
        data = dict(runs=len(data["rows"]), clean=len(rows), failed=len(data["rows"])-len(rows),
                    max_sd_fifo_bytes=max(r["rx_peak_bytes"] for r in rows),
                    stock_activations=selected["stock"]["activate"],
                    parked_activations=selected["park"]["activate"],
                    saved_activations=selected["stock"]["activate"]-selected["park"]["activate"],
                    max_stopped_clocks=max(r["stopped_clocks"] for r in rows),
                    max_abs_elapsed_delta_clocks=max(abs(r["delta_clocks"]) for r in data["contrasts"]))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
