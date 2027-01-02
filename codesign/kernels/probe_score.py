"""Score a kernel probe's console log against its frozen forecast.

python3 -B probe_score.py FORECAST.tsv LOG [LOG ...] [--compare NEW OLD]

Prints each launch's middle time, its miss against the forecast, and a verdict line.
--compare pairs jobs whose names start with NEW and OLD and prints OLD less NEW,
with a 95% range. The forecast needs columns job, event_us, bytes, transfers and
forecast_idle_us. Ends with exit code 1 if a log is incomplete or a word is wrong.
"""
from __future__ import annotations

import argparse
import collections
import csv
import random
import statistics
import sys

TICKS_PER_US = 46.875


def read(path):
    """Times by (job, bus arm, pass), and the log's end marker; repeated lines count once."""
    times, wrong, end = collections.defaultdict(list), 0, None
    with open(path, errors="replace") as file:
        lines = dict.fromkeys(line.strip() for line in file if "RSPCONT," in line)
    for line in lines:
        kind, *fields = line.split("RSPCONT,")[1].split(",")
        row = dict(field.split("=", 1) for field in fields if "=" in field)
        if kind == "ROW":
            times[row["job"], int(row["arm"]), int(row["pass"])].append(int(row["ticks"]) / TICKS_PER_US)
            wrong += int(row["errors"]) + int(row["dropped"])
        elif kind == "END":
            end = row
    clean = end is not None and not wrong and [end[k] for k in ("bad", "clean", "dropped", "invalid")] == ["0", "1", "0", "0"]
    return times, clean, end


def saving(old, new, draws=2000):
    """Middle of old less middle of new, with the 95% range of resampled repeats."""
    pick = random.Random(0)
    spread = sorted(statistics.median(pick.choices(old, k=len(old))) - statistics.median(pick.choices(new, k=len(new)))
                    for _ in range(draws))
    return statistics.median(old) - statistics.median(new), spread[draws // 40], spread[-draws // 40]


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("forecast")
    ask.add_argument("logs", nargs="+")
    ask.add_argument("--compare", nargs=2, metavar=("NEW", "OLD"))
    args = ask.parse_args()
    with open(args.forecast) as file:
        forecast = {row["job"].replace(" ", "-"): row for row in csv.DictReader(file, delimiter="\t")}
    good = True
    for log in args.logs:
        times, clean, end = read(log)
        good &= clean
        print(f"{log}: {'complete, every word right' if clean else 'NOT CLEAN'}; end marker {end}")
        print(f"{'launch':30} {'emulator':>9} {'forecast':>9} {'console':>9} {'miss %':>7} {'other bank %':>12} {'same bank %':>11}")
        misses = []
        for job in dict.fromkeys(key[0] for key in times):
            row, middle = forecast[job], statistics.median(times[job, 0, 0])
            miss = 100 * (middle / float(row["forecast_idle_us"]) - 1)
            misses.append((abs(miss), job))
            busy = [f"{100 * (statistics.median(times[job, arm, 1]) / middle - 1):+.2f}" if times.get((job, arm, 1)) else "-" for arm in (1, 2)]
            print(f"{job:30} {float(row['event_us']):9.2f} {float(row['forecast_idle_us']):9.2f} {middle:9.2f} {miss:+7.2f} {busy[0]:>12} {busy[1]:>11}")
        if misses:
            print("largest miss: %.2f%%, %s" % max(misses))
        if args.compare:
            new, old = args.compare
            for job in dict.fromkeys(key[0] for key in times if key[0].startswith(new)):
                other = old + job[len(new):]
                if (other, 0, 0) in times:
                    print(f"{old} less {job}, us:", "; ".join("%s %+.2f (%.2f to %.2f)" % (name, *saving(times[other, arm, turn], times[job, arm, turn]))
                          for name, arm, turn in (("idle", 0, 0), ("other bank", 1, 1), ("same bank", 2, 1)) if times.get((job, arm, turn))))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
