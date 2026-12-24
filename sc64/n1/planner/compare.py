#!/usr/bin/env python3
"""compare.py DIR_A DIR_B: run-to-run difference of the tables parse.py wrote for two console runs."""
import csv, statistics, sys

TABLES = (("pi.csv", ("profile", "bytes"), ("median_us",)),
          ("bus.csv", ("vi", "cpu", "cpu_gap", "rsp_bytes", "rsp_delay", "rsp_write", "rdp", "pi_bytes"), ("cpu_MBps", "rsp_MBps", "rdp_MBps", "pi_MBps")),
          ("sd.csv", ("kind", "path", "sectors_or_depth", "load"), ("p50_us", "p99_us")))


def load(folder, name, keys):
    return {tuple(r[k] for k in keys): r for r in csv.DictReader(open(f"{folder}/{name}"))}


for name, keys, values in TABLES:
    a, b = load(sys.argv[1], name, keys), load(sys.argv[2], name, keys)
    for v in values:
        # reads beside a PI stream were measured differently in the two runs
        d = [abs(float(b[k][v]) / float(a[k][v]) - 1) for k in a if k in b and float(a[k][v]) > 0 and "pi" not in k[3:4] * (name == "sd.csv")]
        print(f"{name} {v}: {len(d)} cells, median {100 * statistics.median(d):.2f}%, worst {100 * max(d):.1f}%")
