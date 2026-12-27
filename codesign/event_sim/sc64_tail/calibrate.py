"""Fit an *effective* read delay and stop response from one measured window.

The card model has exactly one delay per command and one gap per sector.
Do not infer a card register or the actual response bit times from these fits.
"""
import argparse
import json
from pathlib import Path
from statistics import median

HYBRID = (102,) + (256,)*8 + (230, 68)


def traces(evidence, n):
    for case in evidence["cases"]:
        trace = case.get("trace")
        if not trace:
            continue
        jobs = trace["jobs"]
        if [job["job"] for job in jobs] != list(range(n)):
            raise ValueError("expected sequential Type 5 jobs")
        yield case, jobs


def fit(evidence):
    # The pinned high-speed behavioral card: 20 ns per card clock, 1,043
    # clocks per block plus four between blocks. 22.03 us is the simulated
    # DAT length of one block with zero initial latency (including command).
    delays, gaps = [], []
    for _, jobs in traces(evidence, len(HYBRID)):
        for n, job in zip(HYBRID, jobs):
            delays.append(job["dat_ns"] - 22030 - (n - 1)*20940)
            if job["gap_ns"] is not None:
                gaps.append(job["gap_ns"])
    if not gaps:
        raise ValueError("no measured adjacent jobs")
    # NCR=8 in the bench yields 2230 ns with no collector tail. Use the
    # minimum adjacent interval for this sweep's no-contention control.
    lat = round(median(delays)/20)
    ncr = 8 + round((min(gaps)-2230)/20)
    if not 1 <= lat <= 100000 or not 1 <= ncr <= 64:
        raise ValueError("fit outside the behavioral card's sweep range")
    return dict(lat=lat, ncr=ncr, jobs=len(delays), min_gap_ns=min(gaps),
                median_delay_ns=median(delays))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(json.loads(args.training.read_text()))))
