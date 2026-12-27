"""Summarize this Q8 runner's activity from receipts, without opening the device.

Pass original capture.json paths or a JSON record per line on stdin. Only the
runner's wall intervals are observable, including lock, staging and recovery.
Gaps between them need not be idle. No claim of exclusive console utilization.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import sys
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")


def timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("need offset-aware receipt timestamps")
    return stamp


def covered(periods):
    """Time covered by at least one transaction, even with duplicate input."""
    end = None
    duration = gap = 0.0
    for a, b in sorted(periods):
        if end is not None:
            gap = max(gap, (a-end).total_seconds())
            a, b = max(a, end), max(b, end)
        duration += (b-a).total_seconds()
        end = b
    return duration, gap


def summarize(receipts):
    seen, completed, failures = {}, [], Counter()
    for r in receipts:
        a, b = timestamp(r["started_utc"]), timestamp(r["updated_utc"])
        if b < a or r["action"] not in ("capture", "restore"):
            raise ValueError("bad interval or action")
        key = a, r["action"], r["target"]
        value = b, r["status"], r["phase"]
        if key in seen:
            if seen[key] != value:
                raise ValueError("conflicting receipts for one attempt")
            continue
        if r["status"] == "complete" and r["evidence"] == "physical-capture":
            if r["action"] == "capture":
                completed.append(a)
        elif r["status"] == "failed" and r["evidence"] == "physical-attempt":
            failures[r["phase"]] += 1
        else:
            raise ValueError("need finalized physical receipts")
        seen[key] = value
    if not seen:
        raise ValueError("no Q8 receipts")
    first = min(k[0] for k in seen)
    last = max(v[0] for v in seen.values())
    span = (last-first).total_seconds()
    duration, gap = covered((k[0], v[0]) for k, v in seen.items())
    successful = covered((k[0], v[0]) for k, v in seen.items() if v[1] == "complete")[0]
    completed.sort()
    metrics = dict(receipts=len(seen), completed_captures=len(completed),
                   completed_restorations=len(seen)-len(completed)-sum(failures.values()),
                   failures=sum(failures.values()), window_seconds=span,
                   all_runner_seconds=duration, completed_runner_seconds=successful,
                   longest_unobserved_seconds=gap)
    if len(completed) > 1:
        metrics["median_capture_spacing_seconds"] = median(
            (b-a).total_seconds() for a, b in zip(completed, completed[1:]))
    return dict(start_pacific=first.astimezone(PACIFIC).isoformat(),
                end_pacific=last.astimezone(PACIFIC).isoformat(),
                metrics=metrics, failed_by_phase=dict(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="*")
    files = parser.parse_args().receipts
    rows = (json.loads(p.read_text()) for p in files) if files else map(json.loads, sys.stdin)
    print(json.dumps(summarize(rows), indent=2))
