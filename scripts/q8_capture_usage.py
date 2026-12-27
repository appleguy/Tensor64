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


def summarize(receipts, since=None, until=None):
    """Optionally add a fixed half-open window to the first-to-last summary.

    The fixed view clips durations, counts starts inside the interval and
    includes unobserved time at either edge when computing the largest gap.
    """
    if since is not None or until is not None:
        if since is None or until is None or since >= until:
            raise ValueError("provide a positive window with both since and until")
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
    report = dict(start_pacific=first.astimezone(PACIFIC).isoformat(),
                  end_pacific=last.astimezone(PACIFIC).isoformat(),
                  metrics=metrics, failed_by_phase=dict(failures))
    if since is not None:
        intervals = [(max(a, since), min(b, until), action, state)
                     for (a, action, _), (b, state, _) in seen.items()
                     if a < until and b > since]
        pairs = [(a, b) for a, b, _, _ in intervals]
        active, largest = covered([(since, since), *pairs, (until, until)])
        seconds = (until - since).total_seconds()
        report["window_start_pacific"] = since.astimezone(PACIFIC).isoformat()
        report["window_end_pacific"] = until.astimezone(PACIFIC).isoformat()
        metrics.update(fixed_seconds=seconds, fixed_runner_seconds=active,
                       fixed_runner_fraction=active / seconds,
                       fixed_longest_unobserved_seconds=largest,
                       fixed_capture_starts=sum(since <= a < until for a in completed))
        # Action-specific unions can overlap. Only the overall union is additive in time.
        for action in ("capture", "restore"):
            ok = [(a, b) for a, b, what, state in intervals if what == action and state == "complete"]
            metrics[f"fixed_successful_{action}_seconds"] = covered(ok)[0]
        metrics["fixed_failed_seconds"] = covered(
            (a, b) for a, b, _, state in intervals if state == "failed")[0]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="*")
    parser.add_argument("--since", type=timestamp, help="inclusive timestamp with UTC offset")
    parser.add_argument("--until", type=timestamp, help="exclusive timestamp with UTC offset")
    args = parser.parse_args()
    files = args.receipts
    rows = (json.loads(p.read_text()) for p in files) if files else map(json.loads, sys.stdin)
    print(json.dumps(summarize(rows, args.since, args.until), indent=2))
