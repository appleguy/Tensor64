#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
	echo "usage: $0 QA_PILOT_ROOT" >&2
	exit 2
fi

python3 - "$1" <<'PY'
import json
import pathlib
import sys

pilot = pathlib.Path(sys.argv[1])
SABI = "local/w680-sabi-noema"
NS_PER_HOUR = 3_600_000_000_000


def receipts(root):
    if not root.exists():
        return []
    return sorted(root.rglob("receipt.json"))


def load_sabi(path):
    try:
        row = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    result = row.get("result", {})
    if row.get("model") != SABI and result.get("model") != SABI:
        return None
    wall = int(row.get("wall_nanos", result.get("wall_nanos", 0)) or 0)
    end = int(row.get("request_ended_unix_nano", 0) or 0)
    start = int(row.get("request_started_unix_nano", 0) or 0)
    # Older receipts have no request timestamps. Their receipt mtime is a
    # completion-time proxy; measured model wall time anchors the start.
    if end <= 0:
        end = int(path.stat().st_mtime_ns)
    if start <= 0:
        start = end - wall
    if wall <= 0 or start <= 0 or end <= start:
        return None
    return start, end, wall


def metrics(groups):
    service_ns = 0
    busy_intervals = []
    for group in groups:
        intervals = []
        for path in group:
            item = load_sabi(path)
            if item:
                start, end, wall = item
                service_ns += wall
                intervals.append((start, end))
        intervals.sort()
        active_start = active_end = None
        for start, end in intervals:
            if active_end is None:
                active_start, active_end = start, end
            elif start <= active_end:
                active_end = max(active_end, end)
            else:
                busy_intervals.append((active_start, active_end))
                active_start, active_end = start, end
        if active_end is not None:
            busy_intervals.append((active_start, active_end))
    # Merge across roots too: separate workers may have been in flight at the
    # same time, so their shared wall interval is counted only once.
    active_union_ns = 0
    active_start = active_end = None
    for start, end in sorted(busy_intervals):
        if active_end is None:
            active_start, active_end = start, end
        elif start <= active_end:
            active_end = max(active_end, end)
        else:
            active_union_ns += active_end - active_start
            active_start, active_end = start, end
    if active_end is not None:
        active_union_ns += active_end - active_start
    service_hours = service_ns / NS_PER_HOUR
    wall_hours = active_union_ns / NS_PER_HOUR
    concurrency = service_ns / active_union_ns if active_union_ns else 0
    return service_hours, wall_hours, concurrency


def summary_kept(name):
    with (pilot / name / "summary.json").open() as f:
        return int(json.load(f)["kept"])


s1_groups = [receipts(pilot / f"shard1-w{i}" / "run" / "units") for i in range(1, 5)]
s2_groups = [
    receipts(pilot / "shard2-run-v2" / "units"),
    receipts(pilot / "shard2-run-v3" / "units"),
    receipts(pilot / "shard2-critic-v1" / "out" / "units"),
    receipts(pilot / "shard2-critic-v2" / "out" / "units"),
    receipts(pilot / "shard2-critic-v2-retry" / "out" / "units"),
]
s1_kept = summary_kept("filter-v3")
s2_kept = summary_kept("filter-s2-v2")
s1_h, s1_wall, s1_c = metrics(s1_groups)
s2_h, s2_wall, s2_c = metrics(s2_groups)
total_h, total_wall, total_c = metrics(s1_groups + s2_groups)
kept = s1_kept + s2_kept
if total_h <= 0 or total_wall <= 0 or kept <= 0:
    raise SystemExit("missing successful Sabi request intervals or filter keeps")
request_rate = kept / total_h
wall_rate = kept / total_wall
print(f"shard1_kept={s1_kept} shard1_sabi_hours={s1_h:.3f} active_wall_hours={s1_wall:.3f} measured_concurrency={s1_c:.3f}")
print(f"shard2_kept={s2_kept} shard2_sabi_hours={s2_h:.3f} active_wall_hours={s2_wall:.3f} measured_concurrency={s2_c:.3f}")
print(f"observed_kept={kept} observed_sabi_hours={total_h:.3f} active_wall_hours={total_wall:.3f} measured_concurrency={total_c:.3f}")
print(f"yield_per_sabi_hour={request_rate:.3f} yield_per_active_wall_hour={wall_rate:.3f}")
for target in (250_000, 1_000_000, 2_000_000):
    print(f"{target}_targets_sabi_hours={target/request_rate:.1f} active_wall_hours={target/wall_rate:.1f}")
for delta, label in ((750_000, "1M_additional_beyond_250k"), (1_750_000, "2M_additional_beyond_250k")):
    print(f"{label}_sabi_hours={delta/request_rate:.1f} active_wall_hours={delta/wall_rate:.1f}")
PY
