"""20-update batch_sha256 comparison for production overlay/SplicedRows data.

Rehearsal and production both load the same overlay directory through
load_splice()/SplicedRows, so non-facts rows stay at base[row]. This script
prints the expected batch_sha256 per update, verifies that every non-mask row
equals the base row and every mask row equals the overlay plane, and compares
against an actual run's steps.jsonl when --steps is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from .lineage import load_overlay, load_splice
from .trace import lines as trace_lines, local_start


def open_base(base_dir: Path, resolved: dict | None, cache_dir: str):
    base_dir = Path(base_dir)
    plain = base_dir / "train.npy"
    if plain.is_file():
        return np.load(plain, mmap_mode="r", allow_pickle=False)
    if resolved is None:
        raise ValueError("native base has no train.npy; pass --resolved")
    from n1data import indexed
    return indexed.open_rows(base_dir, resolved["data"], Path(cache_dir))


def expected_batch(data, rows_per_update: int, start_update: int, updates: int,
                   overlay_rows=None, overlay_positions=None):
    """Yield dicts with update, cursor and expected SplicedRows batch digest."""
    out = []
    total = len(data)
    for update in range(start_update, start_update + updates):
        cursor = (update - 1) * rows_per_update
        if cursor < 0 or cursor + rows_per_update > total:
            raise ValueError(f"update {update} rows exceed base length {total}")
        batch = np.asarray(data[cursor:cursor + rows_per_update])
        digest = hashlib.sha256(batch.tobytes()).hexdigest()
        entry = dict(update=update, cursor=cursor, rows=rows_per_update,
                     batch_sha256=digest)
        if overlay_rows is not None and overlay_positions is not None:
            check = np.array(data.base[cursor:cursor + rows_per_update], copy=True)
            pos = np.asarray(overlay_positions)
            lo = int(np.searchsorted(pos, cursor, side="left"))
            hi = int(np.searchsorted(pos, cursor + rows_per_update, side="left"))
            masked = [int(p) - cursor for p in pos[lo:hi]]
            for j, local in zip(range(lo, hi), masked):
                check[local] = np.asarray(overlay_rows[j])
            entry["matches_base_plus_overlay"] = bool(np.array_equal(batch, check))
            entry["non_mask_rows_match_base"] = bool(
                np.array_equal(batch[[i for i in range(rows_per_update) if i not in set(masked)]],
                               data.base[cursor:cursor + rows_per_update][
                                   [i for i in range(rows_per_update) if i not in set(masked)]]))
            entry["masked_rows"] = len(masked)
        out.append(entry)
    return out


def load_step_hashes(path: Path, through: int) -> dict[int, str]:
    result = {}
    rows = trace_lines(path, through) if local_start(path) else path.read_text().splitlines()
    for line in rows:
        if not line.strip():
            continue
        row = json.loads(line)
        if "step" in row and "batch_sha256" in row:
            result[int(row["step"])] = row["batch_sha256"]
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--splice", required=True, type=Path, help="splice.json from the overlay builder")
    p.add_argument("--resolved", type=Path, help="resolved.json for native base index")
    p.add_argument("--start-update", type=int, default=1)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--rows-per-update", type=int, default=64)
    p.add_argument("--steps", type=Path, help="actual run steps.jsonl to compare")
    args = p.parse_args(argv)
    splice = json.loads(args.splice.read_text())
    resolved = json.loads(args.resolved.read_text()) if args.resolved else None
    rows, positions = load_overlay(splice, verify=True, mmap=True)
    with tempfile.TemporaryDirectory() as cache:
        base = open_base(args.base, resolved, cache)
        data = load_splice(base, splice)
        reports = expected_batch(data, args.rows_per_update, args.start_update,
                                 args.updates, rows, positions)
    actual = load_step_hashes(args.steps, args.start_update + args.updates - 1) if args.steps else {}
    mismatches = []
    for report in reports:
        if args.steps:
            got = actual.get(report["update"])
            report["actual_batch_sha256"] = got
            report["batch_match"] = got == report["batch_sha256"]
            if got != report["batch_sha256"]:
                mismatches.append(report["update"])
        if not report.get("matches_base_plus_overlay", True) or not report.get(
                "non_mask_rows_match_base", True):
            mismatches.append(report["update"])
    result = {
        "updates": args.updates,
        "start_update": args.start_update,
        "spliced_rows_path": "load_splice/SplicedRows",
        "reports": reports,
        "compared_steps": args.steps is not None,
        "mismatches": sorted(set(mismatches)),
        "all_match": not mismatches,
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if result["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
