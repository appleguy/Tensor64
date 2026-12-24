"""Compare scalar training traces and independently account for exact batch evidence."""

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

FIELDS = ("valid_targets", "lr", "loss", "grad_norm")


@dataclass(frozen=True)
class Policy:
    """Valid target counts remain exact under every policy."""

    abs_tol: float = 0.0
    rel_tol: float = 0.0

    def __post_init__(self):
        if any(not math.isfinite(tolerance) or tolerance < 0
               for tolerance in (self.abs_tol, self.rel_tol)):
            raise ValueError("tolerances must be finite and nonnegative")

    def agrees(self, field, left, right):
        if field == "valid_targets" or not (self.abs_tol or self.rel_tol):
            return left == right
        return math.isclose(left, right, abs_tol=self.abs_tol, rel_tol=self.rel_tol)


def read_trace(path, *, updates=200, data=None, rows=None):
    """Read sequential updates. Optionally rehash batches from a local NPY dataset.

    Supply rows per update when the trace does not declare global_rows or rows.
    Recomputed hashes require a link to a digest already recorded in the trace.
    """
    if updates < 1:
        raise ValueError("updates must be positive")
    if data is not None:
        import numpy as np

        data = np.load(data, mmap_mode="r", allow_pickle=False)
    trace = []
    with Path(path).open() as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            event = record.get("event")
            if event in ("config", "initializing"):
                declared = record.get("global_rows", record.get("rows"))
                if rows is not None and declared is not None and rows != declared:
                    raise ValueError("supplied rows disagree with trace configuration")
                if declared is not None:
                    rows = declared
            if event not in ("step", "update"):
                continue

            step = len(trace) + 1
            if record.get("step") != step:
                raise ValueError(f"expected sequential update {step}")
            count = record["targets" if event == "step" else "valid_targets"]
            if type(count) is not int or count < 0:
                raise ValueError(f"invalid valid target count at update {step}")
            item = {"step": step, "valid_targets": count}
            for field in FIELDS[1:]:
                value = record[field]
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"invalid {field} at update {step}")
                item[field] = value
            batch_rows = record.get("batch_rows", rows)
            item["batch_sha"], item["batch_evidence"] = batch_evidence(
                record, event, data, batch_rows)
            trace.append(item)
            if len(trace) == updates:
                break
    if len(trace) < updates:
        raise ValueError(f"expected {updates} updates, found {len(trace)}")
    return trace


def batch_evidence(record, event, data, rows):
    exact = record.get("sha") if event == "step" else record.get("exact_batch_sha256")
    scoped = record.get("batch_sha256")
    scope = record.get("batch_sha256_rows")
    for digest in (exact, scoped):
        if digest is not None and (not isinstance(digest, str) or
                                   re.fullmatch(r"[a-f0-9]{64}", digest) is None):
            raise ValueError(f"invalid batch digest at update {record['step']}")
    if scope is not None and (type(scope) is not int or scope < 1):
        raise ValueError(f"invalid batch digest width at update {record['step']}")
    if scope == rows and rows is not None:
        if exact is not None and scoped is not None and exact != scoped:
            raise ValueError(f"conflicting exact batch hashes at update {record['step']}")
        exact = exact or scoped

    if data is None:
        return (exact, "recorded_exact") if exact else (None, "missing")
    if type(rows) is not int or rows < 1:
        raise ValueError("positive rows per update required to hash batches")
    cursor = record.get("cursor", (record["step"] - 1) * rows)
    if type(cursor) is not int or cursor < 0 or cursor + rows > len(data):
        raise ValueError(f"batch outside dataset at update {record['step']}")
    digest = hashlib.sha256(data[cursor:cursor + rows].tobytes()).hexdigest()
    if exact is not None:
        expected, observed = exact, digest
    elif scoped is not None:
        # The historical producer fingerprints up to 256 rows starting at the cursor.
        expected = scoped
        observed = hashlib.sha256(data[cursor:cursor + (scope or 256)].tobytes()).hexdigest()
    else:
        return None, "missing"
    if expected != observed:
        raise ValueError(f"dataset disagrees with trace digest at update {record['step']}")
    return digest, "recomputed"


def compare(left, right, *, policy=Policy()):
    """Compare loaded traces and return machine-readable scalar and batch results."""
    if not left or len(left) != len(right):
        raise ValueError("comparison requires equally long nonempty traces")
    fields = {field: {"mismatches": 0, "max_abs_delta": 0} for field in FIELDS}
    batches = {"matches": 0, "mismatches": 0, "unverified": 0,
               "evidence": {"left": {}, "right": {}}}
    first = None
    first_batch = None
    for step, (a, b) in enumerate(zip(left, right), start=1):
        if a["step"] != step or b["step"] != step:
            raise ValueError(f"expected sequential update {step}")
        for field in FIELDS:
            delta = abs(a[field] - b[field])
            fields[field]["max_abs_delta"] = max(fields[field]["max_abs_delta"], delta)
            if not policy.agrees(field, a[field], b[field]):
                fields[field]["mismatches"] += 1
                if first is None:
                    first = {"step": step, "field": field, "left": a[field],
                             "right": b[field], "abs_delta": delta}
        for side, record in (("left", a), ("right", b)):
            evidence = batches["evidence"][side]
            kind = record["batch_evidence"]
            evidence[kind] = evidence.get(kind, 0) + 1
        if not a["batch_sha"] or not b["batch_sha"]:
            batches["unverified"] += 1
        elif a["batch_sha"] == b["batch_sha"]:
            batches["matches"] += 1
        else:
            batches["mismatches"] += 1
            if first_batch is None:
                first_batch = step
    batches["first_mismatch_step"] = first_batch
    return {"updates": len(left), "policy": vars(policy), "scalar_match": first is None,
            "first_discrepancy": first, "fields": fields, "batches": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--abs-tol", type=float, default=0.0)
    parser.add_argument("--rel-tol", type=float, default=0.0)
    for side in ("left", "right"):
        parser.add_argument(f"--{side}-data", type=Path)
        parser.add_argument(f"--{side}-rows", type=int)
    args = parser.parse_args()
    try:
        report = compare(
            read_trace(args.left, updates=args.updates, data=args.left_data, rows=args.left_rows),
            read_trace(args.right, updates=args.updates, data=args.right_data, rows=args.right_rows),
            policy=Policy(args.abs_tol, args.rel_tol),
        )
    except (ImportError, KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["scalar_match"] or report["batches"]["matches"] != report["updates"])


if __name__ == "__main__":
    raise SystemExit(main())
