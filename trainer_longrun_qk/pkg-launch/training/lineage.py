"""Lineage-resume identity rules, spliced row overlays and schedule-tail checks.

Torch-free: only the standard library, plus numpy inside the array helpers.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from n1stack.manifest import file_sha256 as _file_sha256

LINEAGE_DROPPED = ("run_id", "resolved_sha", "binding_sha", "commit", "data_sha",
                   "trainer_commit", "trainer_tag", "data_digest")

DEFAULT_SCHEDULE_TAIL = {"kind": "wsd-minus_sqrt", "decay_start": 441000, "decay_updates": 49000}
# Allowlist of lineage schedule_tail kinds mapped to Megatron-Core 0.21
# lr_wsd_decay_style. "wsd_sqrt" is kept as a compatibility alias for the
# approved 1-sqrt (minus_sqrt) tail; it does not mean sqrt(r).
SCHEDULE_TAIL_STYLES = {
    "wsd-linear": "linear", "linear": "linear",
    "wsd-cosine": "cosine", "cosine": "cosine",
    "wsd-exponential": "exponential", "exponential": "exponential",
    "wsd-minus_sqrt": "minus_sqrt", "minus_sqrt": "minus_sqrt",
    "wsd-sqrt": "minus_sqrt", "wsd_sqrt": "minus_sqrt",
}
_SCHEDULE_TAIL_KEYS = {"kind", "decay_start", "decay_updates"}
_LINEAGE_REQUIRED = ("parent_run_id", "parent_resolved_sha", "parent_step",
                     "parent_checkpoint_sha256", "parent_trainer_commit")
_LINEAGE_KEYS = set(_LINEAGE_REQUIRED) | {"schedule_tail", "parent_kd_config_sha256"}
_SPLICE_KEYS = {"base", "base_manifest_sha", "overlay", "overlay_sha256",
                "start_row", "positions_sha256"}
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _identity_message(saved_name: str, reason: str) -> str:
    return f"Checkpoint identity differs from this run ({saved_name}: {reason})"


def check_lineage_identity(saved: dict, current: dict, lineage: dict | None) -> None:
    """Accept either today's strict identity or an explicit lineage resume.

    With no lineage the comparison is exactly saved == current. With lineage:
    a checkpoint already carrying the same lineage block (a resume inside the
    child stage) is compared strictly; a parent checkpoint must match the
    lineage's parent run_id and resolved_sha, and every identity field except
    LINEAGE_DROPPED must be equal. The child's own ``lineage`` record is
    ignored on the parent path because the parent checkpoint predates it.
    """
    # Pre-execution-label saves stored the requested graph engine as "engine".
    # Only the exact ungated predecessor is interchangeable with gate support off.
    if "requested_engine" in current and "requested_engine" not in saved:
        from n1stack.manifest import GATED_MODEL, _SOURCE_SHA256
        saved = dict(saved, requested_engine=saved.get("engine"))
        if saved["requested_engine"] == current["requested_engine"]:
            saved["engine"] = current["engine"]
        if (saved.get("sources") == _SOURCE_SHA256
                and current.get("sources") == {**_SOURCE_SHA256, "model.py": GATED_MODEL}):
            saved["sources"] = current["sources"]
    if lineage is None:
        if saved != current:
            raise RuntimeError("Checkpoint identity differs from this run")
        return

    lineage = validate_lineage(lineage)

    if isinstance(saved, dict) and saved.get("lineage") == lineage:
        if saved != current:
            raise RuntimeError("Checkpoint identity differs from this run")
        return

    if saved.get("run_id") != lineage["parent_run_id"]:
        raise RuntimeError("Checkpoint run_id differs from lineage parent_run_id")
    if saved.get("resolved_sha") != lineage["parent_resolved_sha"]:
        raise RuntimeError("Checkpoint resolved_sha differs from lineage parent_resolved_sha")

    right = current
    if isinstance(current, dict) and current.get("lineage") == lineage:
        right = {k: v for k, v in current.items() if k != "lineage"}
    # The parent may itself be a continuation. Its run and resolved identity
    # above bind that history; the child carries its own parent declaration.
    left_rest = {k: v for k, v in saved.items() if k not in LINEAGE_DROPPED and k != "lineage"}
    right_rest = {k: v for k, v in right.items() if k not in LINEAGE_DROPPED}
    if "parent_kd_config_sha256" in lineage:
        # Only the pinned parent has teacher state. A restart inside the
        # ordinary CE child already went through strict comparison above.
        if ((left_rest.pop("kd", None) or {}).get("config_sha256") != lineage["parent_kd_config_sha256"]
                or "kd" in right_rest or saved["data_digest"] != current["data_digest"]
                or saved["data_sha"] != current["data_sha"]):
            raise RuntimeError("KD parent or training data differs from the CE continuation")
    # A parent checkpoint produced before schedule recording has no schedule
    # block; accept the added block on the child while still requiring it to
    # match whenever both sides carry one.
    if "schedule" in right_rest and "schedule" not in left_rest:
        right_rest.pop("schedule")
    if left_rest != right_rest:
        raise RuntimeError("Checkpoint identity differs from this run outside lineage fields")


def validate_schedule_tail(lineage: dict | None) -> dict | None:
    """Validate and return a copy of lineage["schedule_tail"], or None.

    The LR math lives in the Megatron-Core OptimizerParamScheduler adapter;
    this validates the lineage request against the explicit style allowlist.
    """
    if lineage is None:
        return None
    if not isinstance(lineage, dict):
        raise ValueError("lineage must be a dict")
    tail = lineage.get("schedule_tail")
    if tail is None:
        if "schedule_tail" in lineage:
            raise ValueError("lineage schedule_tail must be a dict, not None")
        return None
    if not isinstance(tail, dict) or set(tail) != _SCHEDULE_TAIL_KEYS:
        raise ValueError("schedule_tail must be a dict with keys kind, decay_start, decay_updates")
    kind = tail["kind"]
    decay_start = tail["decay_start"]
    decay_updates = tail["decay_updates"]
    if not isinstance(kind, str) or kind not in SCHEDULE_TAIL_STYLES:
        raise ValueError(f"unsupported schedule_tail kind: {kind!r}")
    if (type(decay_start) is not int or type(decay_updates) is not int
            or decay_start <= 0 or decay_updates <= 0):
        raise ValueError("schedule_tail decay_start and decay_updates must be positive ints")
    parent_step = lineage.get("parent_step")
    if type(parent_step) is not int or parent_step < 0:
        raise ValueError("lineage parent_step must be a non-negative int with schedule_tail")
    if decay_start < parent_step:
        raise ValueError("schedule_tail.decay_start must be >= lineage parent_step")
    return dict(tail)


def validate_lineage(lineage: dict | None) -> dict | None:
    """Validate the one lineage schema used by fit, module and MLflow.

    Requires exactly the five parent binding fields (no silent missing keys or
    None values) and validates an optional schedule tail or KD prefix.
    """
    if lineage is None:
        return None
    if not isinstance(lineage, dict):
        raise ValueError("lineage must be a dict")
    keys = set(lineage)
    missing = set(_LINEAGE_REQUIRED) - keys
    extra = keys - _LINEAGE_KEYS
    if missing or extra:
        raise ValueError(f"lineage keys missing {sorted(missing)}, extra {sorted(extra)}")
    run_id = lineage["parent_run_id"]
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("lineage parent_run_id must be a non-empty string")
    for key in ("parent_resolved_sha", "parent_checkpoint_sha256"):
        value = lineage[key]
        if not isinstance(value, str) or not _HEX64.fullmatch(value):
            raise ValueError(f"lineage {key} must be a 64-character lowercase sha256 hex digest")
    commit = lineage["parent_trainer_commit"]
    if not isinstance(commit, str) or not commit:
        raise ValueError("lineage parent_trainer_commit must be a non-empty string")
    step = lineage["parent_step"]
    if type(step) is not int or step < 0:
        raise ValueError("lineage parent_step must be a non-negative int")
    if "parent_kd_config_sha256" in lineage:
        pin = lineage["parent_kd_config_sha256"]
        if step != 256 or "schedule_tail" in lineage or not isinstance(pin, str) or not _HEX64.fullmatch(pin):
            raise ValueError("Expected a pinned 256-step KD prefix with no schedule change")
    validate_schedule_tail(lineage)
    out = dict(lineage)
    if "schedule_tail" in out:
        out["schedule_tail"] = dict(out["schedule_tail"])
    return out


def check_schedule_tail(lineage: dict | None) -> dict | None:
    """Validate lineage schedule_tail against the allowlist and return it."""
    return validate_schedule_tail(lineage)


def validate_overlay(overlay_rows, overlay_positions, start_row, total_rows):
    import numpy as np

    if type(start_row) is not int and not isinstance(start_row, np.integer):
        raise ValueError("start_row must be an int")
    if isinstance(start_row, bool):
        raise ValueError("start_row must be an int")
    start_row = int(start_row)
    if start_row < 0 or start_row > total_rows:
        raise ValueError("start_row outside the base")

    rows = np.asarray(overlay_rows)
    if rows.ndim != 3 or rows.shape[1:] != (5, 512) or rows.dtype != np.int16:
        raise ValueError("overlay rows must have shape (k, 5, 512) and dtype int16")

    pos = np.asarray(overlay_positions)
    if pos.ndim != 1 or pos.dtype.kind not in "iu":
        raise ValueError("overlay positions must be a 1-D integer array")
    pos = pos.astype(np.int64, copy=False)
    if rows.shape[0] != pos.shape[0]:
        raise ValueError("overlay rows and positions differ in length")
    if pos.size:
        if np.any(pos[1:] <= pos[:-1]):
            raise ValueError("overlay positions must be sorted and unique")
        if np.any(pos < start_row):
            raise ValueError("overlay positions must be >= start_row")
        if np.any(pos >= total_rows):
            raise ValueError("overlay positions must be < len(base)")
    return rows, pos, start_row


class SplicedRows:
    """Read-only base rows with explicit overlay rows at sorted positions."""

    def __init__(self, base, overlay_rows, overlay_positions, start_row):
        total = len(base)
        rows, pos, start = validate_overlay(overlay_rows, overlay_positions, start_row, total)
        self.base = base
        self.overlay_rows = rows
        self.overlay_positions = pos
        self.start_row = start
        self._len = total

    def __len__(self):
        return self._len

    def __getitem__(self, key):
        import numpy as np

        if isinstance(key, slice):
            start, stop, step = key.indices(self._len)
            out = np.array(self.base[key], copy=True)
            idx = np.arange(start, stop, step, dtype=np.int64)
            if idx.size and self.overlay_positions.size:
                if step == 1:
                    lo = int(np.searchsorted(self.overlay_positions, start, side="left"))
                    hi = int(np.searchsorted(self.overlay_positions, stop, side="left"))
                    if hi > lo:
                        out[self.overlay_positions[lo:hi] - start] = self.overlay_rows[lo:hi]
                else:
                    lo = int(np.searchsorted(self.overlay_positions, int(idx.min()), side="left"))
                    hi = int(np.searchsorted(self.overlay_positions, int(idx.max()), side="right"))
                    for j in range(lo, hi):
                        where = np.nonzero(idx == self.overlay_positions[j])[0]
                        if where.size:
                            out[where[0]] = self.overlay_rows[j]
            return out

        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            k = int(key)
            if k < 0:
                k += self._len
            if not 0 <= k < self._len:
                raise IndexError("row index out of range")
            if k >= self.start_row and self.overlay_positions.size:
                j = int(np.searchsorted(self.overlay_positions, k, side="left"))
                if j < self.overlay_positions.size and int(self.overlay_positions[j]) == k:
                    return np.array(self.overlay_rows[j], copy=True)
            return np.array(self.base[k], copy=True)

        raise TypeError("SplicedRows supports slice or integer keys only")


def validate_splice_spec(splice: dict) -> dict:
    if not isinstance(splice, dict) or set(splice) != _SPLICE_KEYS:
        raise ValueError("splice spec must be a dict with keys " + ", ".join(sorted(_SPLICE_KEYS)))
    for key in ("base", "overlay"):
        value = splice[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"splice.{key} must be a non-empty path string")
    for key in ("base_manifest_sha", "overlay_sha256", "positions_sha256"):
        value = splice[key]
        if not isinstance(value, str) or not _HEX64.fullmatch(value):
            raise ValueError(f"splice.{key} must be a lowercase sha256 hex digest")
    if type(splice["start_row"]) is not int or splice["start_row"] < 0:
        raise ValueError("splice.start_row must be a non-negative int")
    return dict(splice)


def splice_digest(splice: dict) -> str:
    """Canonical digest of a validated splice spec (used as identity data_digest)."""
    validate_splice_spec(splice)
    canonical = json.dumps(splice, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_overlay(splice: dict, *, verify: bool = True, mmap: bool = True):
    """Load (planes, positions) for a splice spec after verifying file hashes."""
    import numpy as np

    validate_splice_spec(splice)
    overlay_dir = Path(splice["overlay"])
    planes_path = overlay_dir / "planes.npy"
    positions_path = overlay_dir / "positions.npy"
    if verify:
        if _file_sha256(planes_path) != splice["overlay_sha256"]:
            raise ValueError("overlay planes sha256 differs from splice spec")
        if _file_sha256(positions_path) != splice["positions_sha256"]:
            raise ValueError("overlay positions sha256 differs from splice spec")
    rows = np.load(planes_path, mmap_mode="r" if mmap else None, allow_pickle=False)
    positions = np.load(positions_path, mmap_mode="r" if mmap else None, allow_pickle=False)
    if rows.ndim != 3 or rows.shape[1:] != (5, 512) or rows.dtype != np.int16:
        raise ValueError("overlay planes.npy must have shape (k, 5, 512) and dtype int16")
    if positions.ndim != 1 or positions.dtype != np.int64:
        raise ValueError("overlay positions.npy must be 1-D and dtype int64")
    if rows.shape[0] != positions.shape[0]:
        raise ValueError("overlay planes and positions differ in length")
    return rows, positions


def load_splice(base, splice: dict, total_rows: int | None = None):
    """Wrap a base row source in SplicedRows from a validated overlay directory."""
    rows, positions = load_overlay(splice, verify=True, mmap=True)
    if total_rows is None:
        total_rows = len(base)
    _, _, start = validate_overlay(rows, positions, splice["start_row"], total_rows)
    return SplicedRows(base, rows, positions, start)
