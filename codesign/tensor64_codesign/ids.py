"""Deterministic cross-layer identifiers for Tensor64 co-design artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ID_KINDS = frozenset({
    "model",
    "model_revision",
    "semantic_op",
    "tensor",
    "layout",
    "kernel",
    "candidate",
    "model_candidate",
    "mapping",
    "plan",
    "plan_node",
    "hardware_profile",
    "calibration_revision",
    "count_clock_binding",
    "prediction",
    "roofline",
    "probe_plan",
    "probe_case",
    "contention_experiment",
    "heldout_case",
    "heldout_case_set",
    "heldout_freeze",
    "heldout_freeze_set",
    "heldout_validation",
    "training_experiment",
    "run",
    "timeloop_search",
})


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {"__bytes_hex__": value.hex()}
    if isinstance(value, dict):
        return {str(key): _jsonable(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported stable-id component type: {type(value).__name__}")


def stable_id(kind: str, *components: Any, version: int = 1) -> str:
    """Return a deterministic namespaced identifier.

    IDs intentionally depend only on explicit semantic/provenance components.
    Timestamps, random UUIDs, filesystem inode data, and process-local state must
    never be used as components.
    """
    if kind not in ID_KINDS:
        raise ValueError(f"unsupported Tensor64 ID kind: {kind}")
    if version != 1:
        raise ValueError(f"unsupported stable-id version: {version}")
    payload = {
        "kind": kind,
        "components": [_jsonable(component) for component in components],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:24]
    return f"t64:{kind}:v{version}:{digest}"
