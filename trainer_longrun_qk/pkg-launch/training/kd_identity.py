"""Pure identity of the Compass KD configuration (stdlib only, no torch), for arm resolvers and the coordinator.

`config_sha256` is what `resolved["distillation"]["config_sha256"]` must equal for a KD arm (weight > 0).
"""
from __future__ import annotations

import hashlib
import json

VERSION = "compass-kd1"
CANONICAL_FIELDS = ("version", "cache_manifest_sha256", "teacher_sha256", "weight", "temperature", "renorm_topk",
                    "topk", "context_policy", "packing", "overlap_prefix", "carry", "clamp")


def END_SENTINEL(length: int) -> str:
    """Digest recorded when no chunk remains: sha256(b"END" + 8-byte big-endian length)."""
    return hashlib.sha256(b"END" + int(length).to_bytes(8, "big")).hexdigest()


CLAMPS = (0.1, 1.0)     # T64_ROUTE_CLAMP values of the Compass arms; a recipe value, not a KD intervention


def check_resolved_switches(resolved: dict, *, packing: str, carry: int, clamp: float) -> None:
    """Offline dry resolution: the KD config's clamp and carry must equal what the arm recipe resolved."""
    env = (resolved.get("env") or {}).get("T64_ROUTE_CLAMP")
    if env is None or float(env) != float(clamp):
        raise ValueError(f"KD config clamp {clamp!r} differs from resolved env T64_ROUTE_CLAMP {env!r}")
    if packing == "n1data_pack_rows":
        data = (resolved.get("data") or {}).get("carry")
        if isinstance(data, bool) or not isinstance(data, int) or data != carry:
            raise ValueError(f"KD config carry {carry!r} differs from resolved data.carry {data!r}")


def canonical_config_sha256(**fields) -> str:
    """sha256 of the canonical KD configuration: exactly CANONICAL_FIELDS, JSON with sorted keys, compact
    separators, ASCII escapes and no NaN, UTF-8 bytes. weight and temperature are floats, topk, carry and
    overlap_prefix ints, renorm_topk a bool, clamp 0.1 or 1.0 (the recipe T64_ROUTE_CLAMP); the cache manifest and teacher checkpoint are
    pinned by sha256."""
    if set(fields) != set(CANONICAL_FIELDS):
        raise ValueError(f"canonical KD config needs exactly {CANONICAL_FIELDS}")
    clamp = fields["clamp"]
    fields = dict(fields, weight=float(fields["weight"]), temperature=float(fields["temperature"]),
                  topk=int(fields["topk"]), overlap_prefix=int(fields["overlap_prefix"]), carry=int(fields["carry"]),
                  renorm_topk=bool(fields["renorm_topk"]), clamp=float(clamp))
    raw = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()
