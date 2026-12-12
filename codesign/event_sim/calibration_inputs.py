"""Resolve archived calibration CSVs against the original A/B/C freeze receipts.

Set T64_CALIBRATION_ROOT to a local mirror of Tensor64-Private/working. The 28
A/B/C calibration inputs stay separate from 10 explicitly allowed PI v1
SD timing traces. Neither resolver can open the other group.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

CANONICAL = Path("/Volumes/NVM/Tensor64-Private/working")
FROZEN = Path(__file__).resolve().parent / "frozen"
RECEIPTS = (
    ("heldout_a_stage_sched_prediction.json", "inputs_only", "sha256", 6),
    ("heldout_b_g5l2_sched_prediction.json", "allowed_inputs", "sha256_by_path", 6),
    ("heldout_c_a2_router_prediction.json", "allowlisted_inputs_only", "input_sha256", 16),
)
CASES = {"p5_steady.csv", "p5_sd8_hold_steady.csv"}


def _load(receipts, cases):
    checks = {name: digest for digest, name in
              (line.split() for line in (FROZEN/"SHA256SUMS").read_text().splitlines() if line.strip())}
    records = {}
    for name, field, key, expected in receipts:
        raw = (FROZEN/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != checks[name]:
            raise ValueError(f"freeze digest mismatch for {name}")
        data = json.loads(raw)[field][key]
        if len(data) != expected:
            raise ValueError(f"incorrect trace count for {name}")
        for location, digest in data.items():
            rel = Path(location).relative_to(CANONICAL)
            if ".." in rel.parts or rel.name not in cases or rel.parent.name != "trace" or rel in records:
                raise ValueError(f"unexpected calibration trace {rel}")
            if len(digest)!=64 or len(bytes.fromhex(digest))!=32:
                raise ValueError(f"invalid freeze digest for {rel}")
            records[rel] = digest
    return records


@lru_cache(maxsize=1)
def pins():
    return _load(RECEIPTS, CASES)


@lru_cache(maxsize=1)
def rate_pins():
    keep = ("heldout_pifast_v2_g5l2_prediction.json", "PI_ratio_source",
            "allowlisted_v1_trace_sha256", 10)
    return _load((keep,), {"p5_sd8_hold_steady.csv", "p5_sd8_sched_steady.csv"})


def calibration_available(root: Path) -> bool:
    """An explicitly configured mirror should run the test or fail verification."""
    return root.exists() or (bool(os.environ.get("T64_CALIBRATION_ROOT")) and
                             any((CANONICAL / rel).is_relative_to(root) for rel in pins()))


def calibration_csv(path: Path) -> Path:
    """Map only an explicit mirror. An eligible absent file stays an error."""
    return _verified(path, pins)


def rate_csv(path: Path) -> Path:
    """PI-fast v1 only. Invalid fast p5_steady is deliberately absent."""
    return _verified(path, rate_pins)


def _verified(path, source):
    root = os.environ.get("T64_CALIBRATION_ROOT")
    if not root or not path.is_relative_to(CANONICAL):
        return path
    rel = path.relative_to(CANONICAL)
    expected = source().get(rel)
    if expected is None:
        return path
    base = Path(root).resolve(strict=True)
    candidate = base/rel
    if candidate.resolve(strict=True) != candidate or hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
        raise ValueError(f"unverified calibration mirror file {candidate}")
    return candidate
