"""Fail-closed D640 seed-1997 1e-4 CE Engram on/off evaluation seam (host-only, no model loading).

Spec: d640_ce_eval_spec.json. The D512 contribution_probe.py is untouched; the
executor must feed observed identity/scores in here and abort on any mismatch.
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

SPEC_PATH = Path(__file__).with_name("d640_ce_eval_spec.json")
REQUIRED_ARMS = ("full_unpatched", "full_hook", "muted_at_final_injected_value")


class SpecError(RuntimeError):
    pass


def load_spec(path: Path = SPEC_PATH) -> dict:
    return json.loads(Path(path).read_text())


def check_identity(spec: dict, observed: dict) -> None:
    """Every pinned hash must be present in `observed` and equal; unverified fields must be supplied."""
    want = {**{k: v for k, v in spec["subject"].items() if k.endswith("_sha256")}, **spec["pins"]}
    for key, value in want.items():
        got = observed.get(key)
        if got is None:
            raise SpecError(f"missing observed {key}")
        if got != value:
            raise SpecError(f"{key} mismatch: {got} != {value}")
    for field in ("step", "tokens_seen", "qat_bits", "qat_scale", "arch_config", "final_injected_value"):
        if observed.get(field) is None:
            raise SpecError(f"unverified field not read from checkpoint: {field}")


def check_arms(spec: dict, arms: dict) -> None:
    for name in REQUIRED_ARMS:
        if name not in arms:
            raise SpecError(f"missing required arm {name}")
    tol = spec["identity_tolerance"]["hook_full_vs_unpatched_max_abs_logit"]
    delta = arms["full_hook"].get("max_abs_logit_delta_vs_unpatched")
    if delta is None or not delta <= tol:
        raise SpecError(f"hook-full not identical to unpatched: {delta}")
    muted = arms["muted_at_final_injected_value"]
    if muted.get("injected_value") != arms["full_hook"].get("injected_value"):
        raise SpecError("muted arm not at the final injected value")
    ids = {name: [r["id"] for r in a["rows"]] for name, a in arms.items() if "rows" in a}
    ref = ids.get("full_hook")
    for name, got in ids.items():
        if got != ref:
            raise SpecError(f"row ids/order differ in arm {name}")


def paired_delta(full_rows: list[dict], muted_rows: list[dict], key: str, reps=2000, seed=0, conf=0.95) -> dict:
    """muted minus full per item, item-bootstrap interval. Rows need id and `key`."""
    if [r["id"] for r in full_rows] != [r["id"] for r in muted_rows]:
        raise SpecError("unpaired rows")
    d = [m[key] - f[key] for f, m in zip(full_rows, muted_rows)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(reps))
    lo = means[int((1 - conf) / 2 * reps)]
    hi = means[min(reps - 1, int((1 + conf) / 2 * reps))]
    return dict(n=len(d), mean=statistics.fmean(d), lo=lo, hi=hi)


def bpb(nats: float, utf8_bytes: int) -> float:
    import math
    if utf8_bytes <= 0:
        raise SpecError("non-positive byte count")
    return nats / (utf8_bytes * math.log(2))


def eos_by_label(rows: list[dict]) -> dict:
    """rows: id, label, eos_nats. Per-label mean next-token EOS NLL."""
    groups: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(r["label"], []).append(r["eos_nats"])
    return {k: dict(n=len(v), mean_eos_nats=statistics.fmean(v)) for k, v in sorted(groups.items())}
