"""Kernel registry: named operations, each with a reference version and fast
versions that declare the shape/device they need.

Resolution order for an op:
  1. an explicit pin (``--pin op=variant``),
  2. the recipe's ``kernel_defaults`` (or the code default: uncapped expert
     dispatch for top-1 routing, the owner's order),
  3. the saved winner for (model shape, card, torch version), when adopted,
  4. the reference version.
A variant whose declared requirement fails falls back to the reference; the
reason is recorded in ``run_meta.json``. Nothing is patched at import time and
nothing is benchmarked at launch.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import config as C

OPS = ("expert_dispatch", "cross_entropy", "engram_lookup", "sparse_adam",
       "muon", "attention")


@dataclass(frozen=True)
class Needs:
    """Declared requirement of a fast variant. Empty = applies everywhere."""
    device: tuple = ("cpu", "cuda")
    top_k: Optional[int] = None
    min_torch: Optional[tuple] = None
    backend: Optional[str] = None       # e.g. "sdpa_gqa"
    compile: Optional[bool] = None      # True: only with torch.compile; False: only without

    def check(self, shape: dict, torch_version: str) -> tuple[bool, str]:
        dev = shape.get("device", "cpu")
        dev = "cuda" if str(dev).startswith("cuda") else str(dev)
        if dev not in self.device:
            return False, f"needs device {self.device}, got {dev}"
        if self.top_k is not None and shape.get("top_k") != self.top_k:
            return False, f"needs top_k={self.top_k}, got {shape.get('top_k')}"
        if self.min_torch is not None:
            have = tuple(int(x) for x in torch_version.split(".")[:2])
            if have < self.min_torch:
                return False, f"needs torch>={'.'.join(map(str, self.min_torch))}, got {torch_version}"
        if self.compile is not None and bool(shape.get("compile")) != self.compile:
            return False, f"needs compile={self.compile}, got {bool(shape.get('compile'))}"
        return True, ""


@dataclass(frozen=True)
class Variant:
    op: str
    name: str
    fn: Callable
    needs: Needs = field(default_factory=Needs)
    note: str = ""

    @property
    def is_reference(self) -> bool:
        return self.name == "reference"


class Registry:
    def __init__(self):
        self._ops: Dict[str, List[Variant]] = {op: [] for op in OPS}

    def add(self, variant: Variant) -> Variant:
        if variant.op not in self._ops:
            raise ValueError(f"unknown op {variant.op!r}")
        if any(v.name == variant.name for v in self._ops[variant.op]):
            raise ValueError(f"duplicate variant {variant.op}/{variant.name}")
        self._ops[variant.op].append(variant)
        return variant

    def variants(self, op: str) -> List[Variant]:
        return list(self._ops[op])

    def get(self, op: str, name: str) -> Variant:
        for v in self._ops[op]:
            if v.name == name:
                return v
        raise KeyError(f"no variant {name!r} for op {op!r}; have "
                       f"{[v.name for v in self._ops[op]]}")

    def reference(self, op: str) -> Variant:
        return self.get(op, "reference")

    def choose(self, op: str, shape: dict, *, pin: Optional[str] = None,
               winner: Optional[str] = None, torch_version: str = "0.0") -> tuple[Variant, str]:
        """Return (variant, reason). Falls back to the reference, never raises for fit."""
        for name, why in ((pin, "pinned"), (winner, "winner")):
            if not name:
                continue
            try:
                v = self.get(op, name)
            except KeyError:
                return self.reference(op), f"{why} {name!r} not registered; reference"
            ok, reason = v.needs.check(shape, torch_version)
            if not ok:
                return self.reference(op), f"{why} {name!r} does not apply ({reason}); reference"
            return v, f"{why} {name!r}"
        return self.reference(op), "reference (no saved winner)"


REGISTRY = Registry()
_LOADED = False


def _load_kernels():
    global _LOADED
    if _LOADED:
        return
    from .kernels import attention, cross_entropy, dispatch, engram, muon, sparse_adam
    for mod in (dispatch, cross_entropy, engram, sparse_adam, muon, attention):
        mod.register(REGISTRY)
    _LOADED = True


def load_winners(shape_key: str, card: str, torch_version: str | None = None,
                 path: Path | None = None) -> dict:
    p = path or C.winner_path(shape_key, card, torch_version)
    if not p.exists():
        return {}
    return json.loads(p.read_text()).get("ops", {})


def save_winners(shape_key: str, card: str, ops: dict, *, meta: dict | None = None,
                 torch_version: str | None = None, path: Path | None = None) -> Path:
    p = path or C.winner_path(shape_key, card, torch_version)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"shape_key": shape_key, "card": card, "torch": C.torch_tag(),
               "saved": meta or {}, "ops": ops}
    p.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    return p


# Ops a winner may switch on by default only when the model recipe adopts them.
# Everything else is reference until pinned or adopted: Muon, GQA SDPA and the
# fused/chunked cross-entropy stay staged options (Sol's platform check).
STAGED_OPS = ("muon", "attention", "cross_entropy")

# Code defaults that apply to every run unless the recipe overrides them in
# `kernel_defaults` or the run pins another variant. The owner's order is to
# train with no expert capacity cap; the capped `fast` kernel and the historical
# reference remain selectable for comparison (`--pin expert_dispatch=fast`).
DEFAULT_KERNELS = {"expert_dispatch": "nocap"}


def resolve_plan(res: "C.Resolved", *, pins: dict | None = None,
                 winner_dir: Path | None = None, torch_version: str | None = None,
                 adopt: list[str] | None = None) -> dict:
    """Resolve every op for this run. Returns {op: {variant, name, reason}}.

    A saved winner is used for an op only when the recipe's ``adopt_kernels``
    lists it (or ``adopt`` is passed, or the op is pinned). Staged ops stay on
    the reference otherwise, and the reason says so.
    """
    _load_kernels()
    tv = torch_version or C.torch_tag()
    winners = {}
    if winner_dir is not None:
        p = Path(winner_dir) / f"{res.shape_key}-{res.card}-torch{tv}.json"
        if p.exists():
            winners = json.loads(p.read_text()).get("ops", {})
    else:
        winners = load_winners(res.shape_key, res.card, tv)
    shape = dict(res.shape())
    shape.update(device=res.profile["device"], compile=bool(res.profile.get("compile")))
    adopted = set(res.recipe.get("adopt_kernels", []) if adopt is None else adopt)
    defaults = {}
    if int(res.arch.get("top_k", 1)) == 1:
        defaults.update(DEFAULT_KERNELS)
    defaults.update(res.recipe.get("kernel_defaults") or {})
    plan = {}
    for op in OPS:
        entry = winners.get(op) or {}
        pin = (pins or {}).get(op)
        default = defaults.get(op)
        if pin:
            variant, reason = REGISTRY.choose(op, shape, pin=pin, torch_version=tv)
        elif default:
            variant, reason = REGISTRY.choose(op, shape, pin=default, torch_version=tv)
            if reason.startswith("pinned"):
                reason = "default" + reason[len("pinned"):]
            if op == "expert_dispatch" and variant.name == "nocap":
                reason += " (uncapped; --pin expert_dispatch=fast for capped)"
        else:
            winner = entry.get("choice") if op in adopted else None
            variant, reason = REGISTRY.choose(
                op, shape, winner=winner, torch_version=tv)
            if winner is None and entry.get("choice"):
                reason = f"saved winner {entry['choice']!r} not adopted ({op} is opt-in); reference"
        plan[op] = {"variant": variant, "name": variant.name, "reason": reason}
    return plan


def plan_summary(plan: dict) -> dict:
    return {op: {"name": e["name"], "reason": e["reason"]} for op, e in plan.items()}
