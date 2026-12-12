"""Shared tiny fixtures for the CPU parity tests (no pytest plugins)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from trainer_core import config as C

TINY_ARCH = C.load_model("tiny")["arch"]


def tiny_res(**profile) -> C.Resolved:
    model = C.load_model("tiny")
    prof = C.load_profile("cpu")
    prof.update(profile)
    prof.setdefault("name", "cpu")
    return C.Resolved(model, prof)


def write_mix(tmp: Path, *, tokens: int = 400_000, vocab: int = 128, name: str = "s0") -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    data = rng.integers(0, vocab, size=tokens, dtype=np.uint16)
    p = tmp / f"{name}.bin"
    data.tofile(p)
    mix = tmp / "mix.json"
    mix.write_text(json.dumps([{"name": name, "path": str(p), "weight": 1.0}]))
    return mix


def pool(d: int = 16, hidden: int = 8, e: int = 4, seed: int = 0):
    from experiments.t64_quality.t64cs_hybrid import StreamedExpertPool
    torch.manual_seed(seed)
    p = StreamedExpertPool(d, hidden, e)
    with torch.no_grad():
        p.w_gate_up.normal_(0, 0.2)
        p.w_down.normal_(0, 0.2)
    return p
