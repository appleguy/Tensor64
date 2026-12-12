"""One model config, one card profile, one resolved plan.

A model change is a new configs/model_*.json. A card change is a new
configs/profile_*.json. Neither requires a new trainer file.

The effective batch (tokens per optimizer step) lives in the model recipe and is
fixed. Accumulation is derived from it and the card's microbatch, so changing
cards cannot change the recipe silently; a profile that cannot divide the step
exactly is rejected.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "configs"

# Arch fields that change kernel shapes. A winner is keyed on these, so a new
# model shape never inherits a benchmark from a different one.
SHAPE_FIELDS = ("d_model", "n_heads", "n_kv_heads", "head_dim", "n_groups",
                "n_physical_layers", "loops", "shared_ffn_hidden", "num_experts",
                "expert_ffn_hidden", "top_k", "capacity_factor", "vocab_size")

PROFILE_DEFAULTS = {
    "device": "cpu", "microbatch": 1, "compile": False,
    "compile_mode": "max-autotune-no-cudagraphs", "engram_device": None,
    "gpu_uuid": None, "cuda_cap_mib": 0, "clocks": {}, "power_w": None, "notes": "",
}


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _hash(obj, n=16) -> str:
    return hashlib.sha256(_canon(obj).encode()).hexdigest()[:n]


def deep_merge(base: dict, patch: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read(path, prefix: str | None = None) -> dict:
    p = Path(path)
    cands = [p] if p.is_absolute() else [p, CONFIG_DIR / p, CONFIG_DIR / p.with_suffix(".json").name]
    if prefix:
        cands.append(CONFIG_DIR / f"{prefix}_{p.stem}.json")
    for c in cands:
        if c.exists() and c.is_file():
            return json.loads(c.read_text())
    raise FileNotFoundError(f"config {path!r} not found (tried {[str(c) for c in cands]})")


def load_model(ref) -> dict:
    d = _read(ref, "model")
    if "arch" not in d:
        raise ValueError("model config needs an 'arch' block")
    d.setdefault("name", Path(ref).stem)
    d.setdefault("recipe", {})
    return d


def load_profile(ref) -> dict:
    d = _read(ref, "profile")
    d.setdefault("name", Path(ref).stem)
    prof = dict(PROFILE_DEFAULTS)
    prof.update(d)
    if prof["device"] not in ("cpu", "cuda"):
        raise ValueError(f"profile device must be cpu or cuda, got {prof['device']!r}")
    return prof


class Resolved:
    """Resolved config for one (model, profile) pair plus optional overrides."""

    def __init__(self, model: dict, profile: dict, overrides: dict | None = None):
        overrides = overrides or {}
        self.model_name = model["name"]
        self.profile = profile
        self.arch = deep_merge(model["arch"], overrides.get("arch", {}))
        self.recipe = deep_merge(model["recipe"], overrides.get("recipe", {}))
        # loops_per_group is a derived convenience in the historical ARCH dicts.
        if self.arch.get("loops_per_group") and "loops" not in overrides.get("arch", {}):
            self.arch["loops"] = max(self.arch["loops_per_group"])
        self.vocab = int(self.arch.get("vocab_size") or self.recipe.get("vocab_size") or 2048)
        self.ctx = int(self.recipe.get("ctx") or self.arch["max_seq_len"])
        if self.ctx > int(self.arch["max_seq_len"]):
            raise ValueError("recipe.ctx exceeds arch.max_seq_len")
        self.tokens_per_step = int(self.recipe["tokens_per_step"])
        self.microbatch = int(profile["microbatch"])
        per_micro = self.microbatch * self.ctx
        if per_micro <= 0 or self.tokens_per_step % per_micro:
            raise ValueError(
                f"profile {profile['name']!r}: tokens_per_step {self.tokens_per_step} is not "
                f"divisible by microbatch*ctx {self.microbatch}*{self.ctx}={per_micro}; "
                "fix microbatch, ctx or the recipe's tokens_per_step")
        self.accum = self.tokens_per_step // per_micro
        self.shape_key = _hash({k: self.arch.get(k) for k in SHAPE_FIELDS}, 10)
        self.config_hash = _hash({"arch": self.arch, "recipe": self.recipe, "ctx": self.ctx}, 16)
        self.profile_hash = _hash(profile, 8)

    @property
    def card(self) -> str:
        return self.profile["name"]

    def shape(self) -> dict:
        return {k: self.arch.get(k) for k in SHAPE_FIELDS}

    def summary(self) -> dict:
        return {"model": self.model_name, "profile": self.card, "config_hash": self.config_hash,
                "profile_hash": self.profile_hash, "shape_key": self.shape_key,
                "tokens_per_step": self.tokens_per_step, "microbatch": self.microbatch,
                "accum": self.accum, "ctx": self.ctx, "vocab": self.vocab,
                "device": self.profile["device"], "compile": self.profile["compile"],
                "compile_mode": self.profile["compile_mode"],
                "clocks": self.profile["clocks"], "power_w": self.profile["power_w"]}


def torch_tag() -> str:
    import torch
    v = torch.__version__.split("+")[0].split(".")
    return ".".join(v[:2])


def winner_path(shape_key: str, card: str, torch_version: str | None = None) -> Path:
    return HERE / "winners" / f"{shape_key}-{card}-torch{torch_version or torch_tag()}.json"
