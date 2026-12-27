"""Compass shared loss adapter (version compass-kd1): CE plus optional cached-teacher KD, additive to the stock trainer.

The stock `ranked_step` (pinned l1 package, distributed.py) owns backward, global clip, the dense and sparse
optimizer step and the routing-balance update, once per update. This adapter does not reimplement it. For one
update it calls the stock function unchanged, with two scoped substitutions that are removed in `finally`:

* `distributed.masked_ce` is replaced by a closure that calls the stock fused CE kernel and, for the primary
  logits only, adds `weight * KL(teacher || student)` from the cache. The matched KLM study instead
  mixes hard and projected soft CE and logs both unweighted means. Deep-supervision extras get CE only.
* `model.forward` is wrapped to count micro-batches, so the closure knows which cache rows it is looking at.

The sum is divided by the global valid-target count inside the stock function, so KD and CE share one denominator.
No library file is edited. With KD off (weight 0) and no overlap prefix the stock function is called with the
original rows array: the update is bit-identical to the unmodified path.

Targets: CE mask = data mask with the first `overlap_prefix` columns cleared (a copy; stored rows are never
rewritten). KD mask = that mask AND the cache's teacher mask. Both counts are reported.
"""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .kd_cache import TeacherCache
from .kd_loss import KDOptions, kd_sum, partition_ce
from .kd_packing import CONTRACTS, MATCHED, N1DATA, policies_for

from .kd_identity import (CANONICAL_FIELDS, CLAMPS, END_SENTINEL, VERSION, canonical_config_sha256,  # noqa: F401,E402
                          check_resolved_switches)  # noqa: F401,E402
KEYS = ("weight", "temperature", "renorm_topk", "overlap_prefix", "context_policy", "cache_dir",
        "cache_manifest_sha256", "teacher_sha256", "tokenizer_sha256", "teacher_checkpoint", "vocab", "packing", "carry", "clamp")
METRIC_KEYS = ("ce_loss", "kd_loss", "kd_targets", "kd_cache_row0", "kd_chunk_sha256")


@dataclass(frozen=True)
class KDConfig:
    weight: float = 0.0
    temperature: float = 1.0
    renorm_topk: bool = False
    overlap_prefix: int = 0
    context_policy: str | None = None      # default: the only policy of the packing contract
    cache_dir: str | None = None
    cache_manifest_sha256: str | None = None
    teacher_sha256: str | None = None
    tokenizer_sha256: str | None = None
    teacher_checkpoint: str | None = None
    vocab: int | None = None            # checked against the model embedding at start
    carry: int = 0                      # packer carry the data was built with (0 = matched non-overlap, 32 = carried); identity only
    clamp: float = 0.1                  # recipe T64_ROUTE_CLAMP, checked against resolved env and included in identity
    packing: str = N1DATA               # row contract of the data: n1data_pack_rows (default) or legacy_rows_of

    def __post_init__(self):
        KDOptions(self.weight, self.temperature, self.renorm_topk)       # finite / T / renorm rules
        if self.packing not in CONTRACTS:
            raise ValueError(f"unknown packing contract {self.packing!r}")
        if self.context_policy is None:
            object.__setattr__(self, "context_policy", policies_for(self.packing)[0])
        if self.context_policy not in policies_for(self.packing):
            raise ValueError(f"context policy {self.context_policy!r} is not allowed with packing {self.packing!r}")
        if not isinstance(self.overlap_prefix, int) or isinstance(self.overlap_prefix, bool) or self.overlap_prefix < 0:
            raise ValueError("overlap_prefix must be a non-negative integer")
        if isinstance(self.carry, bool) or not isinstance(self.carry, int) or not 0 <= self.carry <= 32:
            raise ValueError("carry must be an integer in [0, 32]")
        if isinstance(self.clamp, bool) or self.clamp not in CLAMPS:
            raise ValueError(f"clamp must be one of {CLAMPS} (the recipe T64_ROUTE_CLAMP)")
        if self.packing == MATCHED and (self.carry or self.overlap_prefix or self.renorm_topk
                                        or self.temperature != 1 or not 0 < self.weight < 1):
            raise ValueError("Matched KLM uses a convex T=1 mix with the tail and no carry")
        if self.packing == N1DATA and self.overlap_prefix:
            # Prepacked rows carry their own overlap, already unsupervised. Clearing a fixed count on every row
            # would also clear document starts.
            raise ValueError("overlap_prefix must be 0 for prepacked rows; supervision comes only from the packer mask")
        if self.weight > 0 and not all((self.cache_dir, self.cache_manifest_sha256, self.teacher_sha256,
                                        self.tokenizer_sha256, self.vocab)):
            raise ValueError("KD on needs cache_dir, cache_manifest_sha256, teacher_sha256, tokenizer_sha256 and vocab")

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        if raw.pop("version", VERSION) != VERSION:
            raise ValueError(f"KD config version is not {VERSION}")
        unknown = set(raw) - set(KEYS)
        if unknown:
            raise ValueError(f"unknown KD config keys: {sorted(unknown)}")
        return cls(**raw)

    @property
    def options(self):
        return KDOptions(self.weight, self.temperature, self.renorm_topk)


def check_resolved_distillation(resolved, kd):
    """Both ways: a KD run must be declared in resolved.json (and so in the run ID); a declared KD must be run."""
    if kd is not None:
        check_resolved_switches(resolved, packing=kd.config.packing, carry=kd.config.carry, clamp=kd.config.clamp)
    declared = (resolved.get("distillation") or {}).get("config_sha256")
    actual = kd.config_sha256 if kd is not None and kd.on else None
    if actual is not None and declared != actual:
        raise ValueError(f"resolved distillation.config_sha256 {declared!r} differs from the KD config {actual}")
    if actual is None and declared is not None:
        raise ValueError("resolved.json declares a KD config but the run has KD off or omitted")


class KDStep:
    def __init__(self, config: KDConfig, *, context, global_rows, data_manifest_sha, data_train_sha, min_rows):
        self.config = config
        if config.overlap_prefix >= context:
            raise ValueError("overlap_prefix must be shorter than the context")
        self.cache = None
        if config.weight > 0:
            self.cache = TeacherCache(
                config.cache_dir, manifest_sha256=config.cache_manifest_sha256, expected_context=context,
                expected_data_manifest=data_manifest_sha, expected_train_sha=data_train_sha,
                expected_tokenizer_sha=config.tokenizer_sha256, expected_global_rows=global_rows,
                expected_vocab=config.vocab, min_rows=min_rows, expected_teacher_sha256=config.teacher_sha256,
                expected_context_policy=config.context_policy, expected_packing_contract=config.packing,
                teacher_checkpoint=config.teacher_checkpoint)
        self.on = self.cache is not None
        self.config_sha256 = canonical_config_sha256(
            version=VERSION, cache_manifest_sha256=config.cache_manifest_sha256, teacher_sha256=config.teacher_sha256,
            weight=config.weight, temperature=config.temperature, renorm_topk=config.renorm_topk,
            topk=self.cache.topk, context_policy=config.context_policy, packing=config.packing,
            overlap_prefix=config.overlap_prefix, carry=config.carry, clamp=config.clamp) if self.on else None
        self.last_chunk_sha = None

    # --- identity and resume --------------------------------------------------
    def identity(self):
        c = self.config
        out = dict(version=VERSION, weight=c.weight, temperature=c.temperature, renorm_topk=c.renorm_topk,
                   overlap_prefix=c.overlap_prefix, context_policy=c.context_policy,
                   packing=c.packing, carry=c.carry, clamp=c.clamp, config_sha256=self.config_sha256)
        if self.on:
            out["cache"] = self.cache.identity(c.weight, c.temperature, c.renorm_topk)
        return out

    def accept(self, data):
        """One-off acceptance of the cache against the training data (call at start and at resume)."""
        return self.cache.accept(data) if self.on else None

    def checkpoint_state(self, cursor, rows_per_update, data):
        """Cache cursor and a digest of the chunk the next update will read."""
        if not self.on:
            return dict(cursor=int(cursor))
        end = self.cache.rows                   # the cache boundary decides; never read past it
        if cursor < 0 or cursor > len(data) or cursor > end:
            raise ValueError(f"cursor {cursor} outside cache [0, {end}] / data [0, {len(data)}]")
        if cursor == end:
            return dict(cursor=int(cursor), next_chunk_sha256=END_SENTINEL(end))
        rows = np.array(data[cursor:cursor + rows_per_update])
        return dict(cursor=int(cursor), next_chunk_sha256=self._digest(self.cache.chunk(cursor, rows)))

    def check_resume(self, saved, cursor, rows_per_update, data):
        if saved != self.checkpoint_state(cursor, rows_per_update, data):
            raise RuntimeError("KD cache cursor or next teacher chunk differs from the checkpoint")

    @staticmethod
    def _digest(chunk):
        h = hashlib.sha256()
        for part in chunk:
            h.update(part.numpy().tobytes())
        return h.hexdigest()

    # --- one update -------------------------------------------------------------
    def effective_rows(self, rows):
        """Rows with the context-only prefix excluded from every target. A copy; `rows` is never changed."""
        p = self.config.overlap_prefix
        if not p:
            return rows
        eff = np.array(rows)
        eff[:, 4, :p] = 0
        return eff

    def step(self, lib, model, dense, sparse, params, rows, micro, step, device, cursor, lr, *, backward=None):
        eff = self.effective_rows(rows)
        stock = lib.distributed.ranked_step
        kwargs = dict(backward=backward) if backward is not None else {}
        if not self.on:
            return stock(model, dense, sparse, params, eff, micro, step, device, 0, 1, None, lr=lr, **kwargs)
        chunk = self.cache.chunk(cursor, rows)                     # validated against the stored rows
        idx, q, tail, tmask = chunk
        kd_mask = torch.as_tensor(eff[:, 4] != 0).long() * tmask
        starts = [f for f in range(0, len(eff), micro) if eff[f:f + micro, 4].any()]
        state = dict(chunk=-1, call=0)
        kd_total = torch.zeros((), device=device)
        options = self.config.options
        mixed = self.config.packing == MATCHED
        if mixed:
            hard_total = torch.zeros((), device=device)
        dist = lib.distributed
        stock_ce = dist.masked_ce
        had_forward = "forward" in model.__dict__
        base_forward = model.forward

        def forward(*args, **kwargs):
            state["chunk"] += 1
            state["call"] = 0
            return base_forward(*args, **kwargs)

        def masked_ce(logits, y, mask):
            ce = stock_ce(logits, y, mask)
            primary = state["call"] == 0
            state["call"] += 1
            if not primary:
                return ce
            sl = slice(starts[state["chunk"]], starts[state["chunk"]] + micro)
            rows_here = idx[sl].shape[0]
            parts = (logits.reshape(rows_here, -1, logits.shape[-1]), idx[sl].to(device), q[sl].to(device),
                     tail[sl].to(device), kd_mask[sl].to(device))
            if mixed:
                hard_total.add_(ce.detach())
                soft = partition_ce(*parts)
                kd_total.add_(soft.detach())
                return (1 - options.weight) * ce + options.weight * soft
            kd = kd_sum(*parts, options)
            kd_total.add_(kd.detach())
            return ce + kd

        model.forward = forward
        dist.masked_ce = masked_ce
        try:
            metrics = stock(model, dense, sparse, params, eff, micro, step, device, 0, 1, None, lr=lr, **kwargs)
        finally:
            dist.masked_ce = stock_ce
            if had_forward:
                model.forward = base_forward
            else:
                del model.forward
        if metrics is None:
            return None
        count = metrics["valid_targets"]
        kd_loss = float(kd_total) / count
        if not math.isfinite(kd_loss):
            raise FloatingPointError(f"nonfinite KD loss at update {step}")
        self.last_chunk_sha = self._digest(chunk)
        metrics.update(ce_loss=float(hard_total) / count if mixed else metrics["loss"] - kd_loss,
                       kd_loss=kd_loss, kd_targets=int(kd_mask.sum()),
                       kd_cache_row0=int(cursor), kd_chunk_sha256=self.last_chunk_sha)
        return metrics
