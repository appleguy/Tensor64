"""Trainer-side offline top-k KD (plan B v2, docs/research_notes/2026-10-22_kd_first_plan_v2.md).

A KD cache is a directory written by experiments/teacher_transfer_v1/kd_cache_v1.py from a window RECORD that the
trainer itself produced (train_t64cs.py --kd-record DIR): one entry per micro-batch draw, in draw order.
  x.npy      uint16 [Nb, B, S]   student input windows (padded with the sampler's pad id)
  y_len.npy  uint16 [Nb, B]      number of real input positions per row
  sha.npy    uint8  [Nb, 8]      first 8 bytes of sha256(x[i].tobytes()) (replay contract)
  topi.npy   uint16 [Nb, B, S, K] student ids of the teacher's top-K inside the exact-mapped slice
  topl.npy   float16 [Nb, B, S, K] teacher log-probs of the projected target, descending
  tail.npy   float16 [Nb, B, S]    1 - sum(exp(topl)): target mass outside the stored top-K
  valid.npy  uint8  [Nb, B, S]   1 where the teacher target exists
  meta.json
The KD trainer draws from the sampler as usual and checks the hash of every micro-batch against the cache, so a data-stream
mismatch fails loudly instead of silently training on misaligned targets.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def micro_sha(x_u16: np.ndarray) -> bytes:
    return hashlib.sha256(np.ascontiguousarray(x_u16, dtype=np.uint16).tobytes()).digest()[:8]


class KDCache:
    def __init__(self, root, batch_size: int, seq_len: int):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        if self.meta["B"] != batch_size or self.meta["S"] != seq_len:
            raise ValueError(f"KD cache shape B={self.meta['B']} S={self.meta['S']} != trainer micro-batch {batch_size} x {seq_len}")
        self.sha = np.load(self.root / "sha.npy", mmap_mode="r")
        self.topi = np.load(self.root / "topi.npy", mmap_mode="r")
        self.topl = np.load(self.root / "topl.npy", mmap_mode="r")
        self.tail = np.load(self.root / "tail.npy", mmap_mode="r")
        self.valid = np.load(self.root / "valid.npy", mmap_mode="r")
        self.n_micro = self.sha.shape[0]

    def get(self, idx: int, x: torch.Tensor):
        """x: the sampler's [B, S] input tensor for micro-batch draw `idx`. Returns (topi long, q float, tail float, valid bool) on x.device;
        q are the teacher's top-K probabilities (NOT renormalised) and q.sum(-1) + tail == 1."""
        if idx >= self.n_micro:
            raise IndexError(f"KD cache has {self.n_micro} micro-batches, draw {idx} requested")
        if micro_sha(x.detach().to("cpu").numpy().astype(np.uint16)) != bytes(self.sha[idx]):
            raise ValueError(f"KD cache replay mismatch at micro-batch {idx}: the trainer's data stream differs from the recorded one")
        dev = x.device
        topi = torch.from_numpy(np.asarray(self.topi[idx]).astype(np.int64)).to(dev)
        topl = torch.from_numpy(np.asarray(self.topl[idx]).astype(np.float32)).to(dev)
        valid = torch.from_numpy(np.asarray(self.valid[idx]).astype(bool)).to(dev)
        q = torch.exp(topl).masked_fill(~valid[..., None], 0.0)
        tail = torch.from_numpy(np.asarray(self.tail[idx]).astype(np.float32)).to(dev)
        return topi, q, tail, valid


def _bucket_log_probs(lg, topi):
    """Compute the complement directly: 1-sum(top-p) loses tail gradients near 1."""
    lse = torch.logsumexp(lg, dim=-1)
    got = lg.gather(-1, topi) - lse[..., None]
    if topi.shape[-1] == lg.shape[-1]:
        log_tail = torch.zeros_like(lse)  # full vocabulary; a valid target has zero tail
    else:
        outside = lg.scatter(-1, topi, float("-inf"))
        log_tail = torch.logsumexp(outside, dim=-1) - lse
    return got, log_tail


def kd_term(logits: torch.Tensor, y: torch.Tensor, topi: torch.Tensor, q: torch.Tensor, tail: torch.Tensor,
            valid: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the student's full-vocab softmax to the teacher target with a tail bucket (no renormalisation of the
    top-K, the bias Sparse Logit Sampling reports): -sum_i q_i log p_s(i) - tail * log(1 - sum_{i in topK} p_s(i)). Mean over valid
    labelled positions. Differs from the full KL only by the teacher-entropy constant and the top-K truncation of the within-tail
    distribution."""
    lg = logits.float()
    got, log_tail = _bucket_log_probs(lg, topi)
    per = -(q * got).sum(-1) - tail * log_tail
    mask = valid & (y != -100)
    if not bool(mask.any()):
        return lg.sum() * 0.0
    return per[mask].mean()


def kd_mixed_loss(logits: torch.Tensor, y: torch.Tensor, topi: torch.Tensor, q: torch.Tensor, tail: torch.Tensor,
                  valid: torch.Tensor, lam: float):
    """Per-labelled-position mixture for partially aligned teachers: loss_i = (1 - lam*m_i) * CE_i + lam*m_i * KD_i, averaged over ALL
    labelled positions, m_i = valid_i & labelled_i. Unaligned/invalid positions are pure CE and effective KD strength does not
    change with coverage (the global (1-lam)*CE + lam*mean(valid KD) form does both). Returns (loss, kd_mean_over_valid, mask_coverage)."""
    lg = logits.float()
    lse = torch.logsumexp(lg, dim=-1)
    lab = y != -100
    safe_y = torch.where(lab, y, torch.zeros_like(y))
    ce = lse - lg.gather(-1, safe_y[..., None]).squeeze(-1)
    got, log_tail = _bucket_log_probs(lg, topi)
    kd = -(q * got).sum(-1) - tail * log_tail
    m = (valid & lab).to(lg.dtype)
    n = lab.sum().clamp(min=1).to(lg.dtype)
    loss = ((((1.0 - lam * m) * ce + lam * m * kd) * lab.to(lg.dtype)).sum()) / n
    nm = m.sum()
    kd_mean = (kd * m).sum() / nm.clamp(min=1.0)
    return loss, kd_mean, nm / n
