#!/usr/bin/env python3
"""Exact causal tiled-attention oracle for Tensor64's tiered-KV experiments.

HOST NUMERICAL REFERENCE ONLY. Segment data is held in NumPy arrays; storage
latency, asynchronous SC64 commands, transfer overlap and RSP execution are
not implemented or measured here. Deliberately use float64 accumulators so
we can isolate IO/tiling correctness before fixed-point quantization tests.
"""
from dataclasses import dataclass, field
from math import sqrt
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class KVSegment:
    """Absolute token interval [start, start+len(k)), per-token GQA K/V."""
    tier: str  # "hot", "warm", or "cold"
    start: int
    k: np.ndarray  # [tokens, kv_heads, head_dim]
    v: np.ndarray  # [tokens, kv_heads, head_dim]


@dataclass
class IOStats:
    """Logical bytes read, not physical transactions or measured IO time."""
    tile_reads: dict = field(default_factory=lambda: {"hot": 0, "warm": 0, "cold": 0})
    kv_bytes_read: dict = field(default_factory=lambda: {"hot": 0, "warm": 0, "cold": 0})
    peak_tile_kv_bytes: int = 0


def _validate(q: np.ndarray, segments: Sequence[KVSegment], positions: Sequence[int]) -> None:
    if q.ndim != 3 or not segments or len(positions) != len(q):
        raise ValueError("expected q=[queries, heads, dim], segments and query positions")
    if any(a not in ("hot", "warm", "cold") for a in (s.tier for s in segments)):
        raise ValueError("unknown storage tier")
    if not np.all(np.isfinite(q)):
        raise ValueError("nonfinite Q")
    next_start = segments[0].start
    h_kv = segments[0].k.shape[1]
    if h_kv == 0 or q.shape[1] % h_kv != 0:
        raise ValueError("query heads must be a multiple of KV heads")
    for seg in segments:
        if seg.start != next_start or seg.start < 0:
            raise ValueError("segments must be nonempty, contiguous and increasing")
        if seg.k.ndim != 3 or seg.k.shape != seg.v.shape or seg.k.shape[0] == 0:
            raise ValueError("invalid KV segment shape")
        if seg.k.shape[1:] != (h_kv, q.shape[2]):
            raise ValueError("KV head count or head dimension mismatch")
        if not np.all(np.isfinite(seg.k)) or not np.all(np.isfinite(seg.v)):
            raise ValueError("nonfinite KV")
        next_start += seg.k.shape[0]
    if any(p < segments[0].start or p >= next_start for p in positions):
        raise ValueError("query positions outside supplied KV coverage")


def full_causal_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray,
    positions: Sequence[int], *, key_start: int = 0,
) -> np.ndarray:
    """Independent, materialized-softmax reference for GQA/MQA."""
    seg = KVSegment("hot", key_start, k, v)
    _validate(q, [seg], positions)
    out = np.empty_like(q, dtype=np.float64)
    t = np.arange(k.shape[0]) + key_start
    kv_heads = k.shape[1]
    queries_per_kv = q.shape[1] // kv_heads
    for j, pos in enumerate(positions):
        valid = t <= pos
        for head in range(q.shape[1]):
            kvh = head // queries_per_kv
            score = k[valid, kvh, :].astype(np.float64) @ q[j, head].astype(np.float64) / sqrt(q.shape[-1])
            w = np.exp(score - np.max(score))
            out[j, head] = (w @ v[valid, kvh, :].astype(np.float64)) / np.sum(w)
    return out


def tiled_causal_attention(
    q: np.ndarray, segments: Sequence[KVSegment], positions: Sequence[int],
    *, tile_tokens: int = 64, stats: IOStats | None = None,
) -> np.ndarray:
    """Online-softmax causal attention, tiled across logical storage tiers.

    Every required historical key is visited, so full-context mode may incur
    linear cold-storage traffic. The caller chooses fast hot-only versus full
    historical segments; this function never silently substitutes a summary.
    """
    if tile_tokens < 1:
        raise ValueError("tile_tokens must be positive")
    _validate(q, segments, positions)
    out = np.empty_like(q, dtype=np.float64)
    kv_heads = segments[0].k.shape[1]
    queries_per_kv = q.shape[1] // kv_heads
    stats = stats if stats is not None else IOStats()
    for j, pos in enumerate(positions):
        for kvh in range(kv_heads):
            # Reuse each fetched KV tile for all GQA query heads mapped to it.
            # This models IO-efficient head grouping rather than one SD read/head.
            first = kvh * queries_per_kv
            last = first + queries_per_kv
            queries = q[j, first:last].astype(np.float64)
            maximum = np.full(queries_per_kv, -np.inf, dtype=np.float64)
            denom = np.zeros(queries_per_kv, dtype=np.float64)
            numer = np.zeros((queries_per_kv, q.shape[-1]), dtype=np.float64)
            for seg in segments:
                if seg.start > pos:
                    break
                visible = min(seg.k.shape[0], pos - seg.start + 1)
                for begin in range(0, visible, tile_tokens):
                    end = min(begin + tile_tokens, visible)
                    keys = seg.k[begin:end, kvh].astype(np.float64)
                    values = seg.v[begin:end, kvh].astype(np.float64)
                    scores = keys @ queries.T / sqrt(q.shape[-1])
                    new_max = np.maximum(maximum, np.max(scores, axis=0))
                    alpha = np.zeros(queries_per_kv, dtype=np.float64)
                    valid = np.isfinite(maximum)
                    alpha[valid] = np.exp(maximum[valid] - new_max[valid])
                    weights = np.exp(scores - new_max[None, :])
                    numer = alpha[:, None] * numer + weights.T @ values
                    denom = alpha * denom + weights.sum(axis=0)
                    maximum = new_max
                    bytes_read = (end - begin) * 2 * q.shape[-1] * seg.k.dtype.itemsize
                    stats.tile_reads[seg.tier] += 1
                    stats.kv_bytes_read[seg.tier] += bytes_read
                    stats.peak_tile_kv_bytes = max(stats.peak_tile_kv_bytes, bytes_read)
            out[j, first:last] = numer / denom[:, None]
    return out


def split_tiers(k: np.ndarray, v: np.ndarray, *, hot_tokens: int = 256,
                warm_tokens: int = 512) -> list[KVSegment]:
    """Create an illustrative absolute-time partition, not a physical store."""
    if hot_tokens < 1 or warm_tokens < 0 or k.shape != v.shape or k.ndim != 3:
        raise ValueError("invalid cache dimensions")
    total = len(k)
    hot_begin = max(0, total - hot_tokens)
    warm_begin = max(0, hot_begin - warm_tokens)
    segs = []
    if warm_begin:
        segs.append(KVSegment("cold", 0, k[:warm_begin], v[:warm_begin]))
    if hot_begin > warm_begin:
        segs.append(KVSegment("warm", warm_begin, k[warm_begin:hot_begin], v[warm_begin:hot_begin]))
    segs.append(KVSegment("hot", hot_begin, k[hot_begin:], v[hot_begin:]))
    return segs
