#!/usr/bin/env python3
"""Owner-approved Ultra memory policy and conservative KV size accounting.

Size calculation only. This is NOT a measured N64 allocation or proof of
working external attention: no pack framing, alignment, metadata, DMA buffer,
cache index, flash block, transfer latency or quantization scales are counted.
"""
from dataclasses import dataclass

RDRAM_BYTES = 8 * 1024 * 1024
ROM_MODEL_BUDGET_BYTES = 64 * 1024 * 1024
HOT_CONTEXT_TOKENS = 256
PROVISIONAL_SAFETY_BYTES = 512 * 1024
PRIMARY_TOKENS_PER_SECOND = (1.0, 1.5)
STRETCH_TOKENS_PER_SECOND = 2.0
EFFECTIVE_HISTORY_CANDIDATES = (512, 1024, 2048, 4096)


@dataclass(frozen=True)
class KVGeometry:
    """Defaults match 2026-10-11 T64CSConfig, NOT the Q1 decoder."""
    groups: int = 1
    physical_layers: int = 4
    recurrent_loops: int = 3
    kv_heads: int = 2
    head_dim: int = 64
    bytes_per_scalar: int = 1  # hypothesis: INT8 K and INT8 V
    share_across_loops: bool = False

    def __post_init__(self):
        if min(self.groups, self.physical_layers, self.recurrent_loops,
               self.kv_heads, self.head_dim, self.bytes_per_scalar) <= 0:
            raise ValueError("positive geometry required")

    @property
    def bytes_per_token(self):
        virtual_layers = self.groups * self.physical_layers * (
            1 if self.share_across_loops else self.recurrent_loops
        )
        return virtual_layers * 2 * self.kv_heads * self.head_dim * self.bytes_per_scalar


def kv_tiers(geometry: KVGeometry, effective_tokens: int,
             *, hot_tokens: int = HOT_CONTEXT_TOKENS,
             warm_tokens: int = 512) -> dict:
    """Steady-state logical KV partition; no SD IO predictions."""
    if effective_tokens < 1 or hot_tokens < 1 or warm_tokens < 0:
        raise ValueError("invalid context budget")
    hot = min(effective_tokens, hot_tokens)
    warm = min(max(0, effective_tokens - hot), warm_tokens)
    cold = effective_tokens - hot - warm
    bpt = geometry.bytes_per_token
    return {
        "effective_tokens": effective_tokens,
        "resident_hot_tokens": hot,
        "warm_tokens": warm,
        "cold_tokens": cold,
        "kv_bytes_per_token": bpt,
        "rdram_hot_kv_bytes": hot * bpt,
        "external_warm_kv_bytes": warm * bpt,
        "external_cold_kv_bytes": cold * bpt,
        "total_logical_kv_bytes": effective_tokens * bpt,
        "safety_headroom_bytes": PROVISIONAL_SAFETY_BYTES,
        "classification": "ANALYTIC_INT8_KV_SIZE_ONLY",
    }
