#!/usr/bin/env python3
"""Lane-sum signature transform of the production ScaledGemv_Batch kernel (source of truth for generate.py and predict_pipe.py).

Production text is never edited.  Two transforms of `benchmarks/n64/kernels/rsp_scaled_i4.S`:
  variant_macro()    unpack_preloaded with constants v25-v27 merged into v24 lanes e1-e3 (element broadcast, 0 clk in Pipe)
                     and ONE `vaddc` per vand/vmudl quad (placement P2 of codesign/event_sim/weight_check_price_v1.py);
  merged_macro()     the merged-constant macro WITHOUT the vaddc (isolates the cost of the merge itself).
Accumulator mapping of placement P2 (macro slot k = 0..3 holds the vector in v03/v07/v11/v15):
  slot 0 (v03) -> v25,  slot 1 (v07) -> v26,  slot 2 (v11) -> v27,  slot 3 (v15) -> v26.
A tile's 64 weight vectors (1,024 B, vector index n = 4 * macro + slot) therefore give, lane-wise mod 2^16:
  v25 = sum over n % 4 == 0,  v26 = sum over n % 4 in {1, 3},  v27 = sum over n % 4 == 2.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from codesign.event_sim import weight_check_price_v1 as price  # noqa: E402

KERNEL = ROOT / "benchmarks/n64/kernels/rsp_scaled_i4.S"
PLACEMENT = "P2_one_per_quad"
SLOT_ACCUMULATOR = {0: 25, 1: 26, 2: 27, 3: 26}      # macro slot -> signature accumulator register number


def kernel_text() -> str:
    return KERNEL.read_text()


def production_macro(text: str) -> str:
    return price._macro(text)


def merged_macro(text: str) -> str:
    return price.merged_constants(production_macro(text))


def variant_macro(text: str) -> str:
    return price.with_signature(merged_macro(text), price.SIG_PLACEMENTS[PLACEMENT])


def accumulator_of_vector(n: int) -> int:
    return SLOT_ACCUMULATOR[n % 4]


if __name__ == "__main__":
    t = kernel_text()
    print(variant_macro(t))
