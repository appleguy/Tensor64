#!/usr/bin/env python3
"""Itemized T64-CS 256-hot-token *analytical* RDRAM frontier.

No hybrid ROM/ELF or N64 runtime has been instrumented. The reported Q1 map
is a distinct binary and does not certify any T64-CS memory ownership.
Model buffers cannot be overlaid without lifetime evidence or allocator guards.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, footprint_report
from experiments.t64_quality.rdram_ledger import parse_map
from experiments.t64_quality.tiered_memory_policy import (
    HOT_CONTEXT_TOKENS, PROVISIONAL_SAFETY_BYTES, RDRAM_BYTES,
)

# Physical PI primitive frontier, not an achieved full-model stream rate.
PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND = 11_980_000.0

# Q1-derived proxies, *not* validated hybrid allocations. Conservatively add
# both DMA transfer scratch and an SD staging slab pending cart/RDRAM mapping.
RUNTIME_PROXIES = {
    "static_elf_proxy": 202 * 1024,
    "stack_and_heap_proxy": 128 * 1024,
    "single_text_framebuffer_proxy": 150 * 1024,
    "activations_proxy": 123 * 1024,
    "tokenizer_index_proxy": 16 * 1024,
    "rdram_dma_staging_hypothesis": 64 * 1024,
    "rdram_sd_fallback_staging_hypothesis": 64 * 1024,
    "unallocated_safety_headroom": PROVISIONAL_SAFETY_BYTES,
}


def candidates():
    base = T64CSConfig()
    shared = replace(base, kv_share_loops=True)
    return {
        "baseline_unshared_2kv_top2": base,
        "shared_2kv_top2": shared,
        "shared_mqa_top2": replace(shared, n_kv_heads=1),
        "shared_2kv_top1": replace(shared, top_k=1),
    }


def ledger(cfg):
    f = footprint_report(cfg, ctx=HOT_CONTEXT_TOKENS)
    model = {
        "resident_weights_4bit_hypothesis": f["rdram"]["resident_weights_bytes"],
        "hot_kv_int8_256_tokens": f["rdram"]["kv_bytes_ctx256"],
        "expert_double_buffer": f["rdram"]["expert_double_buffer_bytes"],
        "core_stream_buffer": f["rdram"]["core_stream_double_buffer_bytes"],
    }
    items = {**model, **RUNTIME_PROXIES}
    total = sum(items.values())
    return {
        "items_bytes": items,
        "accounted_bytes": total,
        "remaining_after_proxies_bytes": RDRAM_BYTES - total,
        "fits_analytical_inventory": total <= RDRAM_BYTES,
        "cart_sdram_model_bytes_estimated": f["cart_sdram_bytes"],
        "pi_stream_bytes_per_token_estimated": f["pi_stream"]["bytes_per_token"],
        "pi_model_ideal_bus_tok_s_unverified": f["pi_stream"]["bus_bound_tok_s"],
        "physical_pi_frontier_only_tok_s_ceiling": (
            PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND / f["pi_stream"]["bytes_per_token"]
        ),
        "kv_bytes_per_token": f["rdram"]["kv_bytes_per_token_int8"],
    }


def report(q1_map=None):
    rows = {name: ledger(cfg) for name, cfg in candidates().items()}
    out = {
        "classification": "ANALYTICAL_ONLY_NOT_HYBRID_BUILD_OR_PHYSICAL_MEASUREMENT",
        "hot_context_tokens": HOT_CONTEXT_TOKENS,
        "rdram_total_bytes": RDRAM_BYTES,
        "runtime_proxy_bytes": RUNTIME_PROXIES,
        "candidates": rows,
        "not_counted_or_unverified": [
            "Q1 static ELF proxy is not a T64-CS linker measurement",
            "Static proxy may overlap resident arrays; no double-count proof",
            "No T64-CS native compiled decoder or heap/stack high-water",
            "INT4 weight format does not include verified packing/alignment/scales",
            "INT8 KV excludes per-tensor/per-block scales and index overhead",
            "SD staging could live in cart SDRAM, but ownership is unverified",
            "Cart SRAM, cart staging and ROM partitions not audited together",
            "No allocator-lifetime aliasing is assumed",
            "Effective histories over configured max_seq_len=512 need position/quality validation",
            "PI upper bound ignores RSP/CPU time, serialization and SD tail stalls",
        ],
    }
    if q1_map is not None:
        out["comparison_only_q1_linker_map"] = parse_map(q1_map)
        out["comparison_only_q1_linker_map"]["not_hybrid_allocation"] = True
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--q1-map", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    payload = json.dumps(report(a.q1_map), indent=2, sort_keys=True) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
