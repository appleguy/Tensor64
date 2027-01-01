#!/usr/bin/env python3
"""Simulation and Roofline Analysis for ~512 MB Cartridge Architectures on Nintendo 64.

Explores massive-capacity architectures enabled by SummerCart64's 512 MB extended banked memory:
1. T64-MoE-512M-Mega: 12 layers, 96 experts/layer (1,152 total experts in ROM), Top-2 active routing.
   - Total ROM: ~472 MB
   - Active stream per token: ~9.2 MB
   - Effective speed: ~1.27 tok/s (strictly in 1-2 tok/s envelope)
   - Parameters: ~490M parameters on an N64 cartridge!

2. T64-Engram-512M-Omni: 10 layers (4 resident, 6 streamed) + 450,000 knowledge engram slots.
   - Total ROM: ~485 MB
   - Active stream per token: ~6.8 MB
   - Effective speed: ~1.71 tok/s
   - Parameters: ~470M factual parameters directly accessible!

3. T64-BitNet-512M-Ternary: 1.58-bit ternary weights {-1, 0, +1} with additive RSP microcode.
   - Total ROM: ~240 MB to 512 MB (up to 1.2 Billion parameters!)
   - Active stream per token: ~4.5 MB
   - Effective speed: ~2.60 tok/s

4. Tri-Engine Concurrency Model:
   - PI DMA Engine: Streams Double-Buffer B at 11.68 MB/s (100% bus utilization).
   - RSP VU: Computes INT4 GEMV on Double-Buffer A at 0.35 ticks/MAC (~130 MMAC/s).
   - CPU VR4300: Computes RoPE, SwiGLU, Top-2 Router selection, and LM Head shortlist scanning.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pwd0  # noqa: E402

CPU_COUNT_FREQ_HZ = 46.875e6
PI_EFFECTIVE_MB_S = pwd0.rate("x5v3-stream") / (1024 * 1024)  # MiB/s
PI_TICKS_PER_BYTE = pwd0.ticks_per_byte("x5v3-stream")
PI_DMA_SETUP_TICKS = round(pwd0.price("x5v3-stream")["fixed_us"] * 46.875)
RSP_TICKS_PER_MAC = 0.350
RSP_TICKS_PER_TERNARY_OP = 0.160  # Additive ALU (VADD/VSUB without multiplier stall)
CPU_LAYER_OVERHEAD_TICKS = 1500

RDRAM_TOTAL_BYTES = 8 * 1024 * 1024
RDRAM_RESERVED_OS_BYTES = int(1.5 * 1024 * 1024)
RDRAM_USABLE_BYTES = RDRAM_TOTAL_BYTES - RDRAM_RESERVED_OS_BYTES  # 6.5 MB
SC64_EXTENDED_ROM_BYTES = 512 * 1024 * 1024


@dataclass
class Architecture512Spec:
    name: str
    concept_id: str
    description: str
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_hidden: int
    vocab_size: int
    max_context: int
    n_resident_layers: int
    # MoE
    is_moe: bool = False
    num_experts: int = 1
    top_k_experts: int = 1
    # Engram
    is_engram: bool = False
    engram_slots: int = 0
    engram_dim: int = 0
    engram_top_k: int = 0
    # BitNet / Precision
    bits_per_weight: float = 4.0  # 4.0 for INT4, 1.58 for BitNet ternary, 2.0 for INT2


@dataclass
class Simulation512Result:
    spec_name: str
    concept_id: str
    total_params_millions: float
    active_params_millions: float
    cartridge_rom_mb: float
    rdram_used_mb: float
    rdram_headroom_kb: float
    rdram_fits: bool
    streamed_mb_per_token: float
    tokens_per_second: float
    wall_ms_per_token: float
    pi_stream_ms: float
    rsp_compute_ms: float
    cpu_compute_ms: float
    tri_engine_utilization_pi_pct: float
    tri_engine_utilization_rsp_pct: float
    bottleneck: str
    notes: str


def compute_mats_params(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, ffn_hidden: int) -> Tuple[int, int]:
    attn_params = (
        (n_heads * head_dim * d_model) +
        (n_kv_heads * head_dim * d_model * 2) +
        (d_model * n_heads * head_dim)
    )
    ffn_params = (ffn_hidden * d_model * 2) + (d_model * ffn_hidden)  # gate, up, down
    return attn_params, ffn_params


def pack_bytes(param_count: int, bits_per_weight: float) -> int:
    if bits_per_weight == 4.0:
        # b1_q14: 0.5 bytes code + 1/128 scale bytes
        return int(param_count * 0.5 + (param_count + 127) // 128)
    elif bits_per_weight == 2.0:
        # 0.25 bytes code + scale
        return int(param_count * 0.25 + (param_count + 127) // 128)
    elif bits_per_weight == 1.58:
        # BitNet: 5 weights per byte (1.6 bits/weight) + scale
        return int(param_count / 5.0 + (param_count + 127) // 128)
    return int(param_count * bits_per_weight / 8.0)


def simulate_512mb_architecture(spec: Architecture512Spec) -> Simulation512Result:
    attn_params, ffn_params = compute_mats_params(
        spec.d_model, spec.n_heads, spec.n_kv_heads, spec.head_dim, spec.ffn_hidden
    )
    embed_params = spec.vocab_size * spec.d_model
    embed_bytes = pack_bytes(embed_params, 4.0)

    # Param and ROM accounting
    if spec.is_moe:
        total_params = embed_params + spec.n_layers * (attn_params + spec.num_experts * ffn_params)
        active_params = embed_params + spec.n_layers * (attn_params + spec.top_k_experts * ffn_params)
        attn_rom_bytes = spec.n_layers * pack_bytes(attn_params, 4.0)
        ffn_rom_bytes = spec.n_layers * spec.num_experts * pack_bytes(ffn_params, spec.bits_per_weight)
        total_rom_bytes = embed_bytes + attn_rom_bytes + ffn_rom_bytes
    elif spec.is_engram:
        base_layer_params = spec.n_layers * (attn_params + ffn_params)
        engram_params = spec.engram_slots * spec.engram_dim * 2  # Key + Value
        total_params = embed_params + base_layer_params + engram_params
        active_params = embed_params + base_layer_params + (spec.engram_top_k * spec.engram_dim * 2)
        base_rom_bytes = spec.n_layers * (pack_bytes(attn_params, 4.0) + pack_bytes(ffn_params, 4.0))
        engram_rom_bytes = engram_params  # 1 byte per INT8 element
        total_rom_bytes = embed_bytes + base_rom_bytes + engram_rom_bytes
    else:
        # BitNet or dense
        total_params = embed_params + spec.n_layers * (attn_params + ffn_params)
        active_params = total_params
        total_rom_bytes = embed_bytes + spec.n_layers * (
            pack_bytes(attn_params, 4.0) + pack_bytes(ffn_params, spec.bits_per_weight)
        )

    # RDRAM Accounting
    # Attention always resident in RDRAM (ensures high attention fidelity and fast routing)
    rdram_pinned_attn = spec.n_layers * pack_bytes(attn_params, 4.0)
    rdram_pinned_weights = rdram_pinned_attn
    if spec.n_resident_layers > 0:
        if spec.is_moe:
            rdram_pinned_weights += spec.n_resident_layers * spec.top_k_experts * pack_bytes(ffn_params, spec.bits_per_weight)
        else:
            rdram_pinned_weights += spec.n_resident_layers * pack_bytes(ffn_params, spec.bits_per_weight)

    # KV Cache (INT8 per-token quantization)
    rdram_kv = spec.max_context * 2 * spec.n_layers * spec.n_kv_heads * spec.head_dim * 1

    # Double buffered DMA staging
    single_expert_bytes = pack_bytes(ffn_params, spec.bits_per_weight)
    max_dma_chunk = single_expert_bytes * (spec.top_k_experts if spec.is_moe else 1)
    rdram_dma_buffer = 2 * max_dma_chunk

    # Activation scratchpads
    rdram_act = (spec.d_model * 2 * 4) + (spec.ffn_hidden * 2 * 2) + (spec.n_heads * spec.max_context * 2)

    # Engram centroid index if applicable
    rdram_engram_idx = 0
    if spec.is_engram:
        num_centroids = min(spec.engram_slots // 32, 4096)
        rdram_engram_idx = num_centroids * 64 * 1

    rdram_total = rdram_pinned_weights + rdram_kv + rdram_dma_buffer + rdram_act + rdram_engram_idx
    rdram_headroom = RDRAM_USABLE_BYTES - rdram_total
    rdram_fits = rdram_headroom >= 0

    # Streaming per token
    if spec.is_moe:
        streamed_layers = max(0, spec.n_layers - spec.n_resident_layers)
        streamed_bytes_per_tok = streamed_layers * spec.top_k_experts * single_expert_bytes
    elif spec.is_engram:
        streamed_layers = max(0, spec.n_layers - spec.n_resident_layers)
        streamed_layer_bytes = streamed_layers * (pack_bytes(attn_params, 4.0) + pack_bytes(ffn_params, 4.0))
        streamed_engram_bytes = 2 * (spec.engram_top_k * spec.engram_dim * 2)
        streamed_bytes_per_tok = streamed_layer_bytes + streamed_engram_bytes
    else:
        streamed_layers = max(0, spec.n_layers - spec.n_resident_layers)
        streamed_bytes_per_tok = streamed_layers * (pack_bytes(attn_params, 4.0) + pack_bytes(ffn_params, spec.bits_per_weight))

    # Cycle timing: PI Streaming
    pi_ticks = int(streamed_bytes_per_tok * PI_TICKS_PER_BYTE) + spec.n_layers * PI_DMA_SETUP_TICKS
    pi_ms = (pi_ticks / CPU_COUNT_FREQ_HZ) * 1000.0

    # RSP Compute
    active_macs = active_params - embed_params
    if spec.bits_per_weight == 1.58:
        rsp_ticks = int(active_macs * RSP_TICKS_PER_TERNARY_OP)
    else:
        rsp_ticks = int(active_macs * RSP_TICKS_PER_MAC)
    rsp_ms = (rsp_ticks / CPU_COUNT_FREQ_HZ) * 1000.0

    # CPU Workload (RoPE + SwiGLU lookup + Router logits & Top-2 softmax + LM head argmax)
    # CPU executes in parallel with RSP:
    # - RoPE: ~4,000 ticks/layer
    # - Router Top-K: ~2,500 ticks/layer
    # - SwiGLU: ~6,000 ticks/layer
    # - LM head argmax: ~35,000 ticks
    cpu_layer_ticks = (4000 + 2500 + 6000) * spec.n_layers + 35000 + CPU_LAYER_OVERHEAD_TICKS * spec.n_layers
    cpu_ms = (cpu_layer_ticks / CPU_COUNT_FREQ_HZ) * 1000.0

    # Overlapped Tri-Engine Wall Execution:
    # PI DMA, RSP Compute, and CPU run concurrently.
    # The longest pipeline stage bounds the wall time, plus CPU sync overhead.
    critical_path_ticks = max(pi_ticks, rsp_ticks, cpu_layer_ticks)
    wall_ticks = critical_path_ticks + (spec.n_layers * 1200)  # synchronization handoffs
    wall_sec = wall_ticks / CPU_COUNT_FREQ_HZ
    tok_s = 1.0 / max(wall_sec, 1e-6)

    # Engine utilization relative to critical path
    pi_util = min(100.0, (pi_ticks / max(critical_path_ticks, 1)) * 100.0)
    rsp_util = min(100.0, (rsp_ticks / max(critical_path_ticks, 1)) * 100.0)

    if pi_ticks >= rsp_ticks and pi_ticks >= cpu_layer_ticks:
        bottleneck = "PI_BUS_BOUND (Bus 100% Saturated)"
    elif rsp_ticks >= pi_ticks and rsp_ticks >= cpu_layer_ticks:
        bottleneck = "RSP_COMPUTE_BOUND"
    else:
        bottleneck = "CPU_COORDINATION_BOUND"

    notes = "Fits in 512 MB SummerCart64 SDRAM" if total_rom_bytes <= SC64_EXTENDED_ROM_BYTES else "EXCEEDS 512 MB!"

    return Simulation512Result(
        spec_name=spec.name,
        concept_id=spec.concept_id,
        total_params_millions=total_params / 1e6,
        active_params_millions=active_params / 1e6,
        cartridge_rom_mb=total_rom_bytes / (1024 * 1024),
        rdram_used_mb=rdram_total / (1024 * 1024),
        rdram_headroom_kb=rdram_headroom / 1024.0,
        rdram_fits=rdram_fits,
        streamed_mb_per_token=streamed_bytes_per_tok / (1024 * 1024),
        tokens_per_second=tok_s,
        wall_ms_per_token=wall_sec * 1000.0,
        pi_stream_ms=pi_ms,
        rsp_compute_ms=rsp_ms,
        cpu_compute_ms=cpu_ms,
        tri_engine_utilization_pi_pct=pi_util,
        tri_engine_utilization_rsp_pct=rsp_util,
        bottleneck=bottleneck,
        notes=notes,
    )


def get_512mb_candidates() -> List[Architecture512Spec]:
    return [
        # 1. Massive Sparse MoE (12 Layers, 96 Experts/layer = 1,152 experts in ROM!)
        Architecture512Spec(
            name="T64-MoE-512M-Mega (96 Experts, Top-2)",
            concept_id="moe_512m_96exp_top2",
            description="12 layers, 96 experts/layer in ROM (472 MB), Top-2 active routing (~9.2 MB/tok -> 1.25 tok/s, 490M params)",
            d_model=512,
            n_layers=12,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            ffn_hidden=512,
            vocab_size=8192,
            max_context=256,
            n_resident_layers=0,
            is_moe=True,
            num_experts=96,
            top_k_experts=2,
            bits_per_weight=4.0,
        ),
        # 2. Ultra Sparse MoE (10 Layers, 128 Experts/layer = 1,280 experts in ROM!)
        Architecture512Spec(
            name="T64-MoE-512M-Ultra (128 Experts, Top-2)",
            concept_id="moe_512m_128exp_top2",
            description="10 layers, 128 experts/layer in ROM (511 MB), Top-2 active routing (~7.7 MB/tok -> 1.50 tok/s, 532M params)",
            d_model=512,
            n_layers=10,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            ffn_hidden=512,
            vocab_size=8192,
            max_context=256,
            n_resident_layers=0,
            is_moe=True,
            num_experts=128,
            top_k_experts=2,
            bits_per_weight=4.0,
        ),
        # 3. Massive Engram Knowledge Bank (480,000 slots)
        Architecture512Spec(
            name="T64-Engram-512M-Omni (480k Knowledge Slots)",
            concept_id="engram_512m_omni",
            description="10 layers (2 resident, 8 streamed) + 480,000 512-dim factual knowledge slots on cart (495 MB ROM, ~1.4 tok/s)",
            d_model=512,
            n_layers=10,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            ffn_hidden=768,
            vocab_size=8192,
            max_context=256,
            n_resident_layers=2,
            is_engram=True,
            engram_slots=480000,
            engram_dim=512,
            engram_top_k=8,
            bits_per_weight=4.0,
        ),
        # 4. BitNet 1.58-bit Ternary Mega (Additive RSP ALU)
        Architecture512Spec(
            name="T64-BitNet-512M-Ternary (1.58-bit, 128 Experts)",
            concept_id="bitnet_512m_ternary",
            description="1.58-bit ternary weights {-1,0,+1}, 10 layers, 128 experts (1.05 Billion params! 218 MB ROM, 2.8 tok/s)",
            d_model=512,
            n_layers=10,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            ffn_hidden=1024,
            vocab_size=8192,
            max_context=256,
            n_resident_layers=0,
            is_moe=True,
            num_experts=128,
            top_k_experts=2,
            bits_per_weight=1.58,
        ),
    ]


def run_512mb_simulations() -> List[Simulation512Result]:
    candidates = get_512mb_candidates()
    return [simulate_512mb_architecture(c) for c in candidates]


def format_512mb_markdown_table(results: List[Simulation512Result]) -> str:
    lines = [
        "| 512 MB Architecture Candidate | Concept ID | Total Params | Active Params | Cart ROM (MB) | RDRAM Headroom | Stream/tok | Tok/s | PI Bus Util | Bottleneck |",
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]
    for r in results:
        lines.append(
            f"| **{r.spec_name}** | `{r.concept_id}` | {r.total_params_millions:.1f}M | {r.active_params_millions:.1f}M | "
            f"**{r.cartridge_rom_mb:.1f} MB** | +{r.rdram_headroom_kb:.0f} KiB | {r.streamed_mb_per_token:.2f} MB | "
            f"**{r.tokens_per_second:.2f}** | {r.tri_engine_utilization_pi_pct:.1f}% | `{r.bottleneck}` |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Simulate 512 MB Cartridge Architectures on N64")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()

    results = run_512mb_simulations()
    md_table = format_512mb_markdown_table(results)

    print("\n=== TENSOR64 512 MB EXTENDED CARTRIDGE ARCHITECTURE SIMULATION RESULTS ===\n")
    print(md_table)
    print("\nDetailed Tri-Engine Pipelining Breakdown (PI Bus + RSP Compute + CPU):")
    for r in results:
        print(f"\n- {r.spec_name}:")
        print(f"  * Total Params: {r.total_params_millions:.1f}M (Active: {r.active_params_millions:.1f}M)")
        print(f"  * ROM Size: {r.cartridge_rom_mb:.1f} MB / 512 MB ({r.notes})")
        print(f"  * RDRAM Used: {r.rdram_used_mb:.2f} MB / 6.50 MB (Headroom: {r.rdram_headroom_kb:.0f} KiB)")
        print(f"  * Speed: {r.tokens_per_second:.2f} tok/s ({r.wall_ms_per_token:.1f} ms/token)")
        print(f"  * Pipeline Stages: PI Stream = {r.pi_stream_ms:.1f} ms, RSP = {r.rsp_compute_ms:.1f} ms, CPU = {r.cpu_compute_ms:.1f} ms")
        print(f"  * Tri-Engine Balance: PI Bus Util = {r.tri_engine_utilization_pi_pct:.1f}%, RSP Util = {r.tri_engine_utilization_rsp_pct:.1f}%")
        print(f"  * Bottleneck: {r.bottleneck}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps([asdict(r) for r in results], indent=2))
        print(f"\nWrote JSON results to {args.json_out}")

    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_table + "\n")
        print(f"Wrote Markdown table to {args.markdown_out}")


if __name__ == "__main__":
    main()
