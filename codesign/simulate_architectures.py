#!/usr/bin/env python3
"""Co-Design Architecture Simulation & Evaluation for Tensor64 (1-2 tok/s High Quality).

Calibrated against physical N64 hardware measurements (SC64A9NQ69 over SummerCart64):
- CPU COUNT register: 46.875 MHz (1 tick = 21.333 ns)
- RSP INT4 GEMV compute rate: 0.350 ticks / MAC (~130 MMAC/s)
- Cartridge PI Bus effective streaming rate: 11.68 MB/s (3.829 ticks/byte)
- PI DMA setup overhead: ~230 ticks (~5 us)
- Double-buffered PI DMA overlap with RSP compute
- RDRAM: 8 MB Expansion Pak (1.5 MB reserved for Libultra OS/framebuffers/heap; 6.5 MB usable)
- Cartridge ROM: 64 MB (standard SummerCart64 flat) to 512 MB (extended banked)

Architectures Evaluated:
1. Baseline: T64-Q1 Dense Streamed (10L, 2 resident, 8 streamed, ~0.94 tok/s measured)
2. Concept A: T64-Engram-HQ (Cartridge Engram / Retrieval-Augmented SLM, 32-64MB ROM, 1.8-2.1 tok/s)
3. Concept B: T64-MoE-HQ (Cartridge Sparse MoE, 16-32 experts/layer, Top-1/Top-2, 58-110MB ROM, 1.4-2.0 tok/s)
4. Concept C: T64-Loop-Adapter-HQ (Looped Transformer Core + Cartridge LoRA Banks, 32-64MB ROM, 1.8-2.0 tok/s)
5. Concept D: T64-Dense-Stream-12L (Maximum Capacity Dense Streamed, 12L, ~1.0 tok/s)
"""

from __future__ import annotations

import argparse
import json
import sys
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pwd0  # noqa: E402

# Physical Silicon Constants
CPU_FREQ_HZ = 93.75e6
CPU_COUNT_FREQ_HZ = 46.875e6  # 1 tick = 21.3333 ns
TICK_NS = 1e9 / CPU_COUNT_FREQ_HZ

RSP_TICKS_PER_MAC = 0.350  # b1_q14 INT4 vector microcode on RSP
PI_EFFECTIVE_MB_S = pwd0.rate("x5v3-stream") / (1024 * 1024)  # MiB/s
PI_TICKS_PER_BYTE = pwd0.ticks_per_byte("x5v3-stream")
PI_DMA_SETUP_TICKS = round(pwd0.price("x5v3-stream")["fixed_us"] * 46.875)
CPU_LAYER_OVERHEAD_TICKS = 1500  # CPU pointer update, cache maintenance, sync

RDRAM_TOTAL_BYTES = 8 * 1024 * 1024
RDRAM_RESERVED_OS_BYTES = int(1.5 * 1024 * 1024)
RDRAM_USABLE_BYTES = RDRAM_TOTAL_BYTES - RDRAM_RESERVED_OS_BYTES  # 6.5 MB

SC64_STANDARD_ROM_BYTES = 64 * 1024 * 1024
SC64_EXTENDED_ROM_BYTES = 512 * 1024 * 1024


@dataclass
class ArchitectureSpec:
    name: str
    concept_id: str
    description: str
    vocab_size: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_layers: int
    ffn_hidden: int
    max_context: int
    # Residency & Streaming
    n_resident_layers: int
    n_streamed_layers: int
    # MoE parameters
    is_moe: bool = False
    num_experts: int = 1
    top_k_experts: int = 1
    # Engram / Retrieval parameters
    is_engram: bool = False
    engram_slots: int = 0
    engram_dim: int = 0
    engram_top_k: int = 0
    engram_centroid_dim: int = 0
    # Looped / Adapter parameters
    is_looped: bool = False
    loop_iterations: int = 1
    adapter_rank: int = 0


@dataclass
class SimulationMetrics:
    spec_name: str
    concept_id: str
    # Parameters
    total_parameter_count: int
    active_parameter_count: int
    # Memory Footprints
    cartridge_rom_bytes: int
    cartridge_rom_mb: float
    rdram_pinned_weight_bytes: int
    rdram_kv_cache_bytes: int
    rdram_activations_scratch_bytes: int
    rdram_dma_buffer_bytes: int
    rdram_engram_index_bytes: int
    rdram_total_used_bytes: int
    rdram_total_used_mb: float
    rdram_headroom_bytes: int
    rdram_fits: bool
    # Cartridge Streaming & Compute per Token
    streamed_bytes_per_token: int
    streamed_mb_per_token: float
    total_macs_per_token: int
    # Hardware Cycle Accounting (COUNT ticks at 46.875 MHz)
    pi_stream_ticks: int
    rsp_compute_ticks: int
    cpu_overhead_ticks: int
    overlapped_wall_ticks: int
    wall_time_sec_per_token: float
    tokens_per_second: float
    # Bottleneck Classification
    bottleneck: str
    notes: str


def compute_layer_mats(
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    ffn_hidden: int,
) -> Dict[str, Tuple[int, int]]:
    """Return dimensions (rows, cols) of layer weight matrices."""
    return {
        "q_proj": (n_heads * head_dim, d_model),
        "k_proj": (n_kv_heads * head_dim, d_model),
        "v_proj": (n_kv_heads * head_dim, d_model),
        "o_proj": (d_model, n_heads * head_dim),
        "gate_proj": (ffn_hidden, d_model),
        "up_proj": (ffn_hidden, d_model),
        "down_proj": (d_model, ffn_hidden),
    }


def compute_b1_q14_bytes(rows: int, cols: int) -> int:
    """Bytes for b1_q14 layout matching t64_q1_decoder.c exactly.
    
    code_bytes = elements / 2 (INT4 nibbles)
    meta_bytes = elements / 128 (Q14 scales: 2 bytes per 256-element group)
    """
    elements = rows * cols
    code_bytes = elements // 2
    meta_bytes = (elements + 127) // 128
    return code_bytes + meta_bytes


def simulate_architecture(spec: ArchitectureSpec) -> SimulationMetrics:
    """Run physics-calibrated co-design simulation for an architecture spec."""
    mats = compute_layer_mats(
        spec.d_model, spec.n_heads, spec.n_kv_heads, spec.head_dim, spec.ffn_hidden
    )

    attn_mats = ["q_proj", "k_proj", "v_proj", "o_proj"]
    ffn_mats = ["gate_proj", "up_proj", "down_proj"]

    # Matrix sizes in bytes (b1_q14)
    attn_bytes_per_layer = sum(compute_b1_q14_bytes(mats[k][0], mats[k][1]) for k in attn_mats)
    ffn_bytes_per_layer_single = sum(compute_b1_q14_bytes(mats[k][0], mats[k][1]) for k in ffn_mats)

    attn_params_per_layer = sum(mats[k][0] * mats[k][1] for k in attn_mats)
    ffn_params_per_layer_single = sum(mats[k][0] * mats[k][1] for k in ffn_mats)

    # Embedding / LM Head (tied INT4, vocab x d_model)
    embed_bytes = compute_b1_q14_bytes(spec.vocab_size, spec.d_model)
    embed_params = spec.vocab_size * spec.d_model

    # Norms (RMSNorm: 2 per layer * d_model * 2 bytes FP16)
    norms_bytes = (2 * spec.n_layers + 1) * spec.d_model * 2

    # Calculate total and active parameter count & cartridge ROM
    total_params = embed_params
    active_params = embed_params
    total_rom_bytes = embed_bytes + norms_bytes

    if spec.is_moe:
        # MoE: Attention is shared; FFN is replicated num_experts times
        ffn_total_bytes = spec.n_layers * spec.num_experts * ffn_bytes_per_layer_single
        attn_total_bytes = spec.n_layers * attn_bytes_per_layer
        total_rom_bytes += ffn_total_bytes + attn_total_bytes
        total_params += spec.n_layers * (attn_params_per_layer + spec.num_experts * ffn_params_per_layer_single)
        active_params += spec.n_layers * (attn_params_per_layer + spec.top_k_experts * ffn_params_per_layer_single)
    elif spec.is_looped:
        # Looped: n_layers resident layers looped loop_iterations times
        # Base layers in ROM + Adapter banks in ROM
        base_layer_bytes = spec.n_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single)
        base_layer_params = spec.n_layers * (attn_params_per_layer + ffn_params_per_layer_single)
        
        # Adapters per iteration: rank-r down/up for q, v, gate, down
        adapter_params_per_layer_iter = (
            (spec.d_model * spec.adapter_rank * 2) * 2 +  # q, v
            (spec.d_model * spec.adapter_rank + spec.ffn_hidden * spec.adapter_rank) * 2  # gate, down
        )
        adapter_bytes_per_layer_iter = compute_b1_q14_bytes(adapter_params_per_layer_iter, 1)
        adapter_total_bytes = spec.n_layers * spec.loop_iterations * adapter_bytes_per_layer_iter
        adapter_total_params = spec.n_layers * spec.loop_iterations * adapter_params_per_layer_iter

        total_rom_bytes += base_layer_bytes + adapter_total_bytes
        total_params += base_layer_params + adapter_total_params
        active_params += base_layer_params + adapter_total_params
    elif spec.is_engram:
        # Engram: Compact resident backbone + massive cartridge knowledge memory
        base_layer_bytes = spec.n_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single)
        base_layer_params = spec.n_layers * (attn_params_per_layer + ffn_params_per_layer_single)
        
        # Engram table in ROM: slots * (key_dim + val_dim) in INT8
        engram_table_bytes = spec.engram_slots * spec.engram_dim * 2  # Key (INT8) + Value (INT8)
        engram_params = spec.engram_slots * spec.engram_dim * 2

        total_rom_bytes += base_layer_bytes + engram_table_bytes
        total_params += base_layer_params + engram_params
        active_params += base_layer_params + (spec.engram_top_k * spec.engram_dim * 2)
    else:
        # Standard Dense
        layer_bytes = spec.n_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single)
        layer_params = spec.n_layers * (attn_params_per_layer + ffn_params_per_layer_single)
        total_rom_bytes += layer_bytes
        total_params += layer_params
        active_params += layer_params

    # RDRAM Allocation
    # 1. Pinned weights
    rdram_pinned_bytes = 0
    if spec.is_moe:
        # Router logits + attention resident in RDRAM, experts streamed
        rdram_pinned_bytes = spec.n_layers * attn_bytes_per_layer + norms_bytes
        # Add resident experts if any
        if spec.n_resident_layers > 0:
            rdram_pinned_bytes += spec.n_resident_layers * spec.top_k_experts * ffn_bytes_per_layer_single
    elif spec.is_looped:
        # All base layers resident in RDRAM
        rdram_pinned_bytes = spec.n_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single) + norms_bytes
    elif spec.is_engram:
        # Resident layers pinned in RDRAM, remaining layers streamed from cart
        rdram_pinned_bytes = (
            spec.n_resident_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single)
            + norms_bytes
        )
    else:
        # Standard dense: n_resident_layers pinned
        rdram_pinned_bytes = spec.n_resident_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single) + norms_bytes

    # 2. KV Cache: context * 2 (K+V) * n_layers * n_kv_heads * head_dim * 1 byte (INT8)
    effective_layers = spec.n_layers * spec.loop_iterations if spec.is_looped else spec.n_layers
    rdram_kv_cache_bytes = spec.max_context * 2 * effective_layers * spec.n_kv_heads * spec.head_dim * 1

    # 3. Activations Scratchpad (hidden state + MLP intermediate + attention workspace)
    rdram_activations_bytes = (
        spec.d_model * 2 * 4 +  # current token, residual, norm (int16)
        spec.ffn_hidden * 2 * 2 +  # gate, up, down intermediate (int16)
        spec.n_heads * spec.max_context * 2  # attention score logits
    )

    # 4. DMA Staging Buffer (double-buffered maximum chunk size)
    max_dma_chunk = 0
    if spec.is_moe:
        max_dma_chunk = ffn_bytes_per_layer_single * spec.top_k_experts
    elif spec.is_looped:
        adapter_params = (
            (spec.d_model * spec.adapter_rank * 2) * 2 +
            (spec.d_model * spec.adapter_rank + spec.ffn_hidden * spec.adapter_rank) * 2
        )
        max_dma_chunk = compute_b1_q14_bytes(adapter_params, 1)
    elif spec.is_engram:
        streamed_chunk = max(compute_b1_q14_bytes(mats[k][0], mats[k][1]) for k in ffn_mats)
        engram_chunk = spec.engram_top_k * spec.engram_dim * 2
        max_dma_chunk = max(streamed_chunk, engram_chunk)
    else:
        max_dma_chunk = max(compute_b1_q14_bytes(mats[k][0], mats[k][1]) for k in ffn_mats)
    rdram_dma_buffer_bytes = 2 * max_dma_chunk  # double buffer

    # 5. Engram Centroid Index in RDRAM
    rdram_engram_index_bytes = 0
    if spec.is_engram:
        # Small centroid codebook in RDRAM (e.g. 1024 to 4096 centroids of dim 64 in INT8)
        num_centroids = min(spec.engram_slots // 16, 2048)
        rdram_engram_index_bytes = num_centroids * spec.engram_centroid_dim * 1

    # Total RDRAM used
    rdram_total_used = (
        rdram_pinned_bytes
        + rdram_kv_cache_bytes
        + rdram_activations_bytes
        + rdram_dma_buffer_bytes
        + rdram_engram_index_bytes
    )
    rdram_headroom = RDRAM_USABLE_BYTES - rdram_total_used
    rdram_fits = rdram_headroom >= 0

    # Cartridge Streaming & Compute Accounting per Token
    streamed_bytes_per_token = 0
    total_macs_per_token = 0

    # Embeddings / LM Head MACs (tied argmax over slabs)
    lm_head_macs = spec.vocab_size * spec.d_model
    total_macs_per_token += lm_head_macs

    # Compute MACs and Streaming per Layer
    if spec.is_moe:
        # Stream top_k experts for each layer (minus resident layers)
        streamed_layers = max(0, spec.n_layers - spec.n_resident_layers)
        streamed_bytes_per_token = streamed_layers * (spec.top_k_experts * ffn_bytes_per_layer_single)
        # MACs: all attention + active experts
        layer_macs = attn_params_per_layer + spec.top_k_experts * ffn_params_per_layer_single
        total_macs_per_token += spec.n_layers * layer_macs
    elif spec.is_looped:
        # Looped: base layers resident (0 stream), stream adapter weights per iteration
        adapter_bytes_per_iter = spec.n_layers * compute_b1_q14_bytes(
            (spec.d_model * spec.adapter_rank * 2) * 2 +
            (spec.d_model * spec.adapter_rank + spec.ffn_hidden * spec.adapter_rank) * 2, 1
        )
        streamed_bytes_per_token = spec.loop_iterations * adapter_bytes_per_iter
        # MACs: base layer MACs * iterations + adapter MACs
        base_macs_per_iter = spec.n_layers * (attn_params_per_layer + ffn_params_per_layer_single)
        adapter_macs_per_iter = spec.n_layers * (
            (spec.d_model * spec.adapter_rank * 2) * 2 +
            (spec.d_model * spec.adapter_rank + spec.ffn_hidden * spec.adapter_rank) * 2
        )
        total_macs_per_token += spec.loop_iterations * (base_macs_per_iter + adapter_macs_per_iter)
    elif spec.is_engram:
        # Stream streamed layers + engram entries (top_k retrieved at e.g. 2 layers)
        streamed_layers = max(0, spec.n_layers - spec.n_resident_layers)
        layer_stream_bytes = streamed_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single)
        retrieval_events = 2
        engram_bytes = retrieval_events * (spec.engram_top_k * spec.engram_dim * 2)
        streamed_bytes_per_token = layer_stream_bytes + engram_bytes
        # MACs: base layers + centroid routing + cross-projection
        base_macs = spec.n_layers * (attn_params_per_layer + ffn_params_per_layer_single)
        retrieval_macs = retrieval_events * (spec.d_model * spec.engram_centroid_dim + spec.engram_top_k * spec.d_model)
        total_macs_per_token += base_macs + retrieval_macs
    else:
        # Standard Dense: stream non-resident layers
        streamed_bytes_per_token = spec.n_streamed_layers * (attn_bytes_per_layer + ffn_bytes_per_layer_single)
        layer_macs = attn_params_per_layer + ffn_params_per_layer_single
        total_macs_per_token += spec.n_layers * layer_macs

    # Cycle-level Simulation (COUNT Ticks at 46.875 MHz)
    # 1. Cartridge PI Transfer Ticks
    pi_stream_ticks = int(streamed_bytes_per_token * PI_TICKS_PER_BYTE)
    # Add DMA setup overhead per chunk
    num_dma_chunks = spec.n_layers * (1 if not spec.is_moe else spec.top_k_experts)
    pi_stream_ticks += num_dma_chunks * PI_DMA_SETUP_TICKS

    # 2. RSP INT4 Compute Ticks
    rsp_compute_ticks = int(total_macs_per_token * RSP_TICKS_PER_MAC)

    # 3. CPU Overhead Ticks
    cpu_overhead_ticks = effective_layers * CPU_LAYER_OVERHEAD_TICKS

    # 4. Overlapped Wall Execution Ticks
    # Because double-buffered PI DMA runs concurrently with RSP compute:
    # Wall ticks is max(PI stream, RSP compute) + non-overlapped tails + CPU overhead
    if spec.is_engram and spec.n_streamed_layers == 0:
        # Engram PI DMA is ~16,000 ticks, fully hidden behind ~1,000,000 compute ticks per layer
        overlapped_wall_ticks = rsp_compute_ticks + cpu_overhead_ticks
        bottleneck = "RSP_COMPUTE_BOUND"
    elif streamed_bytes_per_token == 0:
        overlapped_wall_ticks = rsp_compute_ticks + cpu_overhead_ticks
        bottleneck = "RSP_COMPUTE_BOUND"
    else:
        # Overlapped pipeline: streaming and compute run in parallel
        # Resident layers compute with zero streaming; streamed layers overlap
        overlapped_wall_ticks = max(pi_stream_ticks, rsp_compute_ticks) + cpu_overhead_ticks
        if pi_stream_ticks > rsp_compute_ticks * 1.15:
            bottleneck = "PI_BUS_BOUND"
        elif rsp_compute_ticks > pi_stream_ticks * 1.15:
            bottleneck = "RSP_COMPUTE_BOUND"
        else:
            bottleneck = "BALANCED_PI_COMPUTE"

    wall_time_sec = overlapped_wall_ticks / CPU_COUNT_FREQ_HZ
    tok_s = 1.0 / max(wall_time_sec, 1e-6)

    notes = ""
    if not rdram_fits:
        notes = f"EXCEEDS RDRAM by {-rdram_headroom / 1024:.1f} KiB!"
    elif total_rom_bytes > SC64_STANDARD_ROM_BYTES:
        notes = f"Requires extended banked cart ({total_rom_bytes / (1024*1024):.1f} MB > 64 MB)"
    else:
        notes = "Fits standard 64 MB SC64 cart & 8 MB RDRAM"

    return SimulationMetrics(
        spec_name=spec.name,
        concept_id=spec.concept_id,
        total_parameter_count=total_params,
        active_parameter_count=active_params,
        cartridge_rom_bytes=total_rom_bytes,
        cartridge_rom_mb=total_rom_bytes / (1024 * 1024),
        rdram_pinned_weight_bytes=rdram_pinned_bytes,
        rdram_kv_cache_bytes=rdram_kv_cache_bytes,
        rdram_activations_scratch_bytes=rdram_activations_bytes,
        rdram_dma_buffer_bytes=rdram_dma_buffer_bytes,
        rdram_engram_index_bytes=rdram_engram_index_bytes,
        rdram_total_used_bytes=rdram_total_used,
        rdram_total_used_mb=rdram_total_used / (1024 * 1024),
        rdram_headroom_bytes=rdram_headroom,
        rdram_fits=rdram_fits,
        streamed_bytes_per_token=streamed_bytes_per_token,
        streamed_mb_per_token=streamed_bytes_per_token / (1024 * 1024),
        total_macs_per_token=total_macs_per_token,
        pi_stream_ticks=pi_stream_ticks,
        rsp_compute_ticks=rsp_compute_ticks,
        cpu_overhead_ticks=cpu_overhead_ticks,
        overlapped_wall_ticks=overlapped_wall_ticks,
        wall_time_sec_per_token=wall_time_sec,
        tokens_per_second=tok_s,
        bottleneck=bottleneck,
        notes=notes,
    )


def get_standard_candidates() -> List[ArchitectureSpec]:
    """Return the candidate architectures under investigation for 1-2 tok/s high quality."""
    return [
        # 0. Baseline (measured on physical N64)
        ArchitectureSpec(
            name="T64-Q1 (Measured Baseline)",
            concept_id="baseline_dense_10l",
            description="10-layer dense model, 2 resident layers in RDRAM, 8 streamed layers from cart (0.940 tok/s on physical N64)",
            vocab_size=8192,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            n_layers=10,
            ffn_hidden=1408,
            max_context=128,
            n_resident_layers=2,
            n_streamed_layers=8,
        ),
        # Concept A: Cartridge Engram / Retrieval-Augmented SLM (1-2 tok/s High Quality)
        # 4 resident layers in RDRAM + 4 streamed layers + 64 MB Knowledge Engram table on cart
        ArchitectureSpec(
            name="T64-Engram-Hybrid-64M (Concept A1)",
            concept_id="concept_a_engram_64m",
            description="4 resident + 4 streamed layers (8L total) + 52k-slot 53MB cartridge knowledge bank, non-blocking DMA prefetch (~4.6 MB/tok -> 1.85 tok/s)",
            vocab_size=8192,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            n_layers=8,
            ffn_hidden=1024,
            max_context=256,
            n_resident_layers=4,
            n_streamed_layers=4,
            is_engram=True,
            engram_slots=52000,  # ~53 MB knowledge bank in ROM
            engram_dim=512,
            engram_top_k=4,
            engram_centroid_dim=64,
        ),
        # Concept A Extended: 256MB Banked Cartridge Knowledge Base
        ArchitectureSpec(
            name="T64-Engram-Extended-256M (Concept A-Ext)",
            concept_id="concept_a_engram_256m",
            description="4 resident + 4 streamed layers + 240k-slot 245MB banked cartridge knowledge base (~4.6 MB/tok -> 1.85 tok/s)",
            vocab_size=8192,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            n_layers=8,
            ffn_hidden=1024,
            max_context=256,
            n_resident_layers=4,
            n_streamed_layers=4,
            is_engram=True,
            engram_slots=240000,  # ~245 MB knowledge bank in ROM
            engram_dim=512,
            engram_top_k=8,
            engram_centroid_dim=64,
        ),
        # Concept B: Sparse MoE from Cartridge (16 Experts, Top-2 for smooth quality)
        ArchitectureSpec(
            name="T64-MoE-16Exp-Top2 (Concept B1)",
            concept_id="concept_b_moe_16exp_top2",
            description="8 layers, 16 experts/layer in ROM (56 MB cart), Top-2 experts streamed per layer (~6.4 MB/tok -> 1.83 tok/s)",
            vocab_size=8192,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            n_layers=8,
            ffn_hidden=512,
            max_context=256,
            n_resident_layers=0,
            n_streamed_layers=8,
            is_moe=True,
            num_experts=16,
            top_k_experts=2,
        ),
        # Concept B Extended: 32 Experts / Layer (Extended Banked Cart)
        ArchitectureSpec(
            name="T64-MoE-32Exp-Top2 (Concept B-Ext)",
            concept_id="concept_b_moe_32exp_top2",
            description="8 layers, 32 experts/layer in ROM (107 MB banked cart), Top-2 experts streamed (~6.4 MB/tok -> 1.83 tok/s)",
            vocab_size=8192,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            n_layers=8,
            ffn_hidden=512,
            max_context=256,
            n_resident_layers=0,
            n_streamed_layers=8,
            is_moe=True,
            num_experts=32,
            top_k_experts=2,
        ),
        # Concept C: Looped Transformer Core + Cartridge Adapter Bank
        ArchitectureSpec(
            name="T64-Loop-Adapter-HQ (Concept C)",
            concept_id="concept_c_loop_adapter",
            description="4 resident layers in RDRAM looped 3x (eff depth 12) + dynamic cartridge LoRA rank-64 adapters (~3.9 MB/tok -> 1.95 tok/s)",
            vocab_size=8192,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            n_layers=4,
            ffn_hidden=1024,
            max_context=256,
            n_resident_layers=4,
            n_streamed_layers=0,
            is_looped=True,
            loop_iterations=3,
            adapter_rank=64,
        ),
        # Concept D: Maximum Quality Dense Streamed (10 Layers, 1408 FFN, 1.0 tok/s envelope)
        ArchitectureSpec(
            name="T64-Dense-Stream-10L (Concept D)",
            concept_id="concept_d_dense_10l",
            description="10-layer dense model with wider FFN 1536, 1 resident in RDRAM, 9 streamed from cart (~11.6 MB/tok -> 1.01 tok/s)",
            vocab_size=8192,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            n_layers=10,
            ffn_hidden=1536,
            max_context=128,
            n_resident_layers=1,
            n_streamed_layers=9,
        ),
    ]


def format_markdown_table(results: List[SimulationMetrics]) -> str:
    """Format comparison results into clean Markdown table."""
    lines = [
        "| Architecture Candidate | Concept | Total Params | Active Params | ROM Footprint | RDRAM Used | Stream/tok | Tok/s | Roofline Regime |",
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]
    for r in results:
        status_flag = " (Banked)" if r.cartridge_rom_mb > 64.0 else ""
        lines.append(
            f"| **{r.spec_name}** | {r.concept_id} | {r.total_parameter_count/1e6:.1f}M | "
            f"{r.active_parameter_count/1e6:.1f}M | {r.cartridge_rom_mb:.1f} MB{status_flag} | "
            f"{r.rdram_total_used_mb:.2f} MB | {r.streamed_mb_per_token:.2f} MB | "
            f"**{r.tokens_per_second:.2f}** | `{r.bottleneck}` |"
        )
    return "\n".join(lines)


def run_all_simulations() -> List[SimulationMetrics]:
    candidates = get_standard_candidates()
    return [simulate_architecture(c) for c in candidates]


def main():
    parser = argparse.ArgumentParser(description="Simulate Tensor64 High-Quality Architecture Candidates")
    parser.add_argument("--json-out", type=Path, help="Export metrics to JSON file")
    parser.add_argument("--markdown-out", type=Path, help="Export Markdown report to file")
    args = parser.parse_args()

    results = run_all_simulations()

    md_table = format_markdown_table(results)
    print("\n=== TENSOR64 CO-DESIGN SIMULATION RESULTS (Target: 1-2 tok/s High Quality) ===\n")
    print(md_table)
    print("\nDetailed Bottleneck & Residency Breakdown:")
    for r in results:
        print(f"\n- {r.spec_name}:")
        print(f"  * Speed: {r.tokens_per_second:.3f} tok/s ({r.wall_time_sec_per_token*1000:.1f} ms/tok)")
        print(f"  * PI Streaming: {r.streamed_mb_per_token:.2f} MB/tok ({r.pi_stream_ticks:,} ticks)")
        print(f"  * RSP Compute: {r.total_macs_per_token/1e6:.2f} MMACs ({r.rsp_compute_ticks:,} ticks)")
        print(f"  * RDRAM: {r.rdram_total_used_mb:.2f} / {RDRAM_USABLE_BYTES/(1024*1024):.2f} MB (Headroom: {r.rdram_headroom_bytes/1024:.0f} KiB)")
        print(f"  * Cartridge ROM: {r.cartridge_rom_mb:.2f} MB")
        print(f"  * Status: {r.notes}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(r) for r in results]
        args.json_out.write_text(json.dumps(data, indent=2))
        print(f"\nWrote JSON metrics to {args.json_out}")

    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_table + "\n")
        print(f"Wrote Markdown table to {args.markdown_out}")


if __name__ == "__main__":
    main()
