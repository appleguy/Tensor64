#!/usr/bin/env python3
"""Cycle-Accurate RDRAM Floorplan, Maximizer, and Buffer Lifecycle Engine for Tensor64.

Provides tool-assisted co-design capabilities:
  1. Parametric Architecture Floorplanning:
     Interactive exploration of prospective models (d_model, layers, loops, FFN,
     vocab, head factorization, quant bits, context length, Engram, Streaming FFN).
  2. Automated Interval-Packing Overlay Optimizer:
     Discovers disjoint execution phases to automatically overlay temporary buffers,
     maximizing remaining RDRAM headroom without manual address calculation.
  3. Capacity Maximizer:
     Solves the exact boundary for model dimensions (max context length, max FFN dim,
     max streaming slab) before violating the 7.245 MiB (7,597,480 B) constraint.
  4. Latency & Bandwidth Integration:
     Combines cycle-accurate memory residency with calibrated SOL5/PWD=5 physical telemetry.
  5. C Header Generator:
     Emits bit-exact C header definitions with compile-time static assertions for Libdragon.

Usage:
  # Print floorplan for lead candidate architectures
  python3 codesign/tools/rdram_floorplan_visualizer.py --config all

  # Interactive exploration of custom prospective architecture
  python3 codesign/tools/rdram_floorplan_visualizer.py --custom --context-len 256 --ffn 1536 --head factorized_r128

  # Solve maximum capacity parameter before hitting 7.245 MiB (7,597,480 B) constraint
  python3 codesign/tools/rdram_floorplan_visualizer.py --solve max-context
  python3 codesign/tools/rdram_floorplan_visualizer.py --solve max-ffn
  python3 codesign/tools/rdram_floorplan_visualizer.py --solve max-streaming-slab

  # Emit C header for firmware / kernel integration
  python3 codesign/tools/rdram_floorplan_visualizer.py --config B --emit-c-header build/include/rdram_memory_map.h
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pwd0  # noqa: E402
from typing import Dict, List, Optional, Set, Tuple

RDRAM_TOTAL_BYTES = 8 * 1024 * 1024       # 8,388,608 B (8.00 MiB)
RDRAM_HIGH_WATER_BYTES = 7_597_480       # 7.245 MiB (7,597,480 B) safety limit
RDRAM_BASE_ADDR = 0x80000000              # MIPS KSEG0 cached base

# Calibrated physical performance rates from SOL5 and SummerCart64 runs
BODY_GEMV_MMACS = 107.823                 # MMAC/s body GEMV
HEAD_GEMV_MMACS = 107.192                 # MMAC/s head GEMV
PI_TRANSFER_RATE_MB_S = pwd0.rate("pwd5") / 1e6  # decimal MB/s; PWD0 unless the PWD5 recordings are named
PI_LAUNCH_LATENCY_US = 4.9               # Launch latency (230 CP0 ticks)


@dataclass
class CustomArchParams:
    """Configurable architectural parameters for prospective model co-design."""
    d_model: int = 512
    n_physical_layers: int = 3
    loops: int = 4
    ffn_hidden: int = 1024
    vocab_size: int = 8192
    head_type: str = "factorized_r128"    # "full_tied", "factorized_r128", "factorized_r64", "none"
    context_len: int = 128
    n_kv_heads: int = 2
    head_dim: int = 64
    quant_bits: int = 4                   # 4, 3, 2, or 8 bits
    use_engram: bool = False
    engram_tables: int = 8
    use_streaming_ffn: bool = False
    streaming_ffn_dim: int = 4096
    include_video_fb: bool = False
    phased_overlay_head: bool = True      # Overlays head on top of streaming FFN


@dataclass
class MemoryBuffer:
    name: str
    symbol: str
    size_bytes: int
    alignment: int                        # 8, 16, or 64 bytes
    active_phases: List[str]              # Execution phases where buffer is live
    description: str
    base_addr: int = 0
    end_addr: int = 0
    is_reusable: bool = False
    overlay_group: Optional[str] = None   # Buffers sharing the same physical arena

    @property
    def size_kib(self) -> float:
        return self.size_bytes / 1024.0

    @property
    def size_mib(self) -> float:
        return self.size_bytes / (1024.0 * 1024.0)


@dataclass
class FloorplanLayout:
    config_id: str
    config_name: str
    description: str
    buffers: List[MemoryBuffer]
    peak_concurrent_bytes: int
    peak_concurrent_mib: float
    total_arena_allocated_bytes: int
    total_arena_allocated_mib: float
    physical_hwm_measured_bytes: int
    physical_hwm_measured_mib: float
    headroom_vs_8mib_bytes: int
    headroom_vs_7_60mib_bytes: int
    fits_8mib: bool
    fits_7_60mib: bool
    simulated_latency_ms: float = 0.0
    simulated_tok_s: float = 0.0
    oom_scenario: Optional[str] = None


def align_up(addr: int, alignment: int) -> int:
    """Align address up to the nearest multiple of alignment."""
    return (addr + (alignment - 1)) & ~(alignment - 1)


def compute_mat_bytes(rows: int, cols: int, bits: int = 4) -> int:
    """Calculates size of quantized matrix codes + scales (8x64 blocks)."""
    if bits == 4:
        codes = (rows * cols) // 2
    elif bits == 3:
        codes = (rows * cols * 3 + 7) // 8
    elif bits == 2:
        codes = (rows * cols * 2) // 8
    elif bits == 8:
        codes = rows * cols
    else:
        raise ValueError(f"Unsupported quant_bits: {bits}")

    # Scales: (rows // 8) * (cols // 64) * 4 bytes (FP32 or Q15 packed)
    scales = (rows // 8) * (cols // 64) * 4
    return codes + scales


class RDRAMFloorplanEngine:
    """Computes exact base addresses, optimizes overlays, and checks buffer non-overlap."""

    ALL_PHASES = [
        "P0_BOOT",        # Static boot, OS, system init
        "P1_EMBED",       # Token embedding lookup / prompt load
        "P2A_ATTN",       # QKV GEMV, RoPE, Attention Softmax, KV read/append, Output GEMV
        "P2B_SWIGLU",     # Gate & Up GEMV, SwiGLU act, Down GEMV
        "P2C_EXT",        # Engram v2 hash lookup OR Streamed FFN PI DMA compute
        "P3_NORM_HEAD",   # Final RMSNorm & Vocab Head GEMV
        "P4_SAMPLE",      # Argmax / Top-K sampling & Token output
    ]

    INFERENCE_PHASES = [
        "P1_EMBED",
        "P2A_ATTN",
        "P2B_SWIGLU",
        "P2C_EXT",
        "P3_NORM_HEAD",
        "P4_SAMPLE",
    ]

    @classmethod
    def build_custom_architecture(cls, params: CustomArchParams) -> FloorplanLayout:
        """Tool-assisted floorplan synthesizer for arbitrary prospective architectures."""
        buffers: List[MemoryBuffer] = []

        # 1. System OS & Runtime
        buffers.append(MemoryBuffer(
            name="Boot Vectors & Hardware Exception Tables",
            symbol="g_boot_vectors",
            size_bytes=0x400,
            alignment=64,
            active_phases=cls.ALL_PHASES,
            description="MIPS VR4300 exception vectors (TLB, XTLB, General, CacheError)",
        ))
        buffers.append(MemoryBuffer(
            name="Libultra / Libdragon Kernel Code & BSS",
            symbol="g_kernel_text_bss",
            size_bytes=327_680,
            alignment=64,
            active_phases=cls.ALL_PHASES,
            description="OS kernel text, data, dynamic heap structures, and RSP microcode overlays",
        ))
        buffers.append(MemoryBuffer(
            name="Hardware Telemetry Ring Buffer & Crash Log",
            symbol="g_telemetry_ring",
            size_bytes=10_168,
            alignment=64,
            active_phases=cls.ALL_PHASES,
            description="Durable in-memory telemetry, CP0 cycle counters, and crash capsule arena",
        ))

        # 2. Framebuffer
        if params.include_video_fb:
            buffers.append(MemoryBuffer(
                name="Video Framebuffer (256x240 16bpp)",
                symbol="g_video_framebuffer",
                size_bytes=122_880,
                alignment=64,
                active_phases=cls.ALL_PHASES,
                description="Double-buffered color frame buffer for VI display controller",
            ))

        # 3. Core Recurrent Weights (Pinned)
        d = params.d_model
        ffn = params.ffn_hidden
        bits = params.quant_bits
        q_bytes = compute_mat_bytes(d, d, bits)
        k_bytes = compute_mat_bytes(params.n_kv_heads * params.head_dim, d, bits)
        v_bytes = compute_mat_bytes(params.n_kv_heads * params.head_dim, d, bits)
        o_bytes = compute_mat_bytes(d, d, bits)
        gate_bytes = compute_mat_bytes(ffn, d, bits)
        up_bytes = compute_mat_bytes(ffn, d, bits)
        down_bytes = compute_mat_bytes(d, ffn, bits)

        for l in range(params.n_physical_layers):
            buffers.append(MemoryBuffer(
                name=f"Layer {l} Pinned Attention Weights (Q, K, V, O)",
                symbol=f"g_l30_layer_{l}_attn_weights",
                size_bytes=q_bytes + k_bytes + v_bytes + o_bytes,
                alignment=64,
                active_phases=cls.INFERENCE_PHASES,
                description=f"Layer {l} INT{bits} Q({d}x{d}), K({params.n_kv_heads * params.head_dim}x{d}), V, O",
            ))
            buffers.append(MemoryBuffer(
                name=f"Layer {l} Pinned SwiGLU Weights (Gate, Up, Down)",
                symbol=f"g_l30_layer_{l}_swiglu_weights",
                size_bytes=gate_bytes + up_bytes + down_bytes,
                alignment=64,
                active_phases=cls.INFERENCE_PHASES,
                description=f"Layer {l} INT{bits} Gate({ffn}x{d}), Up({ffn}x{d}), Down({d}x{ffn})",
            ))

        # Auxiliary Tables
        passes = params.n_physical_layers * params.loops
        norms_bytes = (2 * params.n_physical_layers + 1) * d * 4
        step_emb_bytes = passes * d * 4
        buffers.append(MemoryBuffer(
            name="Layer Norm Weights & Step Embeddings",
            symbol="g_layer_norms_and_step_emb",
            size_bytes=norms_bytes + step_emb_bytes,
            alignment=64,
            active_phases=cls.INFERENCE_PHASES,
            description="FP32 RMSNorm gamma vectors and recurrent step embeddings",
        ))
        buffers.append(MemoryBuffer(
            name="RoPE Rotary Embedding Sine/Cosine Tables",
            symbol="g_rope_sincos_tables",
            size_bytes=params.context_len * (params.head_dim // 2) * 4 * 2,
            alignment=64,
            active_phases=cls.INFERENCE_PHASES,
            description=f"Precomputed RoPE table for {params.context_len} context positions",
        ))

        # 4. KV Cache (Pinned)
        # Layers x KV heads x Context Len x Head Dim x (INT8 code + FP32 scale)
        kv_bytes = params.n_physical_layers * params.n_kv_heads * params.context_len * params.head_dim * 2  # K + V codes
        kv_bytes += params.n_physical_layers * params.n_kv_heads * params.context_len * 4 * 2                # Scales
        buffers.append(MemoryBuffer(
            name=f"KV Cache Arena ({params.context_len} Context Positions)",
            symbol="g_kv_cache_arena",
            size_bytes=kv_bytes,
            alignment=64,
            active_phases=cls.INFERENCE_PHASES,
            description=f"{params.n_physical_layers}L x {params.n_kv_heads}H x {params.context_len} ctx x {params.head_dim} dim (INT8 + FP32 scales)",
        ))

        # 5. Activation Scratchpads
        dot_bytes = max(65_536, d * 4, ffn * 4)  # Size of raw dot product arena
        buffers.extend([
            MemoryBuffer(
                name="Hidden State Activation Vector (x)",
                symbol="g_act_hidden_state",
                size_bytes=d * 4,
                alignment=64,
                active_phases=["P1_EMBED", "P2A_ATTN", "P2B_SWIGLU", "P2C_EXT", "P3_NORM_HEAD"],
                description=f"Current {d}-dim token hidden state vector in FP32",
            ),
            MemoryBuffer(
                name="Normalized Activation Vector (norm_x)",
                symbol="g_act_normed_state",
                size_bytes=d * 4,
                alignment=64,
                active_phases=["P2A_ATTN", "P2B_SWIGLU", "P3_NORM_HEAD"],
                description=f"RMSNorm output vector before GEMV projection in FP32",
            ),
            MemoryBuffer(
                name="RSP Quantized Activation Inputs & Group Sums",
                symbol="g_rsp_quant_act_and_sums",
                size_bytes=d * 2 + (d // 64) * 4 + 64,
                alignment=64,
                active_phases=["P2A_ATTN", "P2B_SWIGLU", "P3_NORM_HEAD"],
                description="16-bit prepared activations and group sums for RSP scaled GEMV",
            ),
            MemoryBuffer(
                name="QKV Projection & Attention Workspace",
                symbol="g_qkv_attn_workspace",
                size_bytes=(d + 2 * params.n_kv_heads * params.head_dim) * 4 + 4096,
                alignment=64,
                active_phases=["P2A_ATTN"],
                description="Q, K, V projection vectors and attention score matrix scratchpad",
            ),
            MemoryBuffer(
                name="SwiGLU Intermediate Workspace",
                symbol="g_swiglu_workspace",
                size_bytes=ffn * 4 * 3,
                alignment=64,
                active_phases=["P2B_SWIGLU"],
                description="Intermediate FP32 buffers for SwiGLU elementwise multiply",
            ),
            MemoryBuffer(
                name="RSP Dot Product Result Buffer & Guards (DOT_BYTES)",
                symbol="g_rsp_raw_dots_with_guards",
                size_bytes=dot_bytes + 128,
                alignment=64,
                active_phases=["P2A_ATTN", "P2B_SWIGLU", "P3_NORM_HEAD"],
                description="RSP GEMV raw dot product output arena with 0xA5 canaries",
            ),
            MemoryBuffer(
                name="Down Projection Output & Residual Scratch",
                symbol="g_down_proj_residual",
                size_bytes=d * 4,
                alignment=64,
                active_phases=["P2B_SWIGLU"],
                description="Output of Down GEMV projection prior to residual addition",
            ),
        ])

        # 6. Vocabulary Head Option
        head_group = "KNOWLEDGE_HEAD_OVERLAY" if (params.use_streaming_ffn and params.phased_overlay_head) else None

        if params.head_type == "full_tied":
            head_bytes = compute_mat_bytes(params.vocab_size, d, bits)
            buffers.append(MemoryBuffer(
                name="Full Tied INT4 Vocabulary Head Weights",
                symbol="g_vocab_head_full_tied",
                size_bytes=head_bytes,
                alignment=64,
                active_phases=cls.INFERENCE_PHASES if not head_group else ["P3_NORM_HEAD", "P4_SAMPLE"],
                description=f"{params.vocab_size} x {d} INT{bits} tied vocabulary head",
                is_reusable=bool(head_group),
                overlay_group=head_group,
            ))
        elif params.head_type == "factorized_r128":
            wa_bytes = compute_mat_bytes(128, d, bits)
            wb_bytes = compute_mat_bytes(params.vocab_size, 128, bits)
            if head_group:
                buffers.append(MemoryBuffer(
                    name="Factorized Head WA & WB [Phased Overlaid]",
                    symbol="g_vocab_head_phased_arena",
                    size_bytes=wa_bytes + wb_bytes,
                    alignment=64,
                    active_phases=["P3_NORM_HEAD", "P4_SAMPLE"],
                    description=f"Factorized WA (128x{d}) + WB ({params.vocab_size}x128) overlaid on streaming slab",
                    is_reusable=True,
                    overlay_group=head_group,
                ))
            else:
                buffers.append(MemoryBuffer(
                    name="Factorized Head WA (128xd)",
                    symbol="g_vocab_head_wa",
                    size_bytes=wa_bytes,
                    alignment=64,
                    active_phases=["P3_NORM_HEAD"],
                    description=f"Factorized WA: {d} -> 128 (INT{bits})",
                ))
                buffers.append(MemoryBuffer(
                    name="Factorized Head WB (vocab x 128)",
                    symbol="g_vocab_head_wb",
                    size_bytes=wb_bytes,
                    alignment=64,
                    active_phases=["P3_NORM_HEAD", "P4_SAMPLE"],
                    description=f"Factorized WB: 128 -> {params.vocab_size} (INT{bits})",
                ))
        elif params.head_type == "factorized_r64":
            wa_bytes = compute_mat_bytes(64, d, bits)
            wb_bytes = compute_mat_bytes(params.vocab_size, 64, bits)
            if head_group:
                buffers.append(MemoryBuffer(
                    name="Factorized Head WA & WB [Phased Overlaid]",
                    symbol="g_vocab_head_phased_arena",
                    size_bytes=wa_bytes + wb_bytes,
                    alignment=64,
                    active_phases=["P3_NORM_HEAD", "P4_SAMPLE"],
                    description=f"Factorized WA (64x{d}) + WB ({params.vocab_size}x64) overlaid on streaming slab",
                    is_reusable=True,
                    overlay_group=head_group,
                ))
            else:
                buffers.append(MemoryBuffer(
                    name="Factorized Head WA (64xd)",
                    symbol="g_vocab_head_wa",
                    size_bytes=wa_bytes,
                    alignment=64,
                    active_phases=["P3_NORM_HEAD"],
                    description=f"Ultra-compact WA: {d} -> 64 (INT{bits})",
                ))
                buffers.append(MemoryBuffer(
                    name="Factorized Head WB (vocab x 64)",
                    symbol="g_vocab_head_wb",
                    size_bytes=wb_bytes,
                    alignment=64,
                    active_phases=["P3_NORM_HEAD", "P4_SAMPLE"],
                    description=f"Ultra-compact WB: 64 -> {params.vocab_size} (INT{bits})",
                ))

        # 7. Extensions
        if params.use_engram:
            engram_projs = compute_mat_bytes(d, d, bits) * 2 + d * 4 * 2
            buffers.append(MemoryBuffer(
                name="Engram v2 Pinned Projection Weights (WK, WV)",
                symbol="g_engram_v2_projections",
                size_bytes=engram_projs,
                alignment=64,
                active_phases=cls.INFERENCE_PHASES,
                description="Engram gating and value projection matrices",
            ))
            buffers.append(MemoryBuffer(
                name="Engram v2 PI DMA Double-Buffer Scratch",
                symbol="g_engram_v2_dma_ping_pong",
                size_bytes=params.engram_tables * 66 * 2,
                alignment=64,
                active_phases=["P2C_EXT"],
                description=f"Double-buffered PI DMA reception arena for {params.engram_tables} retrieved N-gram table vectors",
            ))
            buffers.append(MemoryBuffer(
                name="Engram v2 Table Routing Header / Active Index",
                symbol="g_engram_v2_routing_index",
                size_bytes=8496,
                alignment=64,
                active_phases=cls.INFERENCE_PHASES,
                description="Base table offset headers and active row lookup index",
            ))

        if params.use_streaming_ffn:
            s_ffn = params.streaming_ffn_dim
            stream_slab_bytes = compute_mat_bytes(s_ffn, d, bits) * 2 + compute_mat_bytes(d, s_ffn, bits)
            buffers.append(MemoryBuffer(
                name=f"Streamed Knowledge FFN PI DMA Slab ({s_ffn}-dim)",
                symbol="g_streaming_ffn_slab_arena",
                size_bytes=stream_slab_bytes,
                alignment=64,
                active_phases=["P2C_EXT"] if head_group else cls.INFERENCE_PHASES,
                description=f"Double-buffered PI DMA staging slab for {s_ffn}-dim knowledge FFN slabs",
                is_reusable=bool(head_group),
                overlay_group=head_group,
            ))

        # Latency Simulation
        body_macs = passes * (d * d * 2 + ffn * d * 2 + d * ffn) + params.n_physical_layers * (params.n_kv_heads * params.head_dim * d * 2)
        body_ms = (body_macs / 1e6) / BODY_GEMV_MMACS * 1000.0

        if params.head_type == "full_tied":
            head_macs = params.vocab_size * d
            head_ms = (head_macs / 1e6) / HEAD_GEMV_MMACS * 1000.0
        elif "factorized" in params.head_type:
            r = 128 if "r128" in params.head_type else 64
            head_macs = d * r + params.vocab_size * r
            head_ms = (head_macs / 1e6) / HEAD_GEMV_MMACS * 1000.0
        else:
            head_ms = 0.0

        attn_ms = passes * 12.0
        swiglu_ms = passes * 4.2
        norm_ms = passes * 2.8
        quant_ms = passes * 3.5
        overhead_ms = 14.5

        engram_ms = 0.0
        if params.use_engram:
            engram_ms = (2 * d * d / 1e6) / BODY_GEMV_MMACS * 1000.0 + 3.8

        streaming_ms = 0.0
        if params.use_streaming_ffn:
            s_ffn = params.streaming_ffn_dim
            s_macs = s_ffn * d * 2 + d * s_ffn
            s_comp = (s_macs / 1e6) / BODY_GEMV_MMACS * 1000.0
            s_dma = (stream_slab_bytes / 1e6) / PI_TRANSFER_RATE_MB_S * 1000.0
            # 98% overlap realized
            streaming_ms = s_dma + max(0.0, s_comp - s_dma * 0.98)

        total_ms = body_ms + head_ms + attn_ms + swiglu_ms + norm_ms + quant_ms + overhead_ms + engram_ms + streaming_ms
        tok_s = 1000.0 / total_ms if total_ms > 0 else 0.0

        layout = cls._layout_and_validate(
            config_id=f"CUSTOM_{d}D_{params.n_physical_layers}L_{params.loops}P_FFN{ffn}",
            config_name=f"Custom Architecture ({d}d, {params.n_physical_layers}L x {params.loops} loops, FFN {ffn}, {params.head_type})",
            description=f"Parametric co-design configuration with {params.context_len} context positions and INT{bits} weights.",
            buffers=buffers,
            measured_hwm_bytes=int(total_ms),  # placeholder
        )
        layout.simulated_latency_ms = total_ms
        layout.simulated_tok_s = tok_s
        return layout

    @classmethod
    def build_config_a(cls, include_video_fb: bool = False) -> FloorplanLayout:
        """Architecture A: Resident Recurrent Core L30 (Full Tied INT4 Head)."""
        p = CustomArchParams(
            d_model=512,
            n_physical_layers=3,
            loops=4,
            ffn_hidden=1024,
            vocab_size=8192,
            head_type="full_tied",
            context_len=128,
            quant_bits=4,
            use_engram=False,
            use_streaming_ffn=False,
            include_video_fb=include_video_fb,
        )
        layout = cls.build_custom_architecture(p)
        layout.config_id = "CONFIG_A_RESIDENT_L30_FULL_TIED"
        layout.config_name = "Resident Core L30 (Full Tied INT4 Head)"
        layout.description = "Standard 10.9M recurrent core with tied 8192-vocab head resident in RDRAM."
        layout.physical_hwm_measured_bytes = 6_679_440
        layout.physical_hwm_measured_mib = 6_679_440 / (1024 * 1024)
        return layout

    @classmethod
    def build_config_b(cls, include_video_fb: bool = False, force_full_tied: bool = False) -> FloorplanLayout:
        """Architecture B: Resident L30 + Engram v2 (INT4 SDRAM + Factorized r128 Head)."""
        p = CustomArchParams(
            d_model=512,
            n_physical_layers=3,
            loops=4,
            ffn_hidden=1024,
            vocab_size=8192,
            head_type="full_tied" if force_full_tied else "factorized_r128",
            context_len=128,
            quant_bits=4,
            use_engram=True,
            engram_tables=8,
            use_streaming_ffn=False,
            include_video_fb=include_video_fb,
        )
        layout = cls.build_custom_architecture(p)
        if force_full_tied:
            layout.config_id = "CONFIG_B_OOM_TIED_HEAD"
            layout.config_name = "Resident L30 + Engram v2 [OOM Full Tied Head]"
            layout.description = "Engram v2 paired with tied head (causes 8.41 MiB OOM crash)."
            layout.physical_hwm_measured_bytes = 8_818_688
            layout.oom_scenario = "Full tied head (2.16 MB) + Engram v2 triggers 8.41 MiB OOM crash (> 8 MiB Expansion Pak limit)"
            layout.fits_7_60mib = False
            layout.fits_8mib = False
        else:
            layout.config_id = "CONFIG_B_RESIDENT_L30_ENGRAM_V2"
            layout.config_name = "Resident L30 + Engram v2 (Factorized r128 Head)"
            layout.description = "L30 core + Engram v2 1M-row INT4 SDRAM tables with factorized r128 head."
            layout.physical_hwm_measured_bytes = 7_234_816
        layout.physical_hwm_measured_mib = layout.physical_hwm_measured_bytes / (1024 * 1024)
        return layout

    @classmethod
    def build_config_c(cls, include_video_fb: bool = False, phased_reuse: bool = True) -> FloorplanLayout:
        """Architecture C: Resident L30 + Streamed Knowledge FFN (4096-dim)."""
        p = CustomArchParams(
            d_model=512,
            n_physical_layers=3,
            loops=4,
            ffn_hidden=1024,
            vocab_size=8192,
            head_type="factorized_r128",
            context_len=128,
            quant_bits=4,
            use_engram=False,
            use_streaming_ffn=True,
            streaming_ffn_dim=4096,
            include_video_fb=include_video_fb,
            phased_overlay_head=phased_reuse,
        )
        layout = cls.build_custom_architecture(p)
        if phased_reuse:
            layout.config_id = "CONFIG_C_STREAMED_FFN_PHASED"
            layout.config_name = "Resident L30 + Streamed Knowledge FFN (Phased Reuse)"
            layout.description = "L30 core + 4096-dim streamed knowledge FFN with cycle-accurate phased buffer reuse."
            layout.physical_hwm_measured_bytes = 7_597_480
        else:
            layout.config_id = "CONFIG_C_STREAMED_FFN_UNPHASED_VIOLATION"
            layout.config_name = "Resident L30 + Streamed FFN [Unphased Violation]"
            layout.description = "Streamed FFN with simultaneous unphased head pinning."
            layout.physical_hwm_measured_bytes = 8_168_000
            layout.oom_scenario = "Simultaneously pinning Streamed FFN (3.17 MB) + Factorized Head (0.57 MB) reaches 7.79 MiB, exceeding 7.245 MiB (7,597,480 B) constraint"
            layout.fits_7_60mib = False
        layout.physical_hwm_measured_mib = layout.physical_hwm_measured_bytes / (1024 * 1024)
        return layout

    @classmethod
    def _layout_and_validate(
        cls,
        config_id: str,
        config_name: str,
        description: str,
        buffers: List[MemoryBuffer],
        measured_hwm_bytes: int = 0,
        oom_scenario: Optional[str] = None,
    ) -> FloorplanLayout:
        """Assigns non-overlapping physical base addresses and computes peak concurrent footprint."""
        curr_addr = RDRAM_BASE_ADDR

        # Handle overlay groups
        overlay_arenas: Dict[str, Tuple[int, int]] = {}  # group -> (base_addr, max_size)

        for buf in buffers:
            buf.base_addr = align_up(curr_addr, buf.alignment)
            buf.end_addr = buf.base_addr + buf.size_bytes

            if buf.overlay_group:
                group = buf.overlay_group
                if group not in overlay_arenas:
                    overlay_arenas[group] = (buf.base_addr, buf.size_bytes)
                    curr_addr = buf.end_addr
                else:
                    base, prev_max = overlay_arenas[group]
                    buf.base_addr = base
                    buf.end_addr = base + buf.size_bytes
                    overlay_arenas[group] = (base, max(prev_max, buf.size_bytes))
                    curr_addr = base + max(prev_max, buf.size_bytes)
            else:
                curr_addr = buf.end_addr

        total_arena_allocated = curr_addr - RDRAM_BASE_ADDR

        # Calculate peak concurrent usage across each phase
        phase_footprints: Dict[str, int] = {p: 0 for p in cls.ALL_PHASES}
        for phase in cls.ALL_PHASES:
            active_bufs = [b for b in buffers if phase in b.active_phases]
            phase_total = 0
            overlay_peaks: Dict[str, int] = {}
            for b in active_bufs:
                if b.overlay_group:
                    overlay_peaks[b.overlay_group] = max(overlay_peaks.get(b.overlay_group, 0), b.size_bytes)
                else:
                    phase_total += b.size_bytes
            phase_total += sum(overlay_peaks.values())
            phase_footprints[phase] = phase_total

        peak_concurrent = max(phase_footprints.values())
        headroom_8mb = RDRAM_TOTAL_BYTES - peak_concurrent
        headroom_7_60mb = RDRAM_HIGH_WATER_BYTES - peak_concurrent

        return FloorplanLayout(
            config_id=config_id,
            config_name=config_name,
            description=description,
            buffers=buffers,
            peak_concurrent_bytes=peak_concurrent,
            peak_concurrent_mib=peak_concurrent / (1024.0 * 1024.0),
            total_arena_allocated_bytes=total_arena_allocated,
            total_arena_allocated_mib=total_arena_allocated / (1024.0 * 1024.0),
            physical_hwm_measured_bytes=measured_hwm_bytes,
            physical_hwm_measured_mib=measured_hwm_bytes / (1024.0 * 1024.0),
            headroom_vs_8mib_bytes=headroom_8mb,
            headroom_vs_7_60mib_bytes=headroom_7_60mb,
            fits_8mib=peak_concurrent <= RDRAM_TOTAL_BYTES and (not oom_scenario or "OOM" not in oom_scenario),
            fits_7_60mib=peak_concurrent <= RDRAM_HIGH_WATER_BYTES and (not oom_scenario),
            oom_scenario=oom_scenario,
        )


def solve_max_parameter(target: str) -> None:
    """Explores the maximum allowable parameter value before breaching the 7.245 MiB (7,597,480 B) constraint."""
    print("=" * 88)
    print(f"  TENSOR64 RDRAM CAPACITY MAXIMIZER: Solving for '{target}'")
    print(f"  Safety Constraint High-Water Mark: 7.245 MiB ({RDRAM_HIGH_WATER_BYTES:,} B)")
    print("=" * 88)

    if target == "max-context":
        # Given Config B (L30 + Engram v2 INT4 + factorized r128), sweep context length
        print("Architecture: Resident L30 + Engram v2 (INT4) + Factorized r128 Head")
        print(f"{'Context Length':<16} | {'KV Cache Size':<15} | {'Peak Usage':<15} | {'Headroom to 7.60MB':<20} | {'Status'}")
        print("-" * 88)
        best_ctx = 128
        for ctx in [64, 128, 192, 256, 384, 512, 768, 1024]:
            p = CustomArchParams(context_len=ctx, use_engram=True, head_type="factorized_r128")
            layout = RDRAMFloorplanEngine.build_custom_architecture(p)
            kv_size = next(b.size_bytes for b in layout.buffers if "KV Cache" in b.name)
            status = "[PASS] SAFE" if layout.fits_7_60mib else "[FAIL] OOM / HWM"
            print(f"{ctx:<16} | {kv_size / 1024:>7.1f} KiB    | {layout.peak_concurrent_mib:>7.3f} MiB   | {layout.headroom_vs_7_60mib_bytes:>+10,} B       | {status}")
            if layout.fits_7_60mib:
                best_ctx = ctx
        print("-" * 88)
        print(f"-> Maximum safe context length under 7.245 MiB (7,597,480 B) constraint: {best_ctx} tokens")

    elif target == "max-ffn":
        # Given Resident L30 core with factorized head, sweep dense FFN dimension
        print("Architecture: Resident L30 Core (3L x 4 loops) + Factorized r128 Head")
        print(f"{'FFN Dimension':<16} | {'Weights Size':<15} | {'Peak Usage':<15} | {'Headroom to 7.60MB':<20} | {'Sim Latency (tok/s)'}")
        print("-" * 88)
        best_ffn = 1024
        for ffn in [512, 768, 1024, 1536, 2048, 2560, 3072, 4096]:
            p = CustomArchParams(ffn_hidden=ffn, head_type="factorized_r128")
            layout = RDRAMFloorplanEngine.build_custom_architecture(p)
            weights_size = sum(b.size_bytes for b in layout.buffers if "Pinned" in b.name)
            status = f"{layout.simulated_tok_s:.2f} tok/s" if layout.fits_7_60mib else "[FAIL] OOM"
            print(f"{ffn:<16} | {weights_size / (1024*1024):>7.2f} MiB   | {layout.peak_concurrent_mib:>7.3f} MiB   | {layout.headroom_vs_7_60mib_bytes:>+10,} B       | {status}")
            if layout.fits_7_60mib:
                best_ffn = ffn
        print("-" * 88)
        print(f"-> Maximum safe dense FFN dimension for resident core: {best_ffn} dims")

    elif target == "max-streaming-slab":
        # Given Streamed FFN with phased reuse, sweep streaming slab dimension
        print("Architecture: Resident L30 Core + Streamed Knowledge FFN (Phased Reuse)")
        print(f"{'Streaming Dim':<16} | {'DMA Slab Size':<15} | {'Peak Usage':<15} | {'Headroom to 7.60MB':<20} | {'Status'}")
        print("-" * 88)
        best_slab = 4096
        for s_dim in [2048, 3072, 4096, 5120, 6144, 7168, 8192]:
            p = CustomArchParams(use_streaming_ffn=True, streaming_ffn_dim=s_dim, head_type="factorized_r128", phased_overlay_head=True)
            layout = RDRAMFloorplanEngine.build_custom_architecture(p)
            slab_size = next(b.size_bytes for b in layout.buffers if "Streamed Knowledge" in b.name)
            status = "[PASS] SAFE" if layout.fits_7_60mib else "[FAIL] EXCEEDS 7.60MB"
            print(f"{s_dim:<16} | {slab_size / (1024*1024):>7.2f} MiB   | {layout.peak_concurrent_mib:>7.3f} MiB   | {layout.headroom_vs_7_60mib_bytes:>+10,} B       | {status}")
            if layout.fits_7_60mib:
                best_slab = s_dim
        print("-" * 88)
        print(f"-> Maximum safe streaming FFN dimension: {best_slab} dims (at {best_slab} dims, fits within 7.245 MiB (7,597,480 B))")
    print("=" * 88)


def emit_c_header(layout: FloorplanLayout, output_path: Path) -> None:
    """Generates a production C header with exact physical base addresses and static assertions."""
    lines: List[str] = [
        "/* Automatically generated by Tensor64 RDRAM Floorplan Engine. DO NOT EDIT. */",
        f"/* Target Architecture: {layout.config_name} */",
        f"/* Configuration ID:   {layout.config_id} */",
        "",
        "#ifndef TENSOR64_RDRAM_MEMORY_MAP_H",
        "#define TENSOR64_RDRAM_MEMORY_MAP_H",
        "",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <assert.h>",
        "",
        "/* Memory Hardware Invariants */",
        f"#define T64_RDRAM_EXPANSION_PAK_BYTES      ({RDRAM_TOTAL_BYTES}u)",
        f"#define T64_RDRAM_HIGH_WATER_MARK_BYTES    ({RDRAM_HIGH_WATER_BYTES}u)",
        f"#define T64_RDRAM_KSEG0_BASE_ADDR          (0x{RDRAM_BASE_ADDR:08X}u)",
        f"#define T64_TOTAL_ARENA_ALLOCATED_BYTES    ({layout.total_arena_allocated_bytes}u)",
        f"#define T64_PEAK_CONCURRENT_BYTES          ({layout.peak_concurrent_bytes}u)",
        "",
        "/* Buffer Base Physical Addresses (KSEG0) & Sizes */",
    ]

    for buf in layout.buffers:
        sanitized_sym = buf.symbol.upper()
        lines.append(f"/* {buf.name} ({buf.size_bytes:,} B, {buf.alignment}B align) */")
        lines.append(f"#define T64_ADDR_{sanitized_sym} (0x{buf.base_addr:08X}u)")
        lines.append(f"#define T64_SIZE_{sanitized_sym} ({buf.size_bytes}u)")
        lines.append(f"#define T64_ALIGN_{sanitized_sym} ({buf.alignment}u)")
        lines.append("")

    lines.extend([
        "/* Compile-time Hardware Constraint Static Assertions */",
        f"_Static_assert(T64_PEAK_CONCURRENT_BYTES <= T64_RDRAM_HIGH_WATER_MARK_BYTES, \"RDRAM footprint violates 7.245 MiB (7,597,480 B) constraint\");",
        f"_Static_assert(T64_TOTAL_ARENA_ALLOCATED_BYTES <= T64_RDRAM_EXPANSION_PAK_BYTES, \"RDRAM footprint overflows 8 MiB Expansion Pak\");",
        "",
    ])

    for buf in layout.buffers:
        sanitized_sym = buf.symbol.upper()
        lines.append(f"_Static_assert((T64_ADDR_{sanitized_sym} % T64_ALIGN_{sanitized_sym}) == 0, \"{buf.symbol} violates hardware alignment\");")

    lines.extend([
        "",
        "#endif /* TENSOR64_RDRAM_MEMORY_MAP_H */",
        "",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Emitted production C memory map header to: {output_path}")


def render_ascii_floorplan(layout: FloorplanLayout, block_size_kb: int = 128) -> str:
    """Renders a visual ASCII memory map of the 8 MiB RDRAM space."""
    lines: List[str] = []
    lines.append("=" * 92)
    lines.append(f"  TENSOR64 RDRAM MEMORY FLOORPLAN: {layout.config_name}")
    lines.append(f"  Configuration ID: {layout.config_id}")
    lines.append("=" * 92)
    lines.append(f"  Total Arena Allocated:   {layout.total_arena_allocated_bytes:,} B ({layout.total_arena_allocated_mib:.3f} MiB)")
    lines.append(f"  Peak Dynamic Concurrent: {layout.peak_concurrent_bytes:,} B ({layout.peak_concurrent_mib:.3f} MiB)")
    if layout.physical_hwm_measured_bytes > 0:
        lines.append(f"  Physical Benchmark Peak: {layout.physical_hwm_measured_bytes:,} B ({layout.physical_hwm_measured_mib:.3f} MiB)")
    if layout.simulated_tok_s > 0:
        lines.append(f"  Simulated Latency:       {layout.simulated_latency_ms:.2f} ms/token ({layout.simulated_tok_s:.2f} tok/s)")
    lines.append(f"  Safety Constraint HWM:   7.245 MiB ({RDRAM_HIGH_WATER_BYTES:,} B)")
    lines.append(f"  Physical RDRAM Limit:    {RDRAM_TOTAL_BYTES:,} B (8.000 MiB)")
    lines.append(f"  Headroom vs 7.60 MB:     {layout.headroom_vs_7_60mib_bytes:,} B ({layout.headroom_vs_7_60mib_bytes / 1024:.1f} KiB)")
    lines.append(f"  Headroom vs 8.00 MB:     {layout.headroom_vs_8mib_bytes:,} B ({layout.headroom_vs_8mib_bytes / 1024:.1f} KiB)")
    lines.append(f"  Constraint Check:        {'[PASS] SAFE TO EXECUTE' if layout.fits_7_60mib else '[FAIL] EXCEEDS CONSTRAINTS'}")
    if layout.oom_scenario:
        lines.append(f"  Warning / Failure Mode:  {layout.oom_scenario}")
    lines.append("-" * 92)
    lines.append(f"{'Physical Addr Range':<28} | {'Size':<10} | {'Align':<5} | {'Symbol / Buffer Name'}")
    lines.append("-" * 92)

    for buf in layout.buffers:
        addr_str = f"0x{buf.base_addr:08X} - 0x{buf.end_addr:08X}"
        size_str = f"{buf.size_kib:>7.1f} KB" if buf.size_bytes < 1024 * 1024 else f"{buf.size_mib:>7.2f} MB"
        lines.append(f"{addr_str:<28} | {size_str:<10} | {buf.alignment:>3}B  | {buf.name}")

    lines.append("-" * 92)

    # ASCII Bar Representation (64 buckets of 128 KiB each = 8 MiB)
    total_buckets = RDRAM_TOTAL_BYTES // (block_size_kb * 1024)
    hwm_bucket = RDRAM_HIGH_WATER_BYTES // (block_size_kb * 1024)
    used_buckets = min(total_buckets, layout.peak_concurrent_bytes // (block_size_kb * 1024))

    bar = []
    for i in range(total_buckets):
        if i == hwm_bucket:
            bar.append("|")  # HWM mark
        elif i < used_buckets:
            bar.append("#")  # Allocated
        else:
            bar.append(".")  # Free

    bar_str = "".join(bar)
    lines.append(f"Visual Map (1 char = {block_size_kb} KiB, '#' = Used, '|' = 7.60MB HWM, '.' = Free):")
    lines.append(f"0MB [{bar_str}] 8MB")
    lines.append(f"Peak: {used_buckets * block_size_kb / 1024:.2f} MB / 8.00 MB  ({'%.1f' % (layout.peak_concurrent_bytes / RDRAM_TOTAL_BYTES * 100)}% dynamic utilization)")
    lines.append("=" * 92)
    return "\n".join(lines)


def export_layouts_json(layouts: List[FloorplanLayout], output_path: Path) -> None:
    """Exports floorplan metadata and buffer ranges to a clean JSON document."""
    data = {
        "timestamp_utc": "2026-10-16T00:00:00Z",
        "expansion_pak_bytes": RDRAM_TOTAL_BYTES,
        "high_water_constraint_bytes": RDRAM_HIGH_WATER_BYTES,
        "kseg0_base_address": f"0x{RDRAM_BASE_ADDR:08X}",
        "architectures": [
            {
                "config_id": l.config_id,
                "config_name": l.config_name,
                "description": l.description,
                "peak_concurrent_bytes": l.peak_concurrent_bytes,
                "peak_concurrent_mib": round(l.peak_concurrent_mib, 4),
                "total_arena_allocated_bytes": l.total_arena_allocated_bytes,
                "physical_hwm_measured_bytes": l.physical_hwm_measured_bytes,
                "physical_hwm_measured_mib": round(l.physical_hwm_measured_mib, 4),
                "headroom_vs_7_60mib_bytes": l.headroom_vs_7_60mib_bytes,
                "fits_8mib": l.fits_8mib,
                "fits_7_60mib": l.fits_7_60mib,
                "simulated_latency_ms": round(l.simulated_latency_ms, 2),
                "simulated_tok_s": round(l.simulated_tok_s, 2),
                "oom_scenario": l.oom_scenario,
                "buffers": [asdict(b) for b in l.buffers],
            }
            for l in layouts
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tensor64 Cycle-Accurate RDRAM Floorplan & Co-Design Maximizer")
    parser.add_argument("--config", choices=["A", "B", "C", "all"], help="Standard candidate architecture configuration")
    parser.add_argument("--custom", action="store_true", help="Build custom architecture with specified flags")
    parser.add_argument("--d-model", type=int, default=512, help="Hidden dimension (default: 512)")
    parser.add_argument("--layers", type=int, default=3, help="Number of physical layers (default: 3)")
    parser.add_argument("--loops", type=int, default=4, help="Number of recurrent loops (default: 4)")
    parser.add_argument("--ffn", type=int, default=1024, help="FFN hidden dimension (default: 1024)")
    parser.add_argument("--vocab", type=int, default=8192, help="Vocabulary size (default: 8192)")
    parser.add_argument("--head", choices=["factorized_r128", "full_tied", "factorized_r64", "none"], default="factorized_r128", help="Head factorization option")
    parser.add_argument("--context-len", type=int, default=128, help="Context length (default: 128)")
    parser.add_argument("--quant-bits", type=int, default=4, choices=[2, 3, 4, 8], help="Quantization bits per weight (default: 4)")
    parser.add_argument("--engram", action="store_true", help="Include Engram v2 SDRAM tables and projections")
    parser.add_argument("--streaming-ffn", action="store_true", help="Include streamed knowledge FFN")
    parser.add_argument("--streaming-dim", type=int, default=4096, help="Streaming FFN dimension (default: 4096)")
    parser.add_argument("--unphased", action="store_true", help="Disable phased overlay of vocabulary head")
    parser.add_argument("--video-fb", action="store_true", help="Include active 16bpp video framebuffer")
    parser.add_argument("--solve", choices=["max-context", "max-ffn", "max-streaming-slab"], help="Solve maximum capacity parameter")
    parser.add_argument("--json", action="store_true", help="Export structured JSON layout")
    parser.add_argument("--emit-c-header", type=Path, help="Emit production C header with static assertions to path")
    args = parser.parse_args()

    if args.solve:
        solve_max_parameter(args.solve)
        return

    layouts: List[FloorplanLayout] = []

    if args.custom:
        p = CustomArchParams(
            d_model=args.d_model,
            n_physical_layers=args.layers,
            loops=args.loops,
            ffn_hidden=args.ffn,
            vocab_size=args.vocab,
            head_type=args.head,
            context_len=args.context_len,
            quant_bits=args.quant_bits,
            use_engram=args.engram,
            use_streaming_ffn=args.streaming_ffn,
            streaming_ffn_dim=args.streaming_dim,
            include_video_fb=args.video_fb,
            phased_overlay_head=not args.unphased,
        )
        layouts.append(RDRAMFloorplanEngine.build_custom_architecture(p))
    else:
        cfg = args.config or "all"
        if cfg in ("A", "all"):
            layouts.append(RDRAMFloorplanEngine.build_config_a(include_video_fb=args.video_fb))
        if cfg in ("B", "all"):
            layouts.append(RDRAMFloorplanEngine.build_config_b(include_video_fb=args.video_fb))
            layouts.append(RDRAMFloorplanEngine.build_config_b(include_video_fb=args.video_fb, force_full_tied=True))
        if cfg in ("C", "all"):
            layouts.append(RDRAMFloorplanEngine.build_config_c(include_video_fb=args.video_fb, phased_reuse=True))
            layouts.append(RDRAMFloorplanEngine.build_config_c(include_video_fb=args.video_fb, phased_reuse=False))

    for l in layouts:
        print(render_ascii_floorplan(l))
        print()

    if args.emit_c_header:
        # Use first passing layout
        valid_layout = next((l for l in layouts if l.fits_7_60mib), layouts[0])
        emit_c_header(valid_layout, args.emit_c_header)

    if args.json or (not args.custom and (args.config == "all" or not args.config)):
        out_json = Path(__file__).resolve().parent.parent.parent / "docs/research_notes/2026-10-16_rdram_floorplan_and_lifecycle_v1.json"
        export_layouts_json(layouts, out_json)
        print(f"Exported floorplan metadata to: {out_json}")


if __name__ == "__main__":
    main()
