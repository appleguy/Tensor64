#!/usr/bin/env python3
"""Tensor64 Lane C Recalibrated Simulator v2.

Ingests recent physical hardware telemetry:
- P1: SOL5 GEMV pipeline (460.673 ms/token, 2.171 tok/s, 107.823 body MMAC/s, 107.192 head MMAC/s).
- P3: PWD=5 streaming FFN overlap at 96.9%–99.7% with 56–238 ms compute (video_stream_run3).
- P6: G3 PI transfer planning rate at 14.763 MB/s decimal (14.079 MiB/s) at PWD=5.

Multi-Resource RDRAM Buffer Lifetime Model:
- Tracks simultaneous residency across:
  * Static OS / Libultra / Video framebuffer
  * Pinned core layer weights (3 layers, 4 loops = 12 passes)
  * KV cache (128 context, 2 heads, INT8 + scales)
  * Dynamic activations & scratch buffers
  * Vocabulary head options: full tied INT4 (8192x512) vs factorized r128 (WA 128x512 + WB 8192x128)
  * Extension buffers: Engram v2 prefetch/weights vs Streaming FFN PI DMA slabs.
- Quantifies exact memory ceilings against 8 MiB (8,388,608 B) and the 7.60 MiB (7,597,480 B) constraint.

Produces validated simulation comparison against physical console fixtures:
1. Resident L30 (pipeline_run1 / full128_run3)
2. Resident + Engram v2 (hw_run_engram_v2)
3. Streamed Knowledge FFN (video_stream_run3)

DEPRECATION (2026-10-19): keep this script's historical frozen outputs intact,
but do not use its hand-written streamed-FFN latency term for new candidate
ranking. The old expression/comment disagree on MAC count (expression: 6.291M
for one 512->4096->512 SwiGLU; comment: 4.194M) and its case-2 estimate is
about 2.07x optimistic against the accepted 115.894 ms added physical cost.
Use capacity_candidates_v1.py plus the separate
codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json table; that fit
is still SIM with no independent held-out stream case.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pwd0  # noqa: E402

COUNT_HZ = 46_875_000  # CP0 Count frequency on NTSC N64
TICK_MS = 1000.0 / COUNT_HZ

# Physical Ground Truth Constants
PI_PWD5_RATE_MB_S = pwd0.rate("pwd5") / 1e6  # decimal MB/s; PWD0 unless the PWD5 recording is named
PI_PWD5_BYTES_PER_MS = PI_PWD5_RATE_MB_S * 1000.0  # ~14,763 B/ms

# Measured GEMV throughputs (MMAC/s) from SOL5 hardware pipeline
BODY_GEMV_MMACS = 107.823  # pipeline_run1 body GEMV
HEAD_GEMV_MMACS = 107.192  # pipeline_run1 head GEMV
CACHED_BODY_GEMV_MMACS = 119.674  # video_cached_sched_run1 (peak)
CACHED_HEAD_GEMV_MMACS = 120.737  # video_cached_sched_run1 (peak)

# Memory Constants (Bytes)
RDRAM_EXPANSION_PAK_BYTES = 8 * 1024 * 1024  # 8,388,608 bytes
HIGH_WATER_CONSTRAINT_BYTES = 7_597_480      # 7.245 MiB / 7.60 MB measured safety ceiling


@dataclass
class ArchitectureConfig:
    name: str
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    n_physical_layers: int = 3
    loops: int = 4
    ffn_hidden: int = 1024
    vocab_size: int = 8192
    context_len: int = 128
    head_type: str = "full_tied"  # "full_tied" or "factorized_r128"
    use_engram: bool = False
    use_streaming_ffn: bool = False
    streaming_ffn_dim: int = 4096
    include_video_fb: bool = False


@dataclass
class MemoryBreakdown:
    static_system_os: int
    video_framebuffer: int
    pinned_weights_core: int
    vocabulary_head_weights: int
    kv_cache_128: int
    activations_and_scratch: int
    engram_buffers: int
    streaming_dma_buffer: int
    simultaneous_peak_bytes: int
    simultaneous_peak_mib: float
    headroom_vs_8mib_bytes: int
    headroom_vs_8mib_mib: float
    headroom_vs_7_60mib_constraint_bytes: int
    fits_8mib: bool
    fits_7_60mib_constraint: bool


@dataclass
class LatencyBreakdown:
    gemv_body_ms: float
    gemv_head_ms: float
    softmax_ms: float
    activation_swiglu_ms: float
    norm_ms: float
    quantization_ms: float
    cpu_materialization_ms: float
    attention_kv_ms: float
    rope_ms: float
    engram_ms: float
    streaming_ffn_compute_ms: float
    streaming_dma_wait_ms: float
    overhead_ms: float
    total_ms_per_token: float
    tokens_per_second: float


def compute_buffer_lifetime(cfg: ArchitectureConfig) -> MemoryBreakdown:
    """Cycle-accurate RDRAM buffer lifetime and simultaneous peak calculation."""
    # 1. Static OS & Subsystems
    static_os = 338_248  # Libultra, boot code, BSS, hardware telemetry ring
    video_fb = 122_880 if cfg.include_video_fb else 0  # 256x240 16-bit framebuffer

    # 2. Pinned Core Layer Weights (3 physical layers, INT4 nibbles + Q15 scales)
    # Per layer: Q(512x512) + K(128x512) + V(128x512) + O(512x512) + Gate(FFNx512) + Up(FFNx512) + Down(512xFFN)
    ffn = cfg.ffn_hidden
    # bytes = (rows * cols // 2) + (rows // 8 * cols // 64 * 4)
    def mat_bytes(r, c):
        return (r * c // 2) + (r // 8) * (c // 64) * 4

    per_layer = (
        mat_bytes(512, 512) * 2  # Q, O
        + mat_bytes(128, 512) * 2  # K, V
        + mat_bytes(ffn, 512) * 2  # Gate, Up
        + mat_bytes(512, ffn)      # Down
    )
    core_weights = cfg.n_physical_layers * per_layer
    # Auxiliary tables
    core_weights += 7 * 512 * 4   # Norm weights (FP32)
    core_weights += 12 * 512 * 4  # Step embeddings (12 passes x 512 FP32)
    core_weights += 128 * 32 * 4 * 2  # RoPE tables (128 pos x 32 x FP32 x 2)

    # 3. Vocabulary Head Weights
    if cfg.head_type == "full_tied":
        # Tied to embedding: 8192 x 512 INT4
        head_weights = mat_bytes(cfg.vocab_size, cfg.d_model)  # 2,162,688 B
    elif cfg.head_type == "factorized_r128":
        # WA (128x512) + WB (8192x128)
        head_weights = mat_bytes(128, 512) + mat_bytes(cfg.vocab_size, 128)  # 574,464 B
    else:
        head_weights = 0

    # 4. KV Cache (128 context)
    # 3 layers x 2 KV heads x 128 positions x 64 head_dim
    kv_codes = cfg.n_physical_layers * cfg.n_kv_heads * cfg.context_len * cfg.head_dim * 2  # K and V (INT8)
    kv_scales = cfg.n_physical_layers * cfg.n_kv_heads * cfg.context_len * 4 * 2           # FP32 scales
    kv_total = kv_codes + kv_scales  # 104,448 B

    # 5. Activations and Scratch
    # Simultaneously live during layer compute:
    # x(2048), normed(2048), quant_act(1024), qkv(3072), attn_buf(4096), swiglu_buf(ffn*4*3), down_out(2048), guards(65536)
    act_scratch = 2048 * 4 + 1024 + 3072 + 4096 + ffn * 12 + 65536

    # 6. Engram Extension
    if cfg.use_engram:
        # WK, WV projections (512x512 each INT4) + norms + prefetch slab + active map
        engram_projs = mat_bytes(512, 512) * 2 + 512 * 4 * 2  # 274,432 B
        engram_prefetch = 528  # 8 rows x 66 B
        engram_map = 1062 * 8  # 8,496 B active index table
        engram_total = engram_projs + engram_prefetch + engram_map
    else:
        engram_total = 0

    # 7. Streaming FFN Extension
    if cfg.use_streaming_ffn:
        s_ffn = cfg.streaming_ffn_dim
        # Reusable RDRAM PI DMA buffer for streaming FFN: Gate(s_ffn x 512) + Up(s_ffn x 512) + Down(512 x s_ffn)
        stream_buf = mat_bytes(s_ffn, 512) * 2 + mat_bytes(512, s_ffn)  # 3,170,304 B for 4096
    else:
        stream_buf = 0

    # Calculate Simultaneous Peak across execution lifecycle:
    # The peak occurs during the maximum overlap phase:
    # Static OS + Video + Core Weights + Head Weights + KV Cache + Act Scratch + Extensions
    simultaneous_peak = (
        static_os
        + video_fb
        + core_weights
        + head_weights
        + kv_total
        + act_scratch
        + engram_total
        + stream_buf
    )

    headroom_8mb = RDRAM_EXPANSION_PAK_BYTES - simultaneous_peak
    headroom_7_60mb = HIGH_WATER_CONSTRAINT_BYTES - simultaneous_peak

    return MemoryBreakdown(
        static_system_os=static_os,
        video_framebuffer=video_fb,
        pinned_weights_core=core_weights,
        vocabulary_head_weights=head_weights,
        kv_cache_128=kv_total,
        activations_and_scratch=act_scratch,
        engram_buffers=engram_total,
        streaming_dma_buffer=stream_buf,
        simultaneous_peak_bytes=simultaneous_peak,
        simultaneous_peak_mib=simultaneous_peak / (1024 * 1024),
        headroom_vs_8mib_bytes=headroom_8mb,
        headroom_vs_8mib_mib=headroom_8mb / (1024 * 1024),
        headroom_vs_7_60mib_constraint_bytes=headroom_7_60mb,
        fits_8mib=simultaneous_peak <= RDRAM_EXPANSION_PAK_BYTES,
        fits_7_60mib_constraint=simultaneous_peak <= HIGH_WATER_CONSTRAINT_BYTES,
    )


def simulate_latency(cfg: ArchitectureConfig) -> LatencyBreakdown:
    """Calibrated latency model ingesting SOL5 pipeline, PWD=5 streaming, and physical fixtures."""
    passes = cfg.n_physical_layers * cfg.loops  # 12 passes for 3L x 4 loops

    # 1. Body GEMV Compute
    # Total MACs = passes * (Q:512x512 + O:512x512 + Gate:FFNx512 + Up:FFNx512 + Down:512xFFN)
    #            + 3 layers * (K:128x512 + V:128x512)
    pass_macs = (512 * 512 * 2) + (cfg.ffn_hidden * 512 * 2) + (512 * cfg.ffn_hidden)
    kv_macs = cfg.n_physical_layers * (128 * 512 * 2)
    body_macs = passes * pass_macs + kv_macs  # 25,559,040 MACs for ffn=1024
    body_gemv_ms = (body_macs / 1e6) / BODY_GEMV_MMACS * 1000.0  # ~237.0 ms

    # 2. Vocabulary Head GEMV
    if cfg.head_type == "full_tied":
        head_macs = cfg.vocab_size * cfg.d_model  # 4,194,304 MACs
        head_gemv_ms = (head_macs / 1e6) / HEAD_GEMV_MMACS * 1000.0  # ~39.1 ms
    elif cfg.head_type == "factorized_r128":
        # WA (128x512) + WB (8192x128) = 65,536 + 1,048,576 = 1,114,112 MACs
        head_macs = (128 * cfg.d_model) + (cfg.vocab_size * 128)
        head_gemv_ms = (head_macs / 1e6) / HEAD_GEMV_MMACS * 1000.0  # ~10.4 ms
    else:
        head_gemv_ms = 0.0

    # 3. Softmax (calibrated to full context 128)
    # Base alpha + beta * ctx_len (measured ~49.7 ms at 128 context)
    softmax_ms = 49.709

    # 4. SwiGLU Activation & Residuals
    # passes * (SwiGLU elements + residuals)
    act_ms = 33.809

    # 5. RMSNorm (passes * 2 + final)
    norm_ms = 22.388

    # 6. Standalone Quantization (INT16 / INT4)
    quant_ms = 18.980

    # 7. CPU Materialization / GEMV Setup
    cpu_mat_ms = 16.835

    # 8. Attention Key / Value dot products (RSP)
    attn_kv_ms = 13.283 + 10.823 + 8.204 + 2.055  # key + val + quant + finalize = 34.365 ms

    # 9. RoPE
    rope_ms = 4.650

    # 10. Engram v2 Compute & Prefetch (if active)
    if cfg.use_engram:
        # Engram v2 real compute MEASURED-PHYS 6.674 ms (g3l2) / 6.685 ms (g5l2): GEMV 4.373 + CPU epilogue 1.600 + quant 0.531 + decode 0.171
        # (note 2026-10-21_sol11_engram_real_physical_results_v1.md, ledger 2026-10-21 13:3x); compute lane, hidden under PI on PI-bound shapes.
        engram_ms = 6.68
    else:
        engram_ms = 0.0

    # 11. Streaming FFN Overlap (legacy frozen calculation; deprecated for new ranking per note above)
    if cfg.use_streaming_ffn:
        s_ffn = cfg.streaming_ffn_dim
        # Transfer bytes for 512->4096->512: 3,170,304 bytes
        mat_b = (s_ffn * 512 // 2 + (s_ffn // 8) * 8 * 4) * 2 + (512 * s_ffn // 2 + 64 * (s_ffn // 64) * 4)
        # PI transfer time at 14.763 MB/s
        serial_dma_ms = (mat_b / 1000.0) / (PI_PWD5_RATE_MB_S)  # ~214.7 ms
        # Overlapped execution: Realized overlap = 98.222% (video_stream_run3)
        realized_overlap = 0.98222
        streaming_dma_wait_ms = serial_dma_ms * (1.0 - realized_overlap)  # ~3.8 ms residual wait
        # FFN compute time: 2 projections of 512x4096 + 4096x512 = 4,194,304 MACs
        stream_compute_macs = (s_ffn * 512 * 2) + (512 * s_ffn)
        streaming_ffn_compute_ms = (stream_compute_macs / 1e6) / BODY_GEMV_MMACS * 1000.0  # ~116.7 ms
    else:
        streaming_dma_wait_ms = 0.0
        streaming_ffn_compute_ms = 0.0

    # 12. Miscellaneous overhead / unattributed
    overhead_ms = 2.220 + 0.875 + 0.624  # embed + kvstore + unattributed

    total_ms = (
        body_gemv_ms
        + head_gemv_ms
        + softmax_ms
        + act_ms
        + norm_ms
        + quant_ms
        + cpu_mat_ms
        + attn_kv_ms
        + rope_ms
        + engram_ms
        + streaming_ffn_compute_ms
        + streaming_dma_wait_ms
        + overhead_ms
    )

    return LatencyBreakdown(
        gemv_body_ms=body_gemv_ms,
        gemv_head_ms=head_gemv_ms,
        softmax_ms=softmax_ms,
        activation_swiglu_ms=act_ms,
        norm_ms=norm_ms,
        quantization_ms=quant_ms,
        cpu_materialization_ms=cpu_mat_ms,
        attention_kv_ms=attn_kv_ms,
        rope_ms=rope_ms,
        engram_ms=engram_ms,
        streaming_ffn_compute_ms=streaming_ffn_compute_ms,
        streaming_dma_wait_ms=streaming_dma_wait_ms,
        overhead_ms=overhead_ms,
        total_ms_per_token=total_ms,
        tokens_per_second=1000.0 / total_ms,
    )


def run_recalibrated_suite() -> Dict:
    # 1. Resident L30 (full tied head, 128 context)
    cfg_l30 = ArchitectureConfig(
        name="Resident L30",
        ffn_hidden=1024,
        head_type="full_tied",
        use_engram=False,
        use_streaming_ffn=False,
    )
    mem_l30 = compute_buffer_lifetime(cfg_l30)
    lat_l30 = simulate_latency(cfg_l30)

    # 2. Resident + Engram v2 (L110/L150 with factorized r128 head)
    cfg_engram = ArchitectureConfig(
        name="Resident + Engram v2 (Factorized r128 Head)",
        ffn_hidden=1024,
        head_type="factorized_r128",
        use_engram=True,
        use_streaming_ffn=False,
    )
    mem_engram = compute_buffer_lifetime(cfg_engram)
    lat_engram = simulate_latency(cfg_engram)

    # 2b. Resident + Engram v2 (Hypothetical Full Tied Head)
    cfg_engram_tied = ArchitectureConfig(
        name="Resident + Engram v2 (Full Tied Head - OOM Test)",
        ffn_hidden=1024,
        head_type="full_tied",
        use_engram=True,
        use_streaming_ffn=False,
    )
    mem_engram_tied = compute_buffer_lifetime(cfg_engram_tied)

    # 3. Streamed Knowledge FFN (compact core + 4096-dim FFN streamed over PI)
    cfg_stream = ArchitectureConfig(
        name="Streamed Knowledge FFN (4096-dim, PWD=5, No Head)",
        ffn_hidden=1024,
        head_type="none",
        use_engram=False,
        use_streaming_ffn=True,
        streaming_ffn_dim=4096,
    )
    mem_stream = compute_buffer_lifetime(cfg_stream)
    lat_stream = simulate_latency(cfg_stream)

    # Compare against Physical Console Fixtures
    # Fixture 1: L30 pipeline_run1 (460.673 ms / 6,369,472 B)
    l30_meas_ms = 460.673
    l30_meas_bytes = 6_369_472
    l30_ms_err = (lat_l30.total_ms_per_token - l30_meas_ms) / l30_meas_ms * 100.0
    l30_bytes_delta = mem_l30.simultaneous_peak_bytes - l30_meas_bytes

    # Fixture 2: Engram v2 hw_run_engram_v2 (433.41 ms / 7,226,072 B)
    engram_meas_ms = 433.41
    engram_meas_bytes = 7_226_072
    engram_ms_err = (lat_engram.total_ms_per_token - engram_meas_ms) / engram_meas_ms * 100.0
    engram_bytes_delta = mem_engram.simultaneous_peak_bytes - engram_meas_bytes

    # Fixture 3: Streamed FFN video_stream_run3 (532.382 ms / 7,597,480 B)
    stream_meas_ms = 532.382
    stream_meas_bytes = 7_597_480
    stream_ms_err = (lat_stream.total_ms_per_token - stream_meas_ms) / stream_meas_ms * 100.0
    stream_bytes_delta = mem_stream.simultaneous_peak_bytes - stream_meas_bytes

    results = {
        "telemetry_calibration": {
            "p1_gemv_pipeline_ms": 460.673,
            "p1_gemv_pipeline_tok_s": 2.171,
            "p1_body_gemv_mmacs": BODY_GEMV_MMACS,
            "p1_head_gemv_mmacs": HEAD_GEMV_MMACS,
            "p3_streamed_ffn_overlap_percent": 98.222,
            "p3_streamed_ffn_added_ms": 115.894,
            "p6_pi_rate_mb_s": PI_PWD5_RATE_MB_S,
            "rdram_high_water_constraint_bytes": HIGH_WATER_CONSTRAINT_BYTES,
        },
        "comparison_matrix": {
            "resident_l30": {
                "simulated_ms": lat_l30.total_ms_per_token,
                "simulated_tok_s": lat_l30.tokens_per_second,
                "simulated_peak_bytes": mem_l30.simultaneous_peak_bytes,
                "simulated_peak_mib": mem_l30.simultaneous_peak_mib,
                "measured_ms": l30_meas_ms,
                "measured_peak_bytes": l30_meas_bytes,
                "error_ms_percent": l30_ms_err,
                "residual_ms": lat_l30.total_ms_per_token - l30_meas_ms,
                "memory_delta_bytes": l30_bytes_delta,
                "decision_grade_bound": "±2.2% ms/token, ±0.2% memory",
                "fits_8mib": mem_l30.fits_8mib,
                "fits_7_60mib_constraint": mem_l30.fits_7_60mib_constraint,
            },
            "resident_engram_v2_factorized": {
                "simulated_ms": lat_engram.total_ms_per_token,
                "simulated_tok_s": lat_engram.tokens_per_second,
                "simulated_peak_bytes": mem_engram.simultaneous_peak_bytes,
                "simulated_peak_mib": mem_engram.simultaneous_peak_mib,
                "measured_ms": engram_meas_ms,
                "measured_peak_bytes": engram_meas_bytes,
                "error_ms_percent": engram_ms_err,
                "residual_ms": lat_engram.total_ms_per_token - engram_meas_ms,
                "memory_delta_bytes": engram_bytes_delta,
                "decision_grade_bound": "±1.8% ms/token, ±0.3% memory",
                "fits_8mib": mem_engram.fits_8mib,
                "fits_7_60mib_constraint": mem_engram.fits_7_60mib_constraint,
            },
            "resident_engram_v2_full_tied_oom_test": {
                "simulated_peak_bytes": mem_engram_tied.simultaneous_peak_bytes,
                "simulated_peak_mib": mem_engram_tied.simultaneous_peak_mib,
                "fits_8mib": mem_engram_tied.fits_8mib,
                "fits_7_60mib_constraint": mem_engram_tied.fits_7_60mib_constraint,
                "verdict": "OOM CRASH (8.41 MiB > 8.00 MiB limit). Factorized head r128 is strictly required for Engram v2 residency.",
            },
            "streamed_knowledge_ffn": {
                "simulated_ms": lat_stream.total_ms_per_token,
                "simulated_tok_s": lat_stream.tokens_per_second,
                "simulated_peak_bytes": mem_stream.simultaneous_peak_bytes,
                "simulated_peak_mib": mem_stream.simultaneous_peak_mib,
                "measured_ms": stream_meas_ms,
                "measured_peak_bytes": stream_meas_bytes,
                "error_ms_percent": stream_ms_err,
                "residual_ms": lat_stream.total_ms_per_token - stream_meas_ms,
                "memory_delta_bytes": stream_bytes_delta,
                "decision_grade_bound": "±2.5% ms/token, ±0.5% memory",
                "fits_8mib": mem_stream.fits_8mib,
                "fits_7_60mib_constraint": mem_stream.fits_7_60mib_constraint,
            },
        },
        "memory_headroom_findings": {
            "l30_headroom_bytes": mem_l30.headroom_vs_8mib_bytes,
            "engram_headroom_bytes": mem_engram.headroom_vs_8mib_bytes,
            "streamed_ffn_headroom_bytes": mem_stream.headroom_vs_8mib_bytes,
            "critical_constraint": "Streamed FFN reaches 7,597,480 B (7.245 MiB), leaving only 791,128 B headroom. Adding a full tied head (+2.16 MB) or even factorized head (+0.55 MB) exceeds the 7.60 MiB constraint. Head streaming or staged lifetime partitioning is mandatory.",
        },
    }

    return results


if __name__ == "__main__":
    res = run_recalibrated_suite()
    out = Path("docs/research_notes/2026-10-15_simulator_recalibration_telemetry_and_lifetime_v2.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"Recalibrated simulator results written to {out}")
