#!/usr/bin/env python3
"""Generate a source-bound, per-steady-token G3 Tick/numerics inventory.

Counts are Tick semantic events, not executed primitive instructions. Service
prices remain conditional and are never summed into a token wall-time claim.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "codesign/numerics_inventory"
SKILL_ROOT = Path("/Volumes/NVM/n64-research/skills/n64-numerics")

PROFILE = {
    "cache_profile": "cold-traced",
    "tile_profile": "synthetic-cold",
    "unpack_profile": "synthetic-cold",
    "wb_profile": "clean-traced",
    "numerics_profile": "synthetic-warm",
    "dma_profile": "pi_idle_lower",
}
PROFILE_NAME = "conditional-calibrated"

SOURCE_FILES = (
    "codesign/tick_e2e/g3_recipe.py",
    "codesign/tick_e2e/service_catalog.py",
    "codesign/tick_e2e/event_ir.py",
    "codesign/tick_e2e/inventory.py",
    "codesign/tick_e2e/imem_paging.py",
    "codesign/tick_e2e/attention.py",
    "codesign/tick_e2e/gemv_kernel.py",
    "codesign/tick_e2e/tile_kernel.py",
    "codesign/tick_e2e/ffn_overlap.py",
    "codesign/tick_e2e/epilogue_cost.py",
    "codesign/tick_e2e/epilogue_cost_calibration.json",
    "codesign/tick_e2e/cpu_numerics_stream.py",
    "codesign/tick_e2e/cpu_numerics_stream_calibration.json",
    "codesign/tick_e2e/coord_memory.py",
    "codesign/tick_e2e/coord_memory_calibration.json",
    "codesign/tick_e2e/cache_invalidate_primitive_calibration.json",
    "codesign/tick_e2e/sp_dma_count_spin.py",
    "codesign/tick_e2e/sp_dma_count_spin_calibration.json",
    "codesign/tick_e2e/rsp_numerics_stream.py",
    "codesign/tick_e2e/rsp_numerics_stream_calibration.json",
    "codesign/tick_e2e/g3_sp_dma_geometry_calibration.json",
    "codesign/tick_e2e/sampler_calibration.json",
    "codesign/tick_e2e/cache_wrapper_calibration.json",
    "codesign/tick_e2e/attention_cache_calibration.json",
    "codesign/tick_e2e/cache_wb_calibration.json",
    "codesign/tick_e2e/unpack_calibration.json",
    "codesign/tick_e2e/tile_epilogue_calibration.json",
    "codesign/tick_e2e/scaled_group_calibration.json",
    "codesign/tick_e2e/cpu_whole_numerics_calibration.json",
    "codesign/tick_e2e/rsp_tile_counter_calibration.json",
    "codesign/tick_e2e/g3_sp_dma_occupancy_calibration.json",
    "codesign/event_sim/g3_sim.py",
    "codesign/event_sim/g3_edges.py",
    "codesign/numerics_v1/tick_inventory.py",
    "codesign/numerics_v1/FLOAT32_CENSUS.md",
    "benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h",
    "benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h",
    "benchmarks/n64/g3_champ16k_runtime_v1/input_row.h",
    "benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h",
    "benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h",
    "benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h",
    "benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.c",
    "benchmarks/n64/heldout_x5_v6/x5v6_main.c",
    "benchmarks/n64/heldout_x5_v6/x5v6_common.h",
    "benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h",
    "benchmarks/n64/kernels/norm_quant.c",
    "benchmarks/n64/kernels/rope.c",
    "benchmarks/n64/kernels/kv_store.c",
    "benchmarks/n64/kernels/swiglu.c",
    "benchmarks/n64/kernels/rsp_attention_kv.S",
    "benchmarks/n64/kernels/rsp_scaled_i4.S",
    "docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md",
)


# Entries correspond to source-level binary32 work on the G3 call path. The
# event IDs are Tick blocks; event counts do not imply primitive instruction
# counts. Error evidence is deliberately limited to existing final.pt studies.
FLOAT32_OPS = (
    {
        "id": "input-row-decode",
        "operation": "int4_code * Q15_scale -> f32 activation",
        "sources": ["benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:g3_input_decode"],
        "tick_operations": ["input_decode"],
        "tick_event_id_patterns": [r"^token\.input_decode$"],
        "candidate_fixed_point": "Keep the packed signed int4 code and Q15 scale; carry the scale into integer consumers or materialize a documented Q-format with s32 products.",
        "candidate_unit": "CPU or RSP fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "No end-to-end G3 fixed-point decode price."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Measure activation and downstream token error on final.pt; exact asset-code decode does not bound later f32 multiply/rounding."},
    },
    {
        "id": "rmsnorm",
        "operation": "f32 sum-square, mean/epsilon, sqrt/reciprocal, gain multiply",
        "sources": ["benchmarks/n64/kernels/norm_quant.c:t64_norm_quant", "benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:g3_trained_route"],
        "tick_operations": ["norm_quant", "trained_router"],
        "candidate_fixed_point": "Per-row power-of-two scale; signed 11-bit codes; s32 sum of squares; integer square root/reciprocal; explicit s64 epsilon correction.",
        "candidate_unit": "CPU integer or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "Tick prices only the whole 512-element norm/quant kernel under an explicit synthetic-warm profile; the integer alternative is unpriced."},
        "error_evidence": {"status": "EMPIRICAL_AND_CONDITIONAL_BOUND", "checkpoint_sha256": "81bf07a6c02f0086c2978d7c758e6ee64e724da0b8bacd165f2ede053d15d221", "vectors": 2688, "max_abs_error": 0.014155433, "conditional_bound": "final.pt per-vector real-arithmetic bound 0.03444845..0.74431497; excludes float scale construction, weight quantization and downstream error", "source": "codesign/numerics_v1/FLOAT32_CENSUS.md"},
    },
    {
        "id": "q6-epilogue",
        "operation": "s32 Q6 dot * f32 activation scale -> f32",
        "sources": ["benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:g3_tile_epilogue", "benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:g3_rank_head", "benchmarks/n64/heldout_x5_v6/x5v6_main.c:rsp_gemv"],
        "tick_operations": ["q6_to_float", "tile_epilogue"],
        "candidate_fixed_point": "s32 dot * unsigned Q0.31 scale -> signed Q16.16 with s64 product, nearest-ties-away rounding and overflow rejection.",
        "candidate_unit": "CPU integer",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "No complete candidate ABI or per-token price; see measured precomputed-Q31 warm window, which excludes current float-scale conversion."},
        "error_evidence": {"status": "EMPIRICAL_AND_FORMAL_CONDITIONAL", "checkpoint_sha256_prefix": "81bf07a6", "head_a_max_abs_error": 0.00000858307, "head_b_max_abs_error": 0.0000114441, "both_head_logit_max_abs_error": 0.0002359152, "both_head_top1_changes": 0, "formal_bound": "abs(dot)/2^38 + 2^-17 for representable scale/output; excludes upstream dot and downstream requantization", "source": "codesign/numerics_v1/FLOAT32_CENSUS.md"},
    },
    {
        "id": "rope",
        "operation": "f32 complex rotation: multiply/add/sub using sin/cos tables",
        "sources": ["benchmarks/n64/kernels/rope.c:t64_rope"],
        "tick_operations": ["rope"],
        "candidate_fixed_point": "Q1.15 sin/cos table and signed Q-format activation products accumulated in s32/s64 with explicit rounded shift.",
        "candidate_unit": "CPU or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "No G3 RoPE operation price or source-linked dynamic count."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Evaluate full-context final.pt RoPE error and top-1 changes; no cheap bound is recorded."},
    },
    {
        "id": "kv-scale-quantize",
        "operation": "f32 max/scale, reciprocal/multiply, round-to-int8 K/V cache",
        "sources": ["benchmarks/n64/kernels/kv_store.c:t64_kv_store_ctx"],
        "tick_operations": ["kv_store"],
        "candidate_fixed_point": "Keep existing symmetric int8 K/V codes and per-head scale; compute/update scale and code conversion with a fixed-point max/reciprocal contract.",
        "candidate_unit": "CPU or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "KV quantization is not separately priced by Tick or the skill tables."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Measure final.pt per-position K/V quantization error and long-context attention/token effects."},
    },
    {
        "id": "attention-score-softmax",
        "operation": "f32 score scaling, max subtraction, exp, sum, reciprocal/divide and probability quantization",
        "sources": ["benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline"],
        "tick_operations": ["attention_finish", "ordered_softmax_quant"],
        "candidate_fixed_point": "Q8.8 scores; Q0.24 exp(-delta) lookup/interpolation; u32 accumulation and Q16.16 normalized probabilities.",
        "candidate_unit": "CPU or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "Tick exposes a whole attention block but has no priced fixed-point softmax alternative."},
        "error_evidence": {"status": "EMPIRICAL_AND_CONDITIONAL_BOUND", "checkpoint_sha256_prefix": "81bf07a6", "vectors": 10240, "max_probability_abs_error": 0.000937522, "argmax_changes": 4, "conditional_bound": 0.008309960, "bound_scope": "up to 8 keys; excludes Q/K quantization, value aggregation and guest pipeline", "source": "codesign/numerics_v1/FLOAT32_CENSUS.md"},
    },
    {
        "id": "attention-value-weighting",
        "operation": "f32 probability * f32 value scale/value and per-head accumulation",
        "sources": ["benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline"],
        "tick_operations": ["attention_finish"],
        "candidate_fixed_point": "Quantized probabilities and int8 V codes with per-head scales; s32/s64 weighted accumulation followed by explicit requantization.",
        "candidate_unit": "CPU or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "The softmax-only experiment does not price or bound the value aggregate."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Run final.pt value-aggregation and full-attention parity/error before assigning a bound."},
    },
    {
        "id": "activation-quantize",
        "operation": "f32 absmax/scale, reciprocal/multiply, round-to-s16 and group sums",
        "sources": ["benchmarks/n64/kernels/norm_quant.c:t64_quantize_act"],
        "tick_operations": ["activation_quant", "norm_quant"],
        "candidate_fixed_point": "Explicit fixed scale and integer RNE/clamp to signed 16-bit codes; checked s32 group sums; preserve scale in a fixed Q format.",
        "candidate_unit": "CPU integer or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "Tick's conditional whole-kernel physical fit is not an instruction-level fixed-point price."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Test final.pt activation-code changes and downstream logit/top-1 effects for each actual quantization boundary."},
    },
    {
        "id": "swiglu",
        "operation": "f32 exp, reciprocal/divide and gate*up multiplication",
        "sources": ["benchmarks/n64/kernels/swiglu.c:t64_swiglu", "benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:g3_ffn_overlap"],
        "tick_operations": ["cpu"],
        "tick_event_id_patterns": [r"^p[0-9]{2}\.swiglu_(shared|expert)$"],
        "candidate_fixed_point": "Pinned sigmoid/SiLU LUT in a documented Q format, integer gate*up product and rounded requantization; include LUT domain/saturation policy.",
        "candidate_unit": "CPU integer or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "No G3 fixed-point SwiGLU price; warm whole-f32 kernel calibration is not a fixed alternative."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Characterize LUT error and final.pt blockwise/greedy token effects; no final.pt bound is available."},
    },
    {
        "id": "residual-add",
        "operation": "f32 residual and routed-residual additions",
        "sources": ["benchmarks/n64/kernels/swiglu.c:t64_vec_add", "benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:g3_ffn_overlap"],
        "tick_operations": ["residual_add", "routed_residual_add", "engram_apply"],
        "candidate_fixed_point": "Scale-aligned signed integer add in s32 with checked overflow and a declared rounding/renormalization boundary.",
        "candidate_unit": "CPU integer or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "Warm whole-f32 residual kernel fit exists; runtime-bound G3 and fixed-point prices remain unknown."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Measure final.pt residual and routed-residual ranges, overflow margin and downstream token error."},
    },
    {
        "id": "trained-router",
        "operation": "f32 RMS normalization, router dot/accumulation, softmax exp and gate",
        "sources": ["benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:g3_trained_route"],
        "tick_operations": ["trained_router", "router_input", "route_publish"],
        "candidate_fixed_point": "Q8.8 router logits; Q0.24 exp lookup/interpolation; u32 denominator and Q16.16 gate. Keep a CPU float argmax/unique check if route identity is required.",
        "candidate_unit": "CPU or RSP fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "Router-gate Tick alternatives are unpriced; synthetic solver prices are not physical prices."},
        "error_evidence": {"status": "EMPIRICAL_AND_CONDITIONAL_BOUND", "checkpoint_sha256_prefix": "81bf07a6", "vectors": 640, "max_gate_abs_error": 0.000775874, "argmax_changes": 1, "route_preserving_variant_changes": 0, "conditional_bound": 0.00879842, "bound_scope": "at most 10 representable logits; excludes upstream dot/float errors and clipping", "source": "codesign/numerics_v1/FLOAT32_CENSUS.md"},
    },
    {
        "id": "engram",
        "operation": "f32 row decode, RMS normalize, dot/gate, sigmoid and value update",
        "sources": ["benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h:engram_real"],
        "tick_operations": ["engram_projection", "engram_apply"],
        "tick_event_id_patterns": [r"^token\.engram_(cpu|projection|apply)(\.|$)"],
        "candidate_fixed_point": "Integer row scales and RMS normalization, fixed-point dot/scale and LUT sigmoid, then scale-aligned integer residual update.",
        "candidate_unit": "CPU integer or RSP VU fixed-point",
        "candidate_cost": {"value": None, "unit": "cp0_tick/token", "provenance": "UNKNOWN", "reason": "No per-token real-Engram numeric service price or complete candidate evaluation."},
        "error_evidence": {"status": "NEXT_STEP", "detail": "Use final.pt Engram inputs for row-scale/RMS/LUT error and end-to-end token comparison."},
    },
)


UNIT_COST_REFERENCES = (
    {
        "id": "cpu-integer-documented",
        "unit": "CPU",
        "format": "32/64-bit integer",
        "cost": {"value": 1, "unit": "PClock delay per generic instruction", "provenance": "DOCUMENTED"},
        "scope": "Generic documented delay only; selected cached diagnostic streams measured; general per-op latency/throughput remains unknown.",
        "source": "n64-numerics/SKILL.md §VR4300 integer, memory and FPU; NEC VR430X Chapter 3",
    },
    {
        "id": "cpu-multiply-divide-documented",
        "unit": "CPU",
        "format": "integer MULT/DIV HI:LO",
        "cost": {"values_pclock_full_pipeline_stall": {"MULT/U": 5, "DIV/U": 37, "DMULT/U": 8, "DDIV/U": 69}, "provenance": "DOCUMENTED"},
        "scope": "Manual full-pipeline stalls, not physical N64 timing or issue interval.",
        "source": "n64-numerics/SKILL.md §VR4300 integer, memory and FPU; NEC VR430X Table 3-12",
    },
    {
        "id": "cpu-fpu-documented",
        "unit": "CPU FPU",
        "format": "IEEE binary32 S / binary64 D",
        "cost": {"pclock_delay": {"add_sub_S_D": 3, "mul_S": 5, "mul_D": 8, "div_sqrt_S": 29, "div_sqrt_D": 58, "abs_mov_neg": 1, "round_trunc_ceil_floor_to_W_L": 5, "S_to_D": 1, "D_to_S": 2, "W_L_to_S_D": 5, "compare": 1}, "provenance": "DOCUMENTED"},
        "scope": "Latency/delay table only; dependent consumer interlock typically +1 PClock; measured diagnostic streams cover selected cases only; G3 dynamic mapping remains unknown.",
        "source": "n64-numerics/SKILL.md §VR4300 integer, memory and FPU; NEC VR430X Table 7-14",
    },
    {
        "id": "rsp-vu-documented",
        "unit": "RSP VU",
        "format": "8 x s16 lanes; 48-bit per-lane accumulator",
        "cost": {"value": 1, "unit": "nominal eligible issue cycle; dependent result latency 4 cycles", "provenance": "DOCUMENTED"},
        "scope": "Pipeline rules only; exact per-op latency, pairing and physical throughput unknown.",
        "source": "n64-numerics/SKILL.md §RSP scalar unit and vector unit; SGI RSP Programmer's Guide",
    },
    {
        "id": "cpu-scalar-gemv-measured",
        "unit": "CPU",
        "format": "INT8 x INT8 or INT4 x INT8",
        "cost": {"int8_ticks_per_mac": 10.75, "int4_ticks_per_mac": 12.9, "provenance": "MEASURED-PHYS"},
        "scope": "One compiled C loop; not a CPU ceiling or optimized GEMV rate.",
        "source": "n64-numerics/SKILL.md §Existing physical workload costs; probe_rom2 `gemv_fast`",
    },
    {
        "id": "rsp-gemv-measured",
        "unit": "RSP",
        "format": "INT4 GEMV body/head",
        "cost": {"body_mmac_per_second": 120.662, "head_mmac_per_second": 121.866, "provenance": "MEASURED-PHYS"},
        "scope": "Whole-workload throughput, not per-instruction issue rate or per-op latency.",
        "source": "n64-numerics/SKILL.md §Existing physical workload costs; SOL5 RSP pipeline results",
    },
    {
        "id": "cpu-uncached-access-measured",
        "unit": "CPU memory",
        "format": "uncached RDRAM lw/ld/sw",
        "cost": {"median_count_ticks": {"lw": 17.84, "ld": 18.63, "sw": 8.39}, "provenance": "MEASURED-PHYS"},
        "scope": "Uncached probe case only; not cached arithmetic or universal memory cost.",
        "source": "n64-numerics/SKILL.md §Existing physical workload costs; probe_rom2",
    },
    {
        "id": "sp-dma-measured",
        "unit": "DMA (SP)",
        "format": "RDRAM <-> DMEM transfer",
        "cost": {"direct_blocking_call_ticks": "~126.8 + 0.1127*bytes (through 4 KiB)", "provenance": "MEASURED-PHYS"},
        "scope": "rsp_load_data API-to-return; not RSP bus occupancy or RSPQ submission/drain.",
        "source": "n64-numerics/SKILL.md §Existing physical workload costs; probe_rom2 rsp_load_data",
    },
)


PROBES = (
    {"id": "cpu-int-pipeline", "status": "measured-partial-needs-domain-expansion", "runtime_relevance": "direct", "scope": "VR4300 32/64-bit integer ALU; MULT/DMULT plus HI/LO consumers; DIV/DDIV dependent and independent; load-use, branch and load/store formats.", "skill_probe": "PROBES.md #1"},
    {"id": "cpu-fpu-pipeline", "status": "measured-partial-needs-domain-expansion", "runtime_relevance": "direct", "scope": "F32 add/mul/div/sqrt/conversion as dependent chains and independent streams; FCSR, FR, denormals and exception behavior.", "skill_probe": "PROBES.md #2"},
    {"id": "cpu-load-branch-hazards", "status": "needs-console-probe", "runtime_relevance": "direct", "scope": "G3 CPU load-use and branch-delay behavior across cache hits/misses; vary integer/FPU loads and taken/not-taken branches.", "skill_probe": "PROBES.md #3"},
    {"id": "rsp-su-vu-pipeline", "status": "measured-partial-needs-domain-expansion", "runtime_relevance": "direct", "scope": "Per-op G3 VU/SU cost, ACC/VSAR, vector loads and legal/illegal SU+VU pair throughput and hazards.", "skill_probe": "PROBES.md #4"},
    {"id": "rsp-dmem-access", "status": "needs-console-probe", "runtime_relevance": "direct", "scope": "G3 RSP aligned/unaligned scalar/vector DMEM loads and stores, merge/boundary behavior, and dependent-use timing.", "skill_probe": "PROBES.md #5"},
    {"id": "sp-dma-boundaries", "status": "measured-partial-needs-domain-expansion", "runtime_relevance": "direct", "scope": "GEMV/attention internal SP DMA size, direction, alignment, launch/first-byte/completion; active+pending queue and CPU activity. Tick omits these kernel-internal DMA edges.", "skill_probe": "PROBES.md #6"},
    {"id": "cpu-rsp-handoff", "status": "measured-partial-needs-domain-expansion", "runtime_relevance": "direct", "scope": "G3 submit/syncpoint/wait and tile-counter polling; start-to-first-op, poll CPU cost, queue occupancy and same-ROM interrupt/event-wait comparison.", "skill_probe": "PROBES.md #6"},
    {"id": "cache-coherence", "status": "measured-partial-needs-domain-expansion", "runtime_relevance": "direct", "scope": "G3 writeback/invalidate lengths and line states; dirty-neighbor correctness; CPU/RSP DMA ownership and warm/cold cache costs.", "skill_probe": "PROBES.md #7"},
    {"id": "shared-rdram-contention", "status": "needs-console-probe", "runtime_relevance": "direct", "scope": "Concurrent G3 CPU cached/uncached accesses, PI cart reads and SP DMA; identify RDRAM placement and distinguish pairwise/triple-device service.", "skill_probe": "PROBES.md #7"},
    {"id": "rdp-compute", "status": "not-relevant-to-current-g3-path", "runtime_relevance": "none", "scope": "The modeled G3 runtime has no RDP commands or RDP operand path; general combiner/blender numeric feasibility is a separate architecture experiment.", "skill_probe": "PROBES.md #8"},
    {"id": "tmem-as-scratch", "status": "not-relevant", "runtime_relevance": "none", "scope": "TMEM is RDP texture storage, not CPU/RSP-addressable scratch; not a G3 candidate data location.", "skill_probe": "SKILL.md §RDP fixed-point path"},
    {"id": "questionable-rsp-opcodes", "status": "needs-console-probe", "runtime_relevance": "not-currently-used", "scope": "Silicon conformance for VMULQ/VMACQ/VRNDP/VRNDN and neighboring encodings before any candidate relies on them.", "skill_probe": "PROBES.md #9"},
)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _provenance(value: str) -> str:
    return "MEASURED-PHYS" if "MEASURED-PHYS" in value else "UNKNOWN"


def _unit(resources: tuple[str, ...]) -> tuple[str, str]:
    if not resources:
        return "NONE", "dependency-only Tick fence"
    if "cpu" in resources:
        return "CPU", "VR4300"
    if "rsp" in resources:
        return "RSP", "scalar/vector unit unresolved unless source facts resolve it"
    if "sp_dma" in resources:
        return "DMA", "SP DMA"
    if "pi" in resources or "sd_usb" in resources:
        return "DMA", "PI / SD-USB"
    if "rdp" in resources:
        return "RDP", "fixed-function graphics"
    return "UNKNOWN", ", ".join(resources)


def _cost_set(events, prices):
    values = [prices[e.id] for e in events if e.id in prices]
    service_count = sum(e.service_ref is not None for e in events)
    if values:
        provenance = sorted({_provenance(p.evidence_class) for p in values})
        refs = sorted({(p.evidence_class, p.source, p.calibration_domain, p.uncertainty) for p in values})
        return {
            "priced_event_count": len(values),
            "service_event_count": service_count,
            "no_service_event_count": len(events) - service_count,
            "unknown_service_event_count": service_count - len(values),
            "cp0_ticks": sum(p.value for p in values),
            "provenance": provenance[0] if len(provenance) == 1 else provenance,
            "derivation": "Tick service model; per-event prices summed within this semantic operation; concurrent totals are not exclusive wall time.",
            "price_evidence": [
                {"tick_evidence_class": a, "source": b, "calibration_domain": c, "uncertainty": d}
                for a, b, c, d in refs
            ],
        }
    return {
        "priced_event_count": 0,
        "service_event_count": service_count,
        "no_service_event_count": len(events) - service_count,
        "unknown_service_event_count": service_count,
        "cp0_ticks": None,
        "provenance": "UNKNOWN",
        "derivation": "No service event in the Tick graph; dependency fences are not measured zero-cost operations." if service_count == 0 else "No applicable Tick price; leave unknown.",
        "price_evidence": [],
    }


def _tick_inventory(root: Path):
    # Imported only when generating; use the same production graph and pricing
    # implementation as Tick rather than maintaining an independent event list.
    from codesign.numerics_v1.tick_inventory import FACTS, FORMAT_SOURCES
    from codesign.tick_e2e.g3_recipe import compile_g3_reference
    from codesign.tick_e2e.service_catalog import price_graph

    graph = compile_g3_reference()
    default = price_graph(graph)
    conditional = price_graph(graph, **PROFILE)
    groups: dict[tuple, list] = defaultdict(list)
    for event in graph.events:
        groups[(event.operation, event.resources, event.source)].append(event)

    rows = []
    for (operation, resources, source), events in sorted(groups.items()):
        unit, unit_detail = _unit(resources)
        fallback = {
            ("cpu",): "VR4300 (integer/FPU unresolved)",
            ("rsp",): "RSP (SU/VU unresolved)",
            ("sp_dma",): "SP DMA",
            ("pi",): "PI DMA",
            ("pi", "sd_usb"): "PI / SD-USB DMA",
            (): "dependency fence (no service)",
        }.get(resources, "UNKNOWN")
        fact_unit, fmt, location = FACTS.get(operation, (fallback, "UNKNOWN", "UNKNOWN"))
        rows.append({
            "op": operation,
            "unit": unit,
            "unit_detail": unit_detail,
            "format": fmt,
            "operand_location": location,
            "count_per_token": len(events),
            "count_semantics": "Tick semantic event instances in one modeled steady-state token; not executed primitive opcodes.",
            "source": source,
            "format_source": FORMAT_SOURCES.get(operation, source if operation in FACTS else None),
            "resource_labels": list(resources),
            "event_examples": [e.id for e in events[:3]],
            "cost": {
                "tick_default": _cost_set(events, default.prices),
                PROFILE_NAME: _cost_set(events, conditional.prices),
            },
            "tick_fact_unit_label": fact_unit,
        })

    base_cost = sum(p.value for p in default.prices.values())
    profile_cost = sum(p.value for p in conditional.prices.values())
    by_op = defaultdict(lambda: {"count": 0, "ticks": 0, "priced_events": 0, "unit": "UNKNOWN"})
    for event in graph.events:
        by_op[event.operation]["count"] += 1
        if event.id not in conditional.prices:
            continue
        row = by_op[event.operation]
        row["ticks"] += conditional.prices[event.id].value
        row["priced_events"] += 1
        row["unit"] = _unit(event.resources)[0]
    top = [
        {"rank": rank, "op": op, **value, "unit": value["unit"], "provenance": "MEASURED-PHYS"}
        for rank, (op, value) in enumerate(sorted(by_op.items(), key=lambda pair: (-pair[1]["ticks"], pair[0]))[:9], 1)
    ]
    top.append({
        "rank": 10,
        "op": "UNKNOWN — no tenth priced operation class",
        "count": None,
        "ticks": None,
        "priced_events": 0,
        "unit": "UNKNOWN",
        "provenance": "UNKNOWN",
    })
    return {
        "graph": graph,
        "rows": rows,
        "summary": {
            "modeled_tick_events": len(graph.events),
            "operation_groups": len(rows),
            "service_events": sum(e.service_ref is not None for e in graph.events),
            "dependency_only_events": sum(e.service_ref is None for e in graph.events),
            "graph_complete": graph.complete,
            "omissions": list(graph.omissions),
            "default_priced_events": len(default.prices),
            "default_unknown_service_events": len(default.unpriced),
            "default_sum_priced_cp0_ticks_not_wall_time": base_cost,
            "conditional_priced_events": len(conditional.prices),
            "conditional_unknown_service_events": len(conditional.unpriced),
            "conditional_sum_priced_cp0_ticks_not_wall_time": profile_cost,
            "conditional_profile": PROFILE,
            "top_10_conditional_priced_operations": top,
        },
    }


# Evidence is intentionally separate from the frozen Tick pricing baseline.
FLOAT_EVIDENCE = {
    "input-row-decode": ("unknown", "No matched whole-kernel measurement; measure actual decode sizes/scales and downstream error."),
    "rmsnorm": ("conditional", "Warm whole norm_quant fit: 256/1024 training, 512/768 and second run held out; max 1526.5 Count ticks. Router RMS is not separately priced."),
    "q6-epilogue": ("measured-window", "epilogue_cost.py:price: warm 128 elements x 64, one dot pattern, Q31 scales 1259513/2097152/3212391, precomputed only. Fixed and fixed-to-float slower than float in every paired sample; float-scale conversion, other sizes/scales and complete ABI through 16384 unpriced."),
    "rope": ("unknown", "No matched whole-kernel cost; measure actual context positions, sizes and numerical error."),
    "kv-scale-quantize": ("unknown", "No isolated full KV quantization price; measure head sizes/scales and long-context error."),
    "attention-score-softmax": ("conditional", "Whole attention service is not a softmax primitive cost; short final.pt softmax bound only through 8 keys; measure 16384-key behavior."),
    "attention-value-weighting": ("unknown", "Softmax-only evidence excludes value aggregation; measure full attention and cache/domain effects."),
    "activation-quantize": ("conditional", "Warm whole activation_quant fit: 256/1024 training, 512/768 and second run held out; max 1253 Count ticks; actual boundaries/scales require validation."),
    "swiglu": ("conditional", "Warm whole swiglu fit: 256/1024 training, 512/768 and second run held out; max 325.6667 Count ticks; fixed LUT and larger sizes unpriced."),
    "residual-add": ("conditional", "Warm whole residual_add fit: 256/1024 training, 512/768 and second run held out; max 1358.8334 Count ticks; routed/engram variants unpriced."),
    "trained-router": ("conditional", "final.pt gate experiment covers up to 10 logits; full router and route-preserving execution price unknown."),
    "engram": ("unknown", "No complete real-Engram numeric service or candidate error; measure actual row sizes/scales and token effects."),
}


def _evidence_map(root):
    def read(name):
        return json.loads((root / ("codesign/tick_e2e/" + name + "_calibration.json")).read_text())
    cpu, coord, rsp = (read(n) for n in ("cpu_numerics_stream", "coord_memory", "rsp_numerics_stream"))
    epi, whole, cache, sp = (read(n) for n in ("epilogue_cost", "cpu_whole_numerics", "cache_invalidate_primitive", "sp_dma_count_spin"))
    return [
        {"id":"cpu-stream", "status":"measured-conditional", "source":"codesign/tick_e2e/cpu_numerics_stream.py:cycles_per_element; cpu_numerics_stream_calibration.json:cases", "cases":list(cpu["cases"]), "contract":cpu["method"], "missing":"conversions, denormals, exceptions, real operand distribution and dynamic counts; no held-out fit"},
        {"id":"coord-memory", "status":"measured-conditional", "source":"codesign/tick_e2e/coord_memory.py:cycles; coord_memory_calibration.json:handshake,memory", "cases":{k:list(coord[k]) for k in ("handshake","memory")}, "contract":coord["limitations"], "missing":"production queue/wait boundary, contention and held-out G3 validation"},
        {"id":"rsp-stream", "status":"measured-conditional", "source":"codesign/tick_e2e/rsp_numerics_stream.py:cycles_per_element; rsp_numerics_stream_calibration.json:cases", "cases":list(rsp["cases"]), "contract":rsp["method"], "missing":"other instructions, legal pairing, actual G3 instruction counts; independent conformance and held-out validation"},
        {"id":"cache-invalidate", "status":"measured-conditional", "source":"codesign/tick_e2e/cache_invalidate_primitive_calibration.json:domain,heldout", "contract":cache["domain"]+"; "+cache["limitation"], "training_sizes_bytes":cache["training_sizes_bytes"], "heldout_size_bytes":cache["heldout_size_bytes"], "max_heldout_relative_error":cache["max_relative_error"], "missing":"dirty neighbors, wrapper, ISR and concurrency"},
        {"id":"sp-dma", "status":"measured-conditional", "source":"codesign/tick_e2e/sp_dma_count_spin.py:estimate_count; sp_dma_count_spin_calibration.json:directions; g3_sp_dma_geometry_calibration.json:occupancy", "contract":sp["method"], "sampled_sizes_bytes":[r["size"] for r in sp["directions"]["to_dmem"]["rows"]], "max_fit_residual_count":{k:v["max_abs_midpoint_residual_count"] for k,v in sp["directions"].items()}, "missing":"fit residual is not held-out error; internal graph edges and exclusive occupancy remain unknown"},
        {"id":"whole-numerics", "status":"measured-conditional", "source":"codesign/tick_e2e/cpu_whole_numerics_calibration.json:cases", "contract":whole["method"], "training_elements":whole["training_elements"], "heldout_elements":whole["heldout_elements"], "max_heldout_absolute_error_ticks":{k:v["max_heldout_absolute_error_ticks"] for k,v in whole["cases"].items()}, "missing":"cold, actual data, other sizes and fixed alternatives"},
        {"id":"epilogue-window", "status":"measured-window", "source":"codesign/tick_e2e/epilogue_cost.py:price; epilogue_cost_calibration.json:scope,windows", "contract":epi["scope"], "raw_windows":{k:v["raw"] for k,v in epi["windows"].items()}, "missing":"other shapes/scales; float to Q31 conversion; complete current-scale ABI and 16384-element extrapolation; held-out validation"},
    ]


def _float_counts(rows, graph):
    events = graph.events
    out = []
    for record in FLOAT32_OPS:
        patterns = record.get("tick_event_id_patterns", [])
        if patterns:
            matches = [e for e in events if any(re.search(p, e.id) for p in patterns)]
        else:
            ops = set(record["tick_operations"])
            matches = [e for e in events if e.operation in ops]
        counts = Counter(e.operation for e in matches)
        metadata = {key: value for key, value in record.items() if key != "tick_operations"}
        out.append({
            **metadata,
            "refreshed_evidence": {"status": FLOAT_EVIDENCE[record["id"]][0], "scope_and_next_probe": FLOAT_EVIDENCE[record["id"]][1]},
            "tick_event_id_patterns": patterns,
            "tick_match_basis": "event-id pattern" if patterns else "Tick operation name",
            "tick_event_count_per_token": len(matches),
            "tick_event_operation_counts_per_token": dict(sorted(counts.items())),
            "primitive_float32_op_count_per_token": None,
            "count_limit": "Tick models operation blocks; no physical instruction trace/typed guest dynamic count is joined.",
            "operand_location": "RDRAM-backed CPU buffers/cache unless the source-specific Tick row says otherwise; exact cache residency is unknown.",
            "float_instruction_cost_references": ["cpu-fpu-documented"],
        })
    return out


def _source_manifest(root: Path):
    rows = []
    for rel in SOURCE_FILES:
        path = root / rel
        rows.append({"path": rel, "sha256": _sha(path)})
    for name in ("SKILL.md", "PROBES.md"):
        path = SKILL_ROOT / name
        rows.append({"path": f"n64-numerics/{name}", "sha256": _sha(path) if path.is_file() else None})
    return rows


def generate(root: Path = ROOT) -> dict:
    inventory = _tick_inventory(root)
    graph = inventory.pop("graph")
    return {
        "schema": "tensor64.g3-numerics-inventory.v1",
        "runtime_scope": {
            "path": "benchmarks/n64/g3_champ16k_runtime_v1; codesign/tick_e2e/g3_recipe.py:compile_g3_reference",
            "modeled_path": "partial steady-state Tick reference token; not a complete dynamic instruction trace",
            "float_precision_default_policy": "No default claim; float32 operations are inventoried and fixed-point alternatives are candidates, not deployed replacements.",
            "unit_vocabulary": ["CPU", "RSP", "RDP", "DMA", "NONE", "UNKNOWN"],
            "operand_locations": ["RDRAM", "DMEM", "cache", "SDRAM"],
            "summary": inventory["summary"],
        },
        "sources": {
            "skill_snapshot": "n64-numerics 6ec3cba (10 MEASURED-PHYS / 19 DOCUMENTED / 24 UNKNOWN, as dispatched)",
            "files": _source_manifest(root),
        },
        "per_token_operation_inventory": inventory["rows"],
        "float32_operations": _float_counts(inventory["rows"], graph),
        "unit_cost_references": list(UNIT_COST_REFERENCES),
        "measured_evidence_map": _evidence_map(root),
        "topic_status": [
            {"topic": "CPU/RSP handoff and polling", "status": "measured-conditional", "evidence": "coord_memory.py:cycles measures diagnostic handshakes; production queue/poll boundaries remain unpriced."},
            {"topic": "CPU instruction/FPU pipeline", "status": "measured-conditional", "evidence": "cpu_numerics_stream.py:cycles_per_element measures 18 diagnostic cases, not G3 dynamic counts."},
            {"topic": "RSP SU/VU pipeline and pairing", "status": "measured-conditional", "evidence": "rsp_numerics_stream.py:cycles_per_element covers four diagnostic streams; G3 instruction and pair counts unknown."},
            {"topic": "Cache maintenance/coherency", "status": "measured-conditional", "evidence": "cache_invalidate_primitive_calibration.json covers aligned clean lines; wrapper and dirty/concurrent conditions remain conditional."},
            {"topic": "DMEM/IMEM residency and overlays", "status": "needs-console-probe", "evidence": "Kernel-internal DMA, ownership and overlay service are omitted or opaque."},
            {"topic": "RDRAM bank/page and shared bus", "status": "needs-console-probe", "evidence": "PI/SP and CPU/SP/RDP runtime concurrency is not calibrated as one G3 service model."},
            {"topic": "TMEM as general numeric scratch", "status": "not-relevant", "evidence": "TMEM is RDP texture storage, not CPU/RSP-addressable scratch."},
            {"topic": "RDP numeric execution", "status": "not-relevant-to-current-g3-path", "evidence": "No RDP operation is present in the compiled G3 Tick graph."},
        ],
        "unknown_probe_list": list(PROBES),
        "limitations": [
            "Counts are Tick event/block counts for one modeled steady-state token, not primitive MIPS/RSP opcode counts.",
            "The Tick graph is incomplete; its declared omissions are preserved. No CP0 tick sum is a token wall-time estimate because service overlaps and prices are conditional.",
            "Conditional profile cost uses the named calibrated profiles and does not establish those cache/traffic conditions for a specific runtime execution.",
            "Float32 primitive dynamic counts and complete fixed-point candidate costs are unknown; final.pt evidence covers only the stated short DEV windows/vectors and does not establish guest parity or quality.",
        ],
    }


def markdown(doc: dict) -> str:
    s = doc["runtime_scope"]["summary"]
    out = [
        "# G3 per-token numerics inventory",
        "",
        f"{s['modeled_tick_events']:,} partial Tick events / token; {s['operation_groups']} op/source groups; {s['service_events']:,} service events; graph complete: {str(s['graph_complete']).lower()}.",
        "Counts are modeled Tick event blocks, not primitive executed instructions. Price totals below are service-demand sums, not token latency; the graph is incomplete and events overlap.",
        "",
        "## Tick price coverage",
        "",
        "| View | Priced events | Unknown service events | Sum priced cp0 ticks (not wall time) | Provenance/scope |",
        "|---|---:|---:|---:|---|",
        f"| Default Tick catalog | {s['default_priced_events']:,} | {s['default_unknown_service_events']:,} | {s['default_sum_priced_cp0_ticks_not_wall_time']:,} | MEASURED-PHYS-derived; only unconditional catalog rows |",
        f"| Conditional calibrated profiles | {s['conditional_priced_events']:,} | {s['conditional_unknown_service_events']:,} | {s['conditional_sum_priced_cp0_ticks_not_wall_time']:,} | MEASURED-PHYS-derived; explicit profiles in JSON |",
        "",
        "## Top 10 priced operation classes (conditional profile)",
        "",
        "| Rank | Op | Unit | Tick events/token | Priced events | Priced cp0 ticks | Provenance |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for row in s["top_10_conditional_priced_operations"]:
        ticks = "UNKNOWN" if row["ticks"] is None else f"{row['ticks']:,}"
        count = "UNKNOWN" if row["count"] is None else str(row["count"])
        priced = "UNKNOWN" if row["priced_events"] == 0 else f"{row['priced_events']:,}"
        out.append(f"| {row['rank']} | {row['op']} | {row['unit']} | {count} | {priced} | {ticks} | {row['provenance']} |")
    out += [
        "",
        "Only nine operation classes have prices in the explicit profile; rank 10 is UNKNOWN. Conditional service prices are not summed as exclusive wall time.",
        "",
        "## Float32 classes and fixed-point alternatives",
        "",
        "| Float32 class | Tick event counts/token | Candidate fixed-point path | Candidate cost / final.pt evidence |",
        "|---|---|---|---|",
    ]
    for row in doc["float32_operations"]:
        counts = ", ".join(f"{k}={v}" for k, v in row["tick_event_operation_counts_per_token"].items())
        err = row["error_evidence"]
        evidence = err.get("status", "UNKNOWN")
        if "max_abs_error" in err:
            evidence += f"; max error {err['max_abs_error']}"
        elif "max_probability_abs_error" in err:
            evidence += f"; max probability error {err['max_probability_abs_error']}"
        elif "max_gate_abs_error" in err:
            evidence += f"; max gate error {err['max_gate_abs_error']}"
        out.append(f"| {row['operation']} | {counts} (events, not primitive ops) | {row['candidate_fixed_point']} | {row['candidate_cost']['provenance']}; {evidence} |")
    out += [
        "",
        "## Refreshed evidence by float class",
        "",
        *[f"- **{r['id']}** ({r['refreshed_evidence']['status']}): {r['refreshed_evidence']['scope_and_next_probe']} Sources: {', '.join(r['sources'])}." for r in doc["float32_operations"]],
        "",
        "## Measured mechanisms (not new Tick prices)",
        "",
        *[f"- **{r['id']}** ({r['status']}): {r['source']}; missing: {r['missing']}." for r in doc["measured_evidence_map"]],
        "",
        "## Console probe feed",
        "",
        "See `console_probes.md` / JSON `unknown_probe_list`; it is scoped to the child console-microbenchmark lane. TMEM scratch and RDP compute are not relevant to this G3 path.",
        "",
        "## Tick graph omissions",
        "",
    ]
    out.extend(f"- {item}" for item in s["omissions"])
    out += ["", "See `inventory.json` for per-source operation groups, per-event price provenance, documented CPU/FPU/RSP reference costs, source hashes and all error scopes.", ""]
    return "\n".join(out)


def probes_markdown(doc: dict) -> str:
    out = ["# G3 console probe feed for b-7bk.12.2", "", "Generated from `inventory.json`; UNKNOWN means no accepted cost for the G3 operation boundary. Run only under the console lane's hardware preflight/authorization.", "", "| Probe | Status | Runtime relevance | Scope |", "|---|---|---|---|"]
    out += ["Existing diagnostic measurements and their domains are listed in inventory.json measured_evidence_map; requests below are remaining coverage, not claims of no measurement.", ""]
    for row in doc["unknown_probe_list"]:
        out.append(f"| {row['id']} | {row['status']} | {row['runtime_relevance']} | {row['scope']} ({row['skill_probe']}) |")
    out += ["", "Source probe recipes: `/Volumes/NVM/n64-research/skills/n64-numerics/PROBES.md`; no console action was performed by this inventory lane.", ""]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if generated outputs are stale")
    args = parser.parse_args()
    doc = generate()
    outputs = {
        "inventory.json": json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        "inventory.md": markdown(doc),
        "console_probes.md": probes_markdown(doc),
    }
    for name, text in outputs.items():
        path = OUT / name
        if args.check:
            if not path.is_file() or path.read_text() != text:
                raise SystemExit(f"{path}: stale; run python3 codesign/numerics_inventory/generate.py")
        else:
            path.write_text(text)
    s = doc["runtime_scope"]["summary"]
    print(f"{s['modeled_tick_events']} Tick events; {s['operation_groups']} groups; {s['conditional_priced_events']} conditional prices; {len(doc['float32_operations'])} float32 classes; {len(doc['unknown_probe_list'])} console probes")


if __name__ == "__main__":
    main()
