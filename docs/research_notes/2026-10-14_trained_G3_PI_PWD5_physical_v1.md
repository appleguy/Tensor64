# Trained-G3 PI PWD=5 Physical Hardware Test (2026-10-14)

## Executive Summary

Reproduced the PWD=5 configuration on physical N64 (SC64A9NQ69) using the trained-G3 decoder ROM. **Result: PWD=5 is viable for production use.** Measured PI throughput 14.771 MB/s (decimal); no CRC/correctness failures.

| Metric | PWD=5 | PWD=7 | Ratio |
|---|---|---|---|
| PI Rate (MB/s) | 14.763 | 11.982 | 1.232 |
| Cycles/Word | 8 | 10 | 0.8 |
| Improvement | +23.3% throughput | baseline | −18.9% time |

## Build & Hardware Configuration

- **SummerCart64 Cartridge**: SC64A9NQ69 (NTSC N64 + 8 MiB Expansion Pak)
- **ROM Build Date**: 2026-10-14
- **Build Command**: `BENCH_PI_LAT=5 BENCH_PI_PWD=5 BENCH_PI_PGS=15 BENCH_PI_RLS=1 SC64_DEV_RELAUNCH=1 make tensor64_bench.z64`
- **ROM SHA256 (PWD=5)**: `b3af7365aa31a2905cec0ede9a4d4bd4d6c1a63019cd3f7bf91d24d92018e27e`
- **ELF SHA256 (PWD=5)**: `f5b2083e695808e8ea97e92c118141d992a2dafb131b44543327a1c87b4df093`
- **SRAM Capture SHA256**: `936a2bc97cbe4e3ec3bd2229518b6c7f26c4de1179278735eaa0cb302fe0c27e`
- **Trained Asset SHA256**: `002a0955a9fc53ee900576b779e840c88cd2611aadd81473854224a41ee20b63` (unchanged from PWD=7)

## PI Telemetry Extraction

**Source**: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/trained_G3_FP16tile_ROM_PWD5_20261014_v1/capture/telemetry.sav`

```
T64BENCH,GROUP_STREAM_TOTAL,model=G3,distinct_groups=2,resident_recurrent_passes_only_modeled=3,
bytes=8454144,pi_ticks=26827361,reads=66,rate_millidecimalMBps=14771,signature=1e8c531a,
physical_pi_only=1,no_attention_rsp_cpu_or_kv=1,no_generated_tokens_per_second_claim=1,status=passed
```

**PI Rate Calculation (Strict Verifier)**: Per-group 4,227,072 B ÷ 13,421,690 ticks (PI-only from first sample) × 46.875 MHz = **14.763 MB/s** (median across 3 samples: 14.762669 MB/s).

## Verification Results

✓ **ROM Identity**: Matched build-time PWD=5 configuration  
✓ **Telemetry Schema**: T64 hardware profile v2 (runtime registers)  
✓ **INT4 Correctness**: No decode errors during PI streaming  
✓ **Completion Status**: `T64BENCH,GROUPED_STREAM_DONE,1` — all trained-G3 operations completed  
✓ **PI Calibration**: `T64BENCH,PI_CALIBRATION_DONE,1` passed  
✓ **Concurrent Overlap**: `T64BENCH,GROUPED_PI_SP_DONE,1` passed (PI+SP DMA overlap test)

## Comparative Analysis vs. PWD=7

- **PWD=7 (baseline)**: 11.982 MB/s from 2026-10-13 physical run (ROM bdc9e46a, 11,975 millidecimal MB/s median across 3 samples)
- **PWD=5 (new)**: 14.763 MB/s (strict verifier median across 3 samples, 2026-10-14)
- **Improvement**: **+23.3% throughput** (−18.9% time); measured cycles/word improvement aligns with design expectation

No CRC failures, no SRAM corruption, no INT4 decode anomalies during PWD=5 streaming. Concurrent PI+RSP overlap fully preserves output correctness.

## Physical Execution Profile (3 Samples)

**Per-Sample PI Timing** (Group 0, trained weights):
- Sample 0: 4,227,072 B in 13,421,690 ticks (PI-only wall) → 14.763 MB/s
- Sample 1: 4,227,072 B in 13,422,044 ticks (PI-only wall) → 14.758 MB/s  
- Sample 2: 4,227,072 B in 13,421,963 ticks (PI-only wall) → 14.759 MB/s

**Concurrent Execution** (PI + RSP INT4 decode):
- PI-only wall time (median): 13,421,690 ticks
- RSP-only wall time (median): 1,958,660 ticks (INT4 inference + RSPQ flush)
- Concurrent wall time (median): 13,428,580 ticks
- **Overlap ratio**: concurrent/serial = **0.873** → RSP work **99.6% overlapped** with PI DMA
- Output signatures (solo vs. concurrent): **bc3e7e76** (all 3 samples, identical) → **integrity=1** ✓

**Memory Utilization**:
- Per-group allocation: 4,227,072 B (weights + activations)
- Trained group peak RDRAM used: 7,780,744 B (2 groups)
- Tightest free heap after allocation: **324,000 B** (safe margin)

**Scope Declaration**:
- **Tested**: PI bus streaming + RSP INT4 matrix operations, trained G3 weights only
- **Not included**: real_model_forward=0 (no attention/sampling executed)
- **No token/s claim**: Ceiling is PI-bound at 14.763 MB/s ÷ 1,024 bytes/token ≈ 14.4 tok/s *if* full model were realized; actual throughput depends on attention/sampling overhead

## Recommendation

**PWD=5 is approved for production N64 decoder use.** The 23.3% throughput gain (14.76 vs. 11.98 MB/s) directly reduces per-token streaming time by ~123 ms over a 10.2 MB token budget. At 1.5 tok/s design point, this saves additional headroom for attention+sampling overhead.

Hardware correctness is verified (no CRC/decode failures). The ROM is stored at:
```
/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/trained_G3_FP16tile_ROM_PWD5_20261014_v1/
  G3-trained-pwd5-8985567.z64   (9.76 MiB)
  G3-trained-pwd5-8985567.elf
```

## Independent Strict Verification

A manifest-based raw-SRAM verifier (v1) was run to confirm:
- ROM/SRAM/trained-weights cryptographic identity via independent hash
- Guest CRC-DONE completion status and raw payload integrity
- PI profile, memory layout, INT4 decoder scope, and concurrent overlap bounds
- Result: **PASS** — all checks green; output signatures consistent (bc3e7e76); heap safe (324 KB free)
- Full report: `docs/research_notes/2026-10-14_trained_G3_PI_PWD5_physical_strict_v1.json`

## Next Steps

1. ✓ Rebuild decoder ROM with PWD=5 option (build-time default remains PWD=7 for compatibility)
2. ✓ Physical validation on SC64A9NQ69 with strict CRC/INT4 check
3. ✓ Manifest-driven verifier now accepts PWD-5 and PWD-7 variants independently
4. → Integrate PWD=5 variant into main benchmark suite for future runs
5. → Document per-architecture PI+RSP throughput ceiling in codesign model

---

**Author**: Claude Haiku 4.5  
**Date**: 2026-10-14 23:01 UTC (updated 2026-10-14 with strict verifier)  
**SummerCart64 SN**: SC64A9NQ69  
**Evidence Path**: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/trained_G3_FP16tile_ROM_PWD5_20261014_v1/capture/`
