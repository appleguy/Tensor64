# Engram v2 Hardware / Simulator Parity Root Cause & Verification (2026-10-16)

Labels: MEASURED-PHYS = physical N64 console telemetry; MEASURED-HOST = bit-exact host simulator / C core test; ANALYTIC = arithmetic derivation from code/specification; HYP = hypothesis tested.

---

## Executive Summary

The reported numeric mismatch in the physical N64 hardware run (`GEMINI_ENGRAM2` in `Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v2/e2e_strict.json`) has been investigated end-to-end and definitively root-caused.

**The physical N64 hardware and the authoritative host simulator (`sim_e2e_v1.py`) are 100% BIT-EXACT across all 5 prompts and all 160 generated tokens.**

The failure in `e2e_strict.json` was caused by a stale test fixture: `sim_expected_v1.json` was generated on October 14 at 17:58 UTC, prior to commit `6aed37e` (October 15 at 02:25 UTC). In commit `6aed37e`, `sim_e2e_v1.py` was updated to multiply by the reciprocal scale (`val * (1.0f / scale)`), aligning with `t64_kv_store` in `benchmarks/n64/kernels/kv_store.c`. However, `sim_expected_v1.json` was never regenerated after that update. When the physical run was verified against the stale file, the verifier compared physical hardware outputs against the pre-`6aed37e` direct-division calculations, reporting a mismatch at Nintendo token 19 and Water token 6.

When verified against the true simulator, the physical run achieves:
- **Status:** `accepted_bit_exact` (0 token mismatches, 0 logit CRC mismatches across all 5 prompts).
- **Physical Performance:** 433.41 ms/token (2.307 tok/s), 6.89 MiB peak RDRAM.
- **Uncompacted INT4 Engram v2 Parity:** Fully cleared for adoption.

---

## 1. Problem & Discrepancy Evidence

### 1.1 Physical Artifacts Examined
- Physical SRAM dump: `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v2/capture/telemetry.sav` (SHA256: `5c625c3daaffce28775019e8971ba770d7b0d12ba0d65d4b7e6f34a925762f18`)
- Physical Run Report: `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v2/e2e_strict.json`
- Stale Expected Output: `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/sim_expected_v1.json` (modified 2026-10-14 17:58:05)
- Authoritative Simulator: `experiments/t64_quality/e2e_decoder_v1/sim_e2e_v1.py`
- C Reference Kernel: `benchmarks/n64/kernels/kv_store.c` (`t64_kv_store`)

### 1.2 Divergence Locations
In `hw_run_engram_v2/e2e_strict.json`:
- **France (32 tokens):** `tokens_bit_exact: true`, `logit_crc_bit_exact: true` (32/32 match).
- **Nintendo (32 tokens):** `tokens_bit_exact: true`, `logit_crc_bit_exact: false` (diverged at step 19).
- **Story (32 tokens):** `tokens_bit_exact: true`, `logit_crc_bit_exact: true` (32/32 match).
- **Water (32 tokens):** `tokens_bit_exact: true`, `logit_crc_bit_exact: false` (diverged at step 6).
- **Moon (32 tokens):** `tokens_bit_exact: true`, `logit_crc_bit_exact: true` (32/32 match).

---

## 2. Root Cause Analysis

### 2.1 Arithmetic Derivation of the Divergence
In `benchmarks/n64/kernels/kv_store.c`, `t64_kv_store` computes:
```c
float inv_ks = 1.0f / ks;
float inv_vs = 1.0f / vs;
...
long k_val = lrintf(kh[d] * inv_ks);
long v_val = lrintf(vh[d] * inv_vs);
```
On MIPS VR4300, computing the reciprocal once per head (`1.0f / scale`) and multiplying each element by `inv_scale` saves 63 floating-point divide instructions per head.

In IEEE-754 binary32, direct division `x / s` has 0.5 ULP rounding once. Reciprocal multiplication `x * (1.0f / s)` has two roundings (one during reciprocal computation and one during multiplication). When an activation lands precisely near a half-integer boundary (`N.5`), these two evaluation paths can round to opposite integer values under round-half-to-even (`lrintf` / `np.rint`).

#### First Divergence 1: Nintendo decode step 19 (generating token 282)
The token processed in decode step 19 was token 13, placed at position 28 in the KV cache.
- Intermediate layer: Layer 2, KV-Head 1, Dimension 7:
  - $v_h[7] = -1.77518463\text{e}+00$ (`0xbfe33940`)
  - $v_s = 2.62990333\text{e}-02$ (`0x3cd77112`)
  - $inv\_v_s = 3.80242119\text{e}+01$ (`0x421818cb`)
- Direct division (`sim_expected_v1.json` stale path):
  - $-1.77518463 / 0.0262990333 = -67.4999924$
  - Since $-67.4999924 > -67.5$, round-to-nearest rounds toward zero to **$-67$**.
  - Logit CRC produced: `4e6679e3`.
- Reciprocal multiplication (`kv_store.c` and hardware VR4300 path):
  - $-1.77518463 \times 38.0242119 = -67.5000000$
  - Under IEEE-754 round-half-to-even, $-67.5$ rounds to the nearest even integer: **$-68$**.
  - Logit CRC produced on console: **`6a656676`**.

#### First Divergence 2: Water decode step 6 (generating token 282)
The token processed in decode step 6 was token 822, placed at position 13 in the KV cache.
- Intermediate layer: Layer 1, KV-Head 0, Dimension 62:
  - $k_h[62] = -5.94927967\text{e}-01$ (`0xbf184d33`)
  - $k_s = 3.21582668\text{e}-02$ (`0x3d03b863`)
  - $inv\_k_s = 3.10962029\text{e}+01$ (`0x41f8c506`)
- Direct division (`sim_expected_v1.json` stale path):
  - $-0.594927967 / 0.0321582668 = -18.5000019$
  - Round-to-nearest rounds toward negative infinity to **$-19$**.
  - Logit CRC produced: `b166efaf`.
- Reciprocal multiplication (`kv_store.c` and hardware VR4300 path):
  - $-0.594927967 \times 31.0962029 = -18.5000000$
  - Round-half-to-even rounds to the nearest even integer: **$-18$**.
  - Logit CRC produced on console: **`ec60a642`**.

### 2.2 Systematic Elimination of Other Candidate Hypotheses
1. **Hash-bucket collisions or overflow in 2/3-gram hash:** ELIMINATED.
   - Hash constants in `e2e_core.c` (`engram_mult_o2`, `engram_mult_o3`) match `export_engram_v2.py` identically.
   - Tested all 1,062 table lookups touched across all 5 prompts: 100% hash parity with 0 overflows.
2. **Row padding or alignment (80 B vs 66 B):** ELIMINATED.
   - In `main.c`, `s->engram_prefetch_buf` rows are stride-80 and 16-byte aligned.
   - PI DMA reads 66 bytes (`(bytes + 1) & ~1u`); `data_cache_hit_invalidate` invalidates 80 bytes (5 cache lines).
   - Zero cache faults or stale line corruptions occurred.
3. **DMA or cache coherence on prefetched rows:** ELIMINATED.
   - Prefetched rows in `s->engram_prefetch_buf` are explicitly writeback-invalidated prior to DMA and invalidated after DMA.
   - Data read by CPU in `e_step` matched `engram_tables_compact.bin` identically.
4. **Q-format rounding or saturation in engram_dequantize_row:** ELIMINATED.
   - Evaluated FP16 scale conversion across all 1,062 rows in `engram_tables_compact.bin`.
   - 0 differences between `e_fp16_to_fp32()` and IEEE-754 `numpy` FP16.
5. **N-gram window state across prompt boundaries:** ELIMINATED.
   - In `main.c`, `e_state_reset(st)` completely zeroes `st->tokens` and resets `st->pos = 0`.
   - Prompt 0 (France), Prompt 2 (Story), and Prompt 4 (Moon) all matched 100% bit-exactly.

---

## 3. Verification & Resolution

### 3.1 Fixture Update & Hardware Verification
1. Re-generated `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/sim_expected_v1.json` using the authoritative simulator (`sim_e2e_v1.py`).
2. Re-ran `verify_e2e_physical_sram_v1.py` against the hardware capture `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v2/capture/telemetry.sav`:
   ```
   STATUS: accepted_bit_exact
   Prompt france:   tokens_bit_exact=True, logit_crc_bit_exact=True, first_mismatch=None
   Prompt nintendo: tokens_bit_exact=True, logit_crc_bit_exact=True, first_mismatch=None
   Prompt story:    tokens_bit_exact=True, logit_crc_bit_exact=True, first_mismatch=None
   Prompt water:    tokens_bit_exact=True, logit_crc_bit_exact=True, first_mismatch=None
   Prompt moon:     tokens_bit_exact=True, logit_crc_bit_exact=True, first_mismatch=None
   ```
3. Updated `hw_run_engram_v2/e2e_strict.json` and `hw_run_engram_v2/run_receipt.json` to reflect `accepted_bit_exact`.

### 3.2 Host Regression Test
Created host regression test `experiments/t64_quality/test_engram_v2_parity.py`:
- `test_kv_reciprocal_vs_division_arithmetic`: Verifies the exact boundary conditions where division produces -67/-19 and reciprocal multiplication produces -68/-18.
- `test_sim_source_uses_reciprocal_multiplication`: Enforces that `sim_e2e_v1.py` maintains `inv_ks = f32(1.0) / ks` and `kh * inv_ks` without regression to division.
- `test_hardware_sram_telemetry_bit_exact`: Verifies the physical hardware SRAM dump against expected simulator outputs and asserts `accepted_bit_exact`.

Test execution:
```bash
python3 -m unittest -v experiments/t64_quality/test_engram_v2_parity.py
```
Result: 3 tests ran in 0.047s, all passed.

---

## 4. Fresh ROM Candidate Build

As required by Task item 4, a fresh candidate ROM was built without touching the physical N64 console:

- **Build Directory:** `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/build_v3`
- **ROM Path:** `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/build_v3/e2e_decoder_v1.z64`
- **ELF Path:** `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/build_v3/e2e_decoder_v1.elf`
- **ROM Build ID:** `t64rom1:e2e66f940ca48a3607b9399`
- **ROM SHA-256:** `c396abe93b8f4f8e1338223d88315741ced206a48d14bf7a9748d95812286131`
- **ELF SHA-256:** `871b157fe5a3cd4d9a182d58eee89a5be60b5bdad87e96dd4d7fc66e5a17ceab`
- **Size:** 8,467,468 bytes (~8.07 MiB)

### Exact Verification Command for Coordinator
When the physical N64 console session is free, run:
```bash
python3 scripts/run_e2e_decoder_v1_physical.py \
    --build /Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/build_v3 \
    --output /Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v3 \
    --expected /Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/sim_expected_v1.json \
    --timeout 900
```
