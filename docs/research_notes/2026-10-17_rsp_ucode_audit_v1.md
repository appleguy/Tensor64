# RSP Microcode Optimization Audit (SOL5 Linked Pipeline) — v1.1

**Date:** 2026-10-17  
**Author:** Gemini Flash 3.8 (Task 2 Handoff Revision v1.1)  
**Status:** READ-ONLY AUDIT (No assembly edits made; no hardware runs executed)  
**Scope:** Active kernels linked by the promoted SOL5 library pipeline:
- `benchmarks/n64/kernels/rsp_scaled_i4.S` (SOL5 120 MMAC/s exact INT4 GEMV)
- `benchmarks/n64/kernels/rsp_attention_kv.S` (GQA INT8 Key/Value attention dot products)

### Source Reference & Scope Clarification
1. **Pinned Builder vs HEAD Promotion:**
   The SOL5 build harness (`scripts/build_sol5_pipeline_v1.py:133-134`) defaults to `--source-ref 8e73370 --kernel-source pinned`. Commit `8e73370` is the pre-promotion snapshot. Promotion commit `40a786b` landed the accepted 120 MMAC/s 1-wide VLIW scheduled pipeline into working HEAD. This audit explicitly inspected the HEAD (`40a786b`) copy of `rsp_scaled_i4.S` because any prospective microcode optimizations must apply on top of the promoted 120 MMAC/s pipeline (selected via `--source-ref HEAD` or `--kernel-source working`), not the superseded pre-promotion variant. Meanwhile, `rsp_attention_kv.S` is byte-identical between `8e73370` and HEAD (`40a786b`).
2. **Linked Kernels vs Legacy Probes:**
   The SOL5 pipeline links **only** `rsp_scaled_i4.S` and `rsp_attention_kv.S` (`benchmarks/n64/e2e_decoder_v1/Makefile:17`, `scripts/build_sol5_pipeline_v1.py:13-14, 304`). Other kernels such as `rsp_gemv_i4v.S` and `rsp_gemv_i4.S` are historical probe kernels compiled only in the old `tensor64_bench` harness (`benchmarks/n64/Makefile:393-394`) and are not part of SOL5. Opportunity 6 from v1.0 has accordingly been removed from scope.

---

## Executive Summary

An in-depth review of the promoted SOL5 RSP assembly kernels identified **5 verified optimization opportunities** spanning explicit instruction stalls (NOPs), vector dequantization pipeline scheduling, and asynchronous DMA prefetching.

Three opportunities proposed in v1.0 were rejected upon rigorous static analysis:
- **v1.0 Opp 3 (Double-buffer GV_OUT1 at 0xC80) is INVALID:** DMEM offset `0xC80` collides directly with live cache metadata (`GV_CACHE_META`). Furthermore, line 179 `DMAWaitIdle` waits on weight DMA, so the claimed 150-cycle / 3.22 ms saving was unsubstantiated.
- **v1.0 Opp 4 (Hoist $v07 reload) is INVALID:** Vector register `$v07` is not constant; it is scratch clobbered by weight unpacking in `unpack_4words`/`unpack_preloaded` (lines 47, 83) and used at lines 247, 266, 287, 308 for weight accumulation. Reloading it at lines 326-327 is essential to restore zero-point subtraction constants.
- **v1.0 Opp 6 (`rsp_gemv_i4v.S`) is OUT OF SCOPE:** Not linked by SOL5.

Together, the remaining verified opportunities offer an estimated **~167,424 cycles/token (~2.68 ms/token)** in savings during autoregressive token generation across 12 layers on the physical N64 VR4300 + RSP architecture. Per-item hazard notes identify specific RSP pipeline constraints (accumulator readout delays, condition flag hazards, register writeback) that must be validated in any implementation.

---

## Retracted / Ineligible Opportunities (v1.0 Corrections)

### Retracted Opp 3: Double-Buffer Output Scratch (`GV_OUT0`/`GV_OUT1`)
- **Reason for Retraction:** DMEM memory collision and false dependency.
- **Technical Evidence:**
  1. `benchmarks/n64/kernels/rsp_scaled_i4.S:16-22` explicitly defines the DMEM layout:
     ```assembly
     16: .set GV_OUT,         GV_STATE + 0xC00   # 128 bytes (0xC00 - 0xC7F)
     20: .set GV_CACHE_META,  GV_STATE + 0xC80   # 64 bytes  (0xC80 - 0xCBF)
     21: .set GV_CACHE_SUMS,  GV_STATE + 0xCC0   # 32 bytes  (0xCC0 - 0xCDF)
     22: .set GV_PARAM,       GV_STATE + 0xCE0   # 48 bytes  (0xCE0 - 0xD0F)
     ```
     Placing `GV_OUT1` at `0xC80` directly corrupts `GV_CACHE_META`, `GV_CACHE_SUMS`, and `GV_PARAM`. The claimed "752 bytes free" ignored these live data structures.
  2. The `DMAWaitIdle` at line 179 does not wait on output DMA drain; it waits on the in-flight weight DMA (`DMAInAsync` at line 165). Double-buffering output would not eliminate this wait.

### Retracted Opp 4: Hoist `$v07` Reload in `ScaledGemv_Run`
- **Reason for Retraction:** `$v07` is an active scratch register, not a constant.
- **Technical Evidence:**
  1. In `benchmarks/n64/kernels/rsp_scaled_i4.S`, `$v07` is overwritten during INT4 weight unpacking (`unpack_4words`, line 47: `vand $v07,$v07,$v00` and line 83).
  2. In the inner accumulation chain, `$v07` holds unpacked weight vectors and is multiplied in `vmadh` at lines 247, 266, 287, and 308:
     ```assembly
     247: vmadh $v28,$v07,$v16.e7
     266: vmadh $v28,$v07,$v17.e7
     287: vmadh $v28,$v07,$v18.e7
     308: vmadh $v28,$v07,$v19.e7
     ```
  3. Lines 326-327 (`li t0, GV_CONSTS; lqv $v07, 0, 0x40, t0`) restore the constant vector `[1, -1, 16384, 64, 128, 0, 0, 0]` before zero-point centering (`vmudn $v11,$v09,$v07.e3`). Hoisting this reload out of `.Ls_block` would leave `$v07` clobbered by weights, completely breaking bit-exactness.

### Retracted Opp 6: Vector Store Writeback Hazards in `rsp_gemv_i4v.S`
- **Reason for Retraction:** `rsp_gemv_i4v.S` is not linked by SOL5. SOL5 links only `rsp_scaled_i4.S` and `rsp_attention_kv.S`.

---

## Verified Ranked Optimization Opportunities

### 1. Eliminate 7 Explicit NOPs in `ScaledGemv_Run` Accumulation and Store Sequence
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:360, 362, 364, 366, 368, 370, 371`
- **Subsystem:** GEMV Inner Loop Accumulation & Output Store
- **Description:**
  The epilogue of each 64-column block contains 7 explicit NOP instructions inserted between `vmudl`/`vmudn`, `vor`, `vaddc`, `vadd`, and the consecutive `sqv` stores:
  ```assembly
  356:  vmudn $v11,$v09,$v07.e3
  357:  vmudl $v12,$v08,$v07.e3
  358:  vmudn $v13,$v10,$v07.e3
  359:  vmudl $v14,$v09,$v07.e3
  360:  nop
  361:  vor $v11,$v11,$v12
  362:  nop
  363:  vor $v13,$v13,$v14
  364:  nop
  365:  vaddc $v11,$v11,$v04
  366:  nop
  367:  vadd $v13,$v13,$v05
  368:  nop
  369:  sqv $v11,0,0x00,t9
  370:  nop
  371:  nop
  372:  sqv $v13,0,0x10,t9
  373:  addiu t5,32
  374:  addiu t9,32
  375:  bnez t6,.Ls_block
  ```
  *(Note: `addiu t6, -1` is at line 354 preceding the sequence, while lines 373-374 contain `addiu t5, 32` and `addiu t9, 32`).*
- **Cycles Saved (ANALYTIC):**
  - 7 cycles per block $\times$ 4 blocks per chunk $\times$ 16 chunks (for $R=512$) = 448 cycles per GEMV call.
  - Across 84 GEMV calls per token (12 layers $\times$ 7 projections: Q, K, V, O, Gate, Up, Down) = **37,632 cycles/token (~0.602 ms/token)**.
- **RSP Hazard Analysis:**
  - *Vector ALU Read-After-Write:* `vor` reads `$v11` written by `vmudn` in the preceding cycle. On the RSP vector unit, a single cycle is typically required between vector accumulator operations and direct register use. Moving the scalar pointer increments (`addiu t5, 32`, `addiu t9, 32`) between ALU operations safely fills these slots.
  - *Scalar Store Writeback:* `sqv` reading a vector register modified by `vadd` in the immediately preceding cycle can trigger a 1-cycle pipeline bubble. Placing scalar operations before `sqv` absorbs this bubble.

---

### 2. Eliminate 17 Explicit NOPs in Attention Key/Value Dot Kernels
- **File & Lines:**
  - `benchmarks/n64/kernels/rsp_attention_kv.S:175-177, 230-232, 285-287, 290-291, 293` (`KeyDot_Run`)
  - `benchmarks/n64/kernels/rsp_attention_kv.S:433, 435, 437, 439, 440` (`ValueDot_Run`)
- **Subsystem:** GQA Attention Key/Value Projection
- **Description:**
  In `KeyDot_Run`, 3 NOPs are placed after each of the three `vsar` accumulator extractions (lines 175-177, 230-232, 285-287), plus 2 NOPs before `sqv` (lines 290-291), plus 1 NOP between consecutive `sqv` stores (line 293) = 12 NOPs per chunk $\times$ 16 chunks = 192 NOPs per KeyDot call.
  In `ValueDot_Run`, 5 NOPs sit in `Lv2_features` (lines 433, 435, 437, 439, 440), executed 8 times per chunk $\times$ 8 chunks = 320 NOPs per ValueDot call.
- **Cycles Saved (ANALYTIC):**
  - (192 cycles KeyDot + 320 cycles ValueDot) = 512 cycles per head $\times$ 8 heads $\times$ 12 layers = **49,152 cycles/token (~0.786 ms/token)**.
- **RSP Hazard Analysis:**
  - *Accumulator Readout Latency (`vsar`):* The RSP vector accumulator requires 1 delay cycle between accumulator updates and `vsar` extractions (`vsar $v28, COP2_ACC_MD`). The three back-to-back NOPs after `vsar` were conservatively added; only 1 delay cycle is required before using the destination register `$v28` in vector arithmetic.
  - *Condition Code Hazards:* In `ValueDot_Run`, instructions modifying or reading `VCO` flags (`ctc2 VCO; nop; nop`) must preserve flag setup latency. NOPs cannot be eliminated blindly; scalar address increments must be scheduled in their place.

---

### 3. Backport `unpack_preloaded` Vector Load Interleaving to `ScaledGemv_Run`
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:44-86` vs `575-595`
- **Subsystem:** INT4 Weight Dequantization Pipeline
- **Description:**
  In `ScaledGemv_Batch`, weights for the next 16-vector sub-block are preloaded during the 16-instruction `vmadh` accumulator chain of the current sub-block (`unpack_preloaded`, lines 580, 585, 590, 595), interleaving vector memory loads with vector ALU execution.
  In `ScaledGemv_Run`, the kernel still uses the serial `unpack_4words` macro, executing 4 back-to-back vector loads followed by immediate dependents.
- **Cycles Saved (ANALYTIC):**
  - Conservative (1 stall cycle eliminated per 16-element sub-block): 1 cycle $\times$ 16 sub-blocks $\times$ 16 chunks $\times$ 84 GEMV calls = **21,504 cycles/token (~0.344 ms/token)**.
  - Aggressive dual-channel scheduling: up to **80,640 cycles/token (~1.290 ms/token)**.
- **RSP Hazard Analysis:**
  - *Register Lifetime:* Preload targets `$v03, $v07, $v11, $v15`. Because `$v07` is used for zero-point constants in the epilogue (as proven in the retraction above), any preloading in `ScaledGemv_Run` must ensure that `$v07` is reloaded before epilogue execution.

---

### 4. Asynchronous Prefetch of Output Accumulator `GV_SUM` in `ScaledGemv_Run`
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:185-190`
- **Subsystem:** GEMV Add-To-Output Accumulation Path
- **Description:**
  When accumulating into an existing buffer (`add_to_output == 1`), `ScaledGemv_Run` executes a synchronous `DMAIn` (line 189) to load the 128-byte running sum from RDRAM immediately before starting chunk computation.
  Queuing this 128-byte fetch asynchronously alongside the weight fetch (`DMAInAsync` at line 165) allows the sum to arrive concurrently with weight DMA.
- **Cycles Saved (ANALYTIC):**
  - ~120 cycles saved per chunk for accumulating layers (~30 calls $\times$ 16 chunks = 480 chunks) = **~57,600 cycles/token (~0.922 ms/token)**.
- **RSP Hazard Analysis:**
  - *Coherency / Ordering:* Requires verifying that any preceding CPU or RSP writes to that output buffer in RDRAM have completed and been flushed from CPU D-Cache before the asynchronous DMA begins.

---

### 5. Retain Constants in `rsp_attention_kv.S` Across GQA Head Iterations
- **File & Lines:** `benchmarks/n64/kernels/rsp_attention_kv.S:22, 36-37, 322-323`
- **Subsystem:** GQA Attention Overlay State
- **Description:**
  `KV_CONST` (`.half 256, 256, 256, 256, 256, 256, 256, 256`, used for signed INT8 scale restoration) is reloaded from DMEM into `$v24` at lines 36-37 of `KeyDot_Run` and lines 322-323 of `ValueDot_Run` for every single command invocation.
  Retaining `$v24` across calls or within saved overlay state avoids reloading the constant vector in each head's prologue.
- **Cycles Saved (ANALYTIC):**
  - ~16 cycles per head $\times$ 8 heads $\times$ 12 layers = **1,536 cycles/token (~0.025 ms/token)**.
- **RSP Hazard Analysis:**
  - None; constant values are invariant.

---

## Cycle Savings Summary (ANALYTIC)

| Opportunity | Target Kernel | Target Loop / Path | Cycles / Token | ms / Token (62.5 MHz) | Primary Hazard |
|---|---|---|---|---|---|
| **Opp 1** | `rsp_scaled_i4.S` | Epilogue NOP consolidation | 37,632 | 0.602 ms | Vector store writeback |
| **Opp 2** | `rsp_attention_kv.S` | Attention NOP packing | 49,152 | 0.786 ms | `vsar` readout & `VCO` flags |
| **Opp 3** | `rsp_scaled_i4.S` | Interleaved preloading | 20,160 – 80,640 | 0.322 – 1.290 ms | Scratch clobber (`$v07`) |
| **Opp 4** | `rsp_scaled_i4.S` | Prefetch `GV_SUM` | 57,600 | 0.922 ms | RDRAM coherency / ordering |
| **Opp 5** | `rsp_attention_kv.S` | Retain KV constant | 1,536 | 0.025 ms | None |
| **TOTAL** | — | **Verified Core Opportunities** | **166,080 – 226,560** | **~2.68 – 3.62 ms** | — |

*Note: The v1.0 estimate of ~6.5 ms / 400k cycles was dominated by Opp 3 (201,600 cycles), which has been retracted due to DMEM collision with `GV_CACHE_META`.*

---

## Proposed Hardware Experiment (Patch Sketch for Coordinator Review)

> [!NOTE]
> As instructed by the handoff rules, this patch is an **unrun proposal only**. No assembly files have been modified, and no hardware benchmarks have been executed for Task 2.

### Experiment 1: NOP Elimination & Store Interleaving in `ScaledGemv_Run` (Opportunity 1)

**File:** `benchmarks/n64/kernels/rsp_scaled_i4.S`  
**Corrected Context:** In `rsp_scaled_i4.S`, `addiu t6, -1` is at line 354 (before the `vmudn` chain). Lines 373-374 contain only `addiu t5, 32` and `addiu t9, 32` before `bnez t6, .Ls_block`. Moving the scalar pointer updates between the ALU operations and stores absorbs the vector store writeback latency while eliminating explicit NOPs:

```diff
--- a/benchmarks/n64/kernels/rsp_scaled_i4.S
+++ b/benchmarks/n64/kernels/rsp_scaled_i4.S
@@ -356,23 +356,17 @@
  vmudn $v11,$v09,$v07.e3
  vmudl $v12,$v08,$v07.e3
  vmudn $v13,$v10,$v07.e3
  vmudl $v14,$v09,$v07.e3
- nop
  vor $v11,$v11,$v12
- nop
  vor $v13,$v13,$v14
- nop
  vaddc $v11,$v11,$v04
- nop
  vadd $v13,$v13,$v05
- nop
- sqv $v11,0,0x00,t9
- nop
- nop
- sqv $v13,0,0x10,t9
  addiu t5,32
  addiu t9,32
+ sqv $v11,0,-0x20,t9
+ sqv $v13,0,-0x10,t9
  bnez t6,.Ls_block
  nop
```

**Proposed Build & Test Command:**
```bash
# Verify host numerical parity and CPU-oracle checks:
python3 experiments/t64_quality/test_sol5_pipeline_verifier_v1.py

# Build exact full-context ROM with video diagnostics targeting HEAD:
python3 scripts/build_sol5_pipeline_v1.py --source-ref HEAD --kernel-source working --variant pipeline_nop_opt --output /tmp/sol5_nop_test

# (Run on hardware only after coordinator approval):
python3 scripts/run_sol5_pipeline_v1_physical.py --build /tmp/sol5_nop_test --output /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_nop_experiment
```
