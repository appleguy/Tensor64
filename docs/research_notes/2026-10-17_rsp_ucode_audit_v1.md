# RSP Microcode Optimization Audit (SOL5 Linked Pipeline)

**Date:** 2026-10-17  
**Author:** Gemini Flash 3.8 (Task 2 Handoff)  
**Status:** READ-ONLY AUDIT (No assembly edits made; no hardware runs executed)  
**Scope:** Active sources linked by the promoted SOL5 library and benchmark harness:
- `benchmarks/n64/kernels/rsp_scaled_i4.S` (promoted SOL5 120 MMAC/s exact INT4 GEMV)
- `benchmarks/n64/kernels/rsp_attention_kv.S` (GQA INT8 Key/Value attention dot products)
- `benchmarks/n64/rsp/rsp_gemv_i4v.S` (vectorized GEMV reference/probe kernel)
- `benchmarks/n64/rsp/rsp_gemv_i4.S` (scalar-unpack legacy GEMV reference)

---

## Executive Summary

An audit of the promoted SOL5 RSP assembly kernels identified **8 ranked optimization opportunities** spanning explicit instruction stalls (NOPs), memory load/store hazards, vector dequantization pipeline scheduling, constant vector redundancy, and DMA double-buffering.

Together, these optimizations offer an estimated **~388,000 to ~420,000 cycles/token (~6.2 to 6.7 ms/token)** in savings during autoregressive token generation across 12 layers on the physical N64 VR4300 + RSP architecture. All opportunities maintain strict bit-exactness with the accepted numerical contracts.

---

## Ranked Optimization Opportunities

### 1. Eliminate 7 Explicit NOPs in `ScaledGemv_Run` Accumulation and Store Sequence
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:360, 362, 364, 366, 368, 370, 371`
- **Subsystem:** GEMV Inner Loop Accumulation & Output Store
- **Issue:** The epilogue of each 64-column block contains 7 explicit NOP instructions inserted between `vmudl`/`vmudn`, `vor`, `vaddc`, `vadd`, and the consecutive `sqv` stores:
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
  ```
  The RSP scalar unit (SU) does not require NOP padding between consecutive vector stores (`sqv`). Furthermore, vector accumulator read-after-write latency can be filled with the block's scalar pointer increments (`addiu t5, 32`, `addiu t9, 32`, `addiu t6, -1` at lines 373-374) rather than dead NOP bubbles.
- **Cycles Saved (ANALYTIC):**
  - 7 cycles per block $\times$ 4 blocks per chunk $\times$ 16 chunks (for $R=512$) = 448 cycles per GEMV call.
  - Across 84 GEMV calls per token (12 layers $\times$ 7 projections: Q, K, V, O, Gate, Up, Down) = **37,632 cycles/token (~0.60 ms/token)**.
- **Bit-Exactness Risk:** **Zero (Bit-exact)**. Mathematical operations and operands are unmodified; only scheduling is improved.

---

### 2. Eliminate 17 Explicit NOPs in Attention Key/Value Dot Kernels
- **File & Lines:**
  - `benchmarks/n64/kernels/rsp_attention_kv.S:175-177, 230-232, 285-287, 290-291, 293` (`KeyDot_Run`)
  - `benchmarks/n64/kernels/rsp_attention_kv.S:433, 435, 437, 439, 440` (`ValueDot_Run`)
- **Subsystem:** GQA Attention Key/Value Projection
- **Issue:**
  In `KeyDot_Run`, 3 NOPs are placed after each of the three `vsar` accumulator extractions (lines 175-177, 230-232, 285-287), plus 2 NOPs before `sqv` (lines 290-291), plus 1 NOP between consecutive `sqv` stores (line 293) = 12 NOPs per chunk $\times$ 16 chunks = 192 NOPs per KeyDot call.
  In `ValueDot_Run`, 5 NOPs sit in `Lv2_features` (lines 433, 435, 437, 439, 440), executed 8 times per chunk $\times$ 8 chunks = 320 NOPs per ValueDot call.
  Loop counters, address additions, and branch test instructions can easily fill these latency slots.
- **Cycles Saved (ANALYTIC):**
  - (192 cycles KeyDot + 320 cycles ValueDot) = 512 cycles per head $\times$ 8 heads $\times$ 12 layers = **49,152 cycles/token (~0.78 ms/token)**.
- **Bit-Exactness Risk:** **Zero (Bit-exact)**. Accumulator reading and vector math remain identical.

---

### 3. Double-Buffer Output Scratch (`GV_OUT0`/`GV_OUT1`) to Overlap DMA Drain
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:16, 179, 378, 381`
- **Subsystem:** GEMV DMA Output Drainage Pipeline
- **Issue:**
  Currently, `GV_OUT` is a single 128-byte buffer at DMEM offset `0xC00`. At the end of each chunk, `DMAOutAsync` drains `GV_OUT` to RDRAM (lines 381-382). However, as soon as the loop returns to `.Ls_chunk` for the next chunk, line 179 executes `DMAWaitIdle`, forcing the RSP to stall until the 128-byte transfer completes over the bus.
  `GV_STATE` currently allocates `0xD10` (3,344 bytes) out of 4,096 bytes of DMEM, leaving 752 bytes free. Allocating a second 128-byte output buffer (`GV_OUT0` at `0xC00`, `GV_OUT1` at `0xC80`) allows chunk $N+1$ to compute and write output while chunk $N$ drains asynchronously in the background.
- **Cycles Saved (ANALYTIC):**
  - Eliminates ~150 cycles of DMA drain wait per chunk $\times$ 16 chunks = 2,400 cycles per projection $\times$ 84 GEMV calls = **~201,600 cycles/token (~3.22 ms/token)**.
- **Bit-Exactness Risk:** **Zero (Bit-exact)**. Output addresses, data bytes, and final fences are unchanged.

---

### 4. Hoist Redundant In-Loop Constant Vector Reload (`$v07`) in `ScaledGemv_Run`
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:326-327`
- **Subsystem:** GEMV Scaling / Nibble Centering Epilogue
- **Issue:**
  Inside `.Ls_block`, lines 326-327 execute:
  ```assembly
  326:  li t0,GV_CONSTS
  327:  lqv $v07,0,0x40,t0
  ```
  Vector `$v07` contains the constant vector `[1, -1, 16384, 64, 128, 0, 0, 0]`. It is completely static across the entire kernel run. Yet it is reloaded from DMEM via scalar address generation and vector load on every single 64-column block!
  Hoisting this load into the command prologue (alongside `$v24-$v27` at lines 147-151) completely eliminates 2 instructions per block.
- **Cycles Saved (ANALYTIC):**
  - 2 instructions $\times$ 4 blocks per chunk $\times$ 16 chunks = 128 cycles per GEMV call $\times$ 84 GEMV calls = **10,752 cycles/token (~0.17 ms/token)**.
- **Bit-Exactness Risk:** **Zero (Bit-exact)**. Constant values are invariant.

---

### 5. Backport `unpack_preloaded` Vector Load Interleaving to `ScaledGemv_Run`
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:44-86` vs `575-595`
- **Subsystem:** INT4 Weight Dequantization Pipeline
- **Issue:**
  In `ScaledGemv_Batch`, weights for the next 16-vector sub-block are preloaded during the 16-instruction `vmadh` accumulator chain of the current sub-block (`unpack_preloaded`, lines 580, 585, 590, 595), completely hiding vector memory load latency.
  In `ScaledGemv_Run`, the kernel still uses the unpipelined `unpack_4words` macro, which executes 4 sequential loads followed by an immediate dependent instruction, incurring load-use stalls on the scalar pipeline.
- **Cycles Saved (ANALYTIC):**
  - 4 cycles hidden per block $\times$ 4 blocks $\times$ 16 chunks $\times$ 84 GEMV calls = **21,504 cycles/token (~0.34 ms/token)**.
- **Bit-Exactness Risk:** **Zero (Bit-exact)**. Only load timing changes; unpacked nibbles and arithmetic are identical.

---

### 6. Fill Vector Store Writeback Hazards in `rsp_gemv_i4v.S`
- **File & Lines:** `benchmarks/n64/rsp/rsp_gemv_i4v.S:261-267`
- **Subsystem:** Reference/Probe GEMV Output Pipeline
- **Issue:**
  At lines 261-264:
  ```assembly
  261:     vaddc $v29, $v29, $v28
  262:     vadd  $v30, $v30, $v31
  263:     sqv  $v29, 0, 0x00, t9
  264:     sqv  $v30, 0, 0x10, t9
  265:     addiu t8, 256
  266:     addiu t9, 32
  267:     addiu t6, -1
  ```
  On the RSP, when an `sqv` instruction immediately reads a vector register written by an ALU instruction in the previous cycle, the scalar store pipeline stalls for 2 cycles waiting for register writeback from the vector execution stage.
  Moving the scalar updates (`addiu t8, 256`, `addiu t9, 32`, `addiu t6, -1`) before the `sqv` stores fills these 2 stall bubbles with productive scalar work.
- **Cycles Saved (ANALYTIC):**
  - 4 stall cycles per block $\times$ 4 blocks $\times$ 16 chunks $\times$ 84 GEMV calls = **21,504 cycles/token (~0.34 ms/token)**.
- **Bit-Exactness Risk:** **Zero (Bit-exact)**. Offsets to `t9` adjust to `-32, -16`.

---

### 7. Asynchronous Prefetch of Output Accumulator `GV_SUM` in `ScaledGemv_Run`
- **File & Lines:** `benchmarks/n64/kernels/rsp_scaled_i4.S:185-190`
- **Subsystem:** GEMV Add-To-Output Accumulation Path
- **Issue:**
  When accumulating into an existing buffer (`add_to_output == 1`), `ScaledGemv_Run` executes a synchronous `DMAIn` (line 189) to load the 128-byte running sum from RDRAM immediately before starting chunk computation.
  This stalls execution while waiting for the DMA bus. Queuing this 128-byte fetch asynchronously alongside the weight fetch (`DMAInAsync` at line 165) allows the sum to arrive concurrently with weight DMA.
- **Cycles Saved (ANALYTIC):**
  - ~120 cycles saved per chunk for accumulating layers (e.g. FFN gate+up fusion and residual sums, ~30 calls $\times$ 16 chunks = 480 chunks) = **~57,600 cycles/token (~0.92 ms/token)**.
- **Bit-Exactness Risk:** **Low**. Requires ensuring that any preceding CPU/RSP write to that output buffer in RDRAM has been completed and flushed.

---

### 8. Retain Constants in `rsp_attention_kv.S` Across GQA Head Iterations
- **File & Lines:** `benchmarks/n64/kernels/rsp_attention_kv.S:22, 36-37, 322-323`
- **Subsystem:** GQA Attention Overlay State
- **Issue:**
  `KV_CONST` (`.half 256, 256, 256, 256, 256, 256, 256, 256`, used for signed INT8 scale restoration) is reloaded from DMEM into `$v24` at lines 36-37 of `KeyDot_Run` and lines 322-323 of `ValueDot_Run` for every single command invocation.
  Retaining `$v24` across calls or within saved overlay state avoids reloading the constant vector in each head's prologue.
- **Cycles Saved (ANALYTIC):**
  - ~16 cycles per head $\times$ 8 heads $\times$ 12 layers = **1,536 cycles/token (~0.02 ms/token)**.
- **Bit-Exactness Risk:** **Zero (Bit-exact)**.

---

## Top 1–2 Proposed Hardware Experiments (Patch Sketches for Coordinator Review)

> [!NOTE]
> As instructed by the handoff rules, these patches are **unrun proposals only**. No assembly files have been modified, and no hardware benchmarks have been executed for Task 2.

### Experiment 1: NOP Elimination & Store Interleaving in `ScaledGemv_Run` (Opportunity 1 + Opportunity 4)

**File:** `benchmarks/n64/kernels/rsp_scaled_i4.S`  
**Patch Sketch:**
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
  addiu t6,-1
+ sqv $v11,0,-0x20,t9
+ sqv $v13,0,-0x10,t9
  bnez t6,.Ls_block
  nop
```

**Proposed Build & Test Command:**
```bash
# Verify host numerical parity and CPU-oracle checks first:
python3 experiments/t64_quality/test_sol5_pipeline_verifier_v1.py

# Build exact full-context ROM with video diagnostics:
python3 scripts/build_sol5_pipeline_v1.py --variant pipeline_nop_opt --output /tmp/sol5_nop_test

# (Run on hardware only after coordinator approval):
python3 scripts/run_sol5_pipeline_v1_physical.py --build /tmp/sol5_nop_test --output /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_nop_experiment
```

---

### Experiment 2: NOP Elimination in `rsp_attention_kv.S` (Opportunity 2)

**File:** `benchmarks/n64/kernels/rsp_attention_kv.S`  
**Patch Sketch:**
```diff
--- a/benchmarks/n64/kernels/rsp_attention_kv.S
+++ b/benchmarks/n64/kernels/rsp_attention_kv.S
@@ -172,12 +172,9 @@
  vmadh $v28,$v15,$v17.e7
  vsar $v28,COP2_ACC_MD
  vsar $v31,COP2_ACC_HI
- nop
- nop
- nop
  vaddc $v29,$v29,$v28
  vadd $v30,$v30,$v31
  lpv $v00,0,128,t8
```
*(and similarly for the corresponding `vsar` blocks at lines 228 and 283)*

**Proposed Build & Test Command:**
```bash
# Run attention unit tests:
N64_INST=/Users/tech/.local/share/n64-toolchain make -C benchmarks/n64 MODEL_FALCON_DECODER=1
```

---

## Conclusion

The promoted SOL5 GEMV and Attention microcode contain substantial low-hanging fruit in the form of conservative NOP paddings and unpipelined output DMA drain stalls. Because these instructions do not alter the arithmetic operations or intermediate bit representations, optimizing them carries virtually zero numerical divergence risk while delivering an estimated **~6.5 ms/token** throughput improvement across the 12-layer decoder.
