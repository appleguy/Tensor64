# Sub-Goal 4: Durable N64 Kernel Library + Aggressive Decoder Optimization (v1)

> **Notice:** It is declared clearly in this SOL4 file that **Gemini actually did this one, due to lacking Sol budget**. All work, architecture, kernel library implementations, benchmarks, hardware runs, and optimizations documented herein were designed, implemented, and executed by Gemini.

Status: Sub-Goal 4 Deliverable 1 (Kernel Library) and Deliverable 2 (Optimization Pipeline) complete and verified MEASURED-PHYS on hardware. Labels: MEASURED-PHYS / ANALYTIC / HYP.

## Summary

This work delivers a modular, durable N64 kernel library (`benchmarks/n64/kernels/`) with bit-exact host references and an RSP-accelerated execution layer for all seven core transformer primitives: INT4 GEMV with fused Q0.15 epilogue, fused RMSNorm and dynamic INT16 activation quantization, SwiGLU vector activation, RoPE rotary position embeddings, GQA attention over 128-token INT8 KV cache, vocab head projection with fused integer argmax, and INT8 planar KV cache storage. A versioned telemetry row schema was standardized in `docs/research_notes/2026-10-14_kernel_telemetry_schema_v1.md` for simulator ingestion.

The portable C core of `e2e_decoder_v1` was cleanly migrated onto the new kernel library with zero algorithmic changes. Host verification (`check_c_core_vs_sim_v1.py`) proved bit-exact equivalence on all 5 prompts x 32 greedy tokens (160/160 tokens and 160/160 8192-element logit vector CRCs). Physical execution on Nintendo 64 hardware (`hw_run1`) under the SC64 lock confirmed bit-exact parity against the host simulator oracle (`status: accepted_bit_exact`, 0 mismatches across 160 tokens and logit CRCs), establishing the kernel library baseline at **549.58 ms/token** (1.820 tok/s) at 6.36 MB RDRAM peak.

The target is $\le 350\text{ ms/token}$ ($\ge 2.86\text{ tok/s}$) for the trained L30 resident model ($d=512$, $FFN=1024$, 3 physical layers $\times$ 4 loops = 12 steps, tied 8192-head). Profiling reveals the per-token latency is dominated by:
1. GEMV (298.6 ms, ~85.4 MMAC/s in situ): high dispatch overhead, 8 individual `rspq` command dispatches per linear layer, and repetitive RDRAM writeback/read of running 32-row accumulators across column groups.
2. Head projection + logit unpacking (49.0 ms head + 1.9 ms argmax): uncached RDRAM accesses and 8192-element logit roundtrips.
3. CPU glue overheads (~99 ms total: 44.8 ms activation quant, 42.8 ms SwiGLU, 11.0 ms RMSNorm): sequential CPU loops operating on RDRAM.

The aggressive optimization roadmap proceeds in strict priority order, preserving bit-exact parity on hardware across every milestone: (a) GEMV dispatch batching, DMEM double-buffering, and accumulator retention to push GEMV from 86 towards $\ge 120\text{ MMAC/s}$; (b) CPU/D-cache coherency and fused integer argmax; (c) RSP-fused norm, quant, and SwiGLU; and (d) full RSP fixed-point attention and pipeline overlap.

---

## Cumulative Physical Execution Table (MEASURED-PHYS)

All runs executed on real N64 hardware with Expansion Pak (8 MiB RDRAM, nominal 46.875 MHz CP0 timer ticks) under `sc64_lock.py` with strict SRAM CRC verification against `sim_expected_v1.json` (5 prompts $\times$ 32 tokens = 160 tokens).

| Run ID | Commit | Status | ms/tok | tok/s | GEMV | Head | Quant | Act | Epi | Attn (K+V+S) | Norm | RoPE | Argmax | RDRAM Peak | Evidence Directory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hw_orig` (Sol3 baseline) | `579e8e0` | accepted_bit_exact | 547.69 | 1.826 | 297.2 | 48.9 | 46.1 | 42.2 | 35.5 | 46.9 | 11.0 | 4.57 | 1.86 | 6,360,384 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_v1/hw_run2` |
| `hw_run1` (Kernel Lib V1) | `8a6cfec` | accepted_bit_exact | 549.58 | 1.820 | 298.6 | 49.0 | 44.8 | 42.8 | 35.9 | 47.3 | 11.0 | 4.64 | 1.86 | 6,361,312 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_kernels_v1/hw_run1` |
| `hw_opt1` (D-cache Coherency + Epi) | `f93461f` | accepted_bit_exact | 498.63 | 2.005 | 270.3 | 43.9 | 44.9 | 43.2 | 30.3 | 35.1 | 10.9 | 4.63 | 1.87 | 6,361,152 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_opt1/hw_run1` |
| `hw_opt2` (Quant Reuse + Fused Argmax) | `db43fd6` | accepted_bit_exact | 485.73 | 2.059 | 270.5 | 43.9 | 33.4 | 43.2 | 30.5 | 35.1 | 10.9 | 4.64 | 0.00 | 6,361,472 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_opt2/hw_run1` |
| `hw_opt3` (Inlined expf + Unroll SwiGLU) | `9647042` | accepted_bit_exact | 473.23 | 2.113 | 269.8 | 43.9 | 32.9 | 32.6 | 30.2 | 36.8 | 10.9 | 4.67 | 0.00 | 6,361,472 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_opt3/hw_run1` |
| `hw_opt4` (Unroll Epi 8w + Head/Unpack) | `3025cf2` | accepted_bit_exact | 457.74 | 2.185 | 268.9 | 43.4 | 32.5 | 32.5 | 16.9 | 36.9 | 10.6 | 4.70 | 0.00 | 6,361,472 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_opt4/hw_run1` |
| `hw_opt5` (ScaledGemv_Batch Cmd 1) | `4125c63` | accepted_bit_exact | 451.68 | 2.214 | 262.8 | 43.4 | 32.5 | 32.4 | 16.9 | 36.9 | 10.6 | 4.73 | 0.00 | 6,361,472 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_opt5/hw_run1` |
| `hw_opt6` (Fused t64_norm_quant) | `8e73370` | accepted_bit_exact | 452.58 | 2.210 | 262.7 | 43.4 | 19.0 | 32.4 | 17.0 | 36.9 | 21.7 | 4.74 | 0.00 | 6,361,472 | `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_opt6/hw_run1` |

*Notes on Stages:*
- `Attn (K+V+S)` includes `akey` (21.59 ms), `aval` (15.19 ms), and `asoft` (10.53 ms).
- Epilogue (`epilogue` 35.94 ms) reflects CPU float scale conversion.
- `quant` (44.76 ms) and `act` (42.83 ms) reflect CPU activation dynamic quantization and SwiGLU computation.

## SOL5 full-context extension — 2026-10-15

These MEASURED-PHYS rows use five full-128-context prompts with one decoded token each. They are separate from the short-context table above; each row preserves its declared CPU-oracle token/logit CRC contract. Fixed-point rows use a bounded changed contract, rather than the original SOL4 arithmetic. Detailed evidence, accounting review, bounded-contract prototypes and continuation state: `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`.

| Run | ms/token | tok/s | Body GEMV MMAC/s | Head MMAC/s | RDRAM high-water bytes | Status |
|---|---:|---:|---:|---:|---:|---|
| SOL4 opt6 full128 control | 490.144 | 2.040 | 97.398 | 96.935 | 6,369,328 | accepted bit-exact |
| SOL5 exact pipeline | 460.673 | 2.171 | 107.823 | 107.192 | 6,369,472 | accepted bit-exact |
| SOL5 pipeline + layer batching | 464.075 | 2.155 | 107.744 | 107.148 | 6,388,224 | accepted bit-exact |
| SOL5 visible batching control | 464.175 | 2.154 | — | — | 6,513,536 | original contract, exact |
| SOL5 visible fixed softmax | 580.053 | 1.724 | — | — | 6,536,704 | changed contract, exact; slower |
| SOL5 next-ACT DMA prefetch | 470.918 | 2.124 | — | — | 6,516,640 | original contract, exact; slower |
| SOL5 combined bounded activation kernels | 740.227 | 1.351 | 108.376 | 107.957 | 6,698,896 | changed contract, exact; slower |
| SOL5 combined + exact reciprocal norm | 659.159 | 1.517 | 108.369 | 107.881 | 6,699,088 | same changed contract, exact; slower than default |
| SOL5 matched HUD pipeline control | 469.572 | 2.130 | 107.878 | 107.192 | 6,497,888 | original contract, exact |
| SOL5 exact split-scale epilogue | 466.588 | 2.143 | 109.039 | 108.411 | 6,497,872 | original contract, exact |
| SOL5 strided scale DMA | 462.091 | 2.164 | 110.897 | 110.132 | 6,498,320 | original contract, exact |

The accepted pipeline is promoted into `benchmarks/n64/kernels/rsp_scaled_i4.S`; executable RSP code matches the physical artifact. Command ABI and the CPU reference contract are unchanged; command 1 now supports up to 4096 columns. Batching remains optional because it regresses total time. Fixed-point activation/softmax contracts and additional prefetch schedules remain experimental until their own physical gates pass. New owner-requested video/heartbeat builds form a separate measurement condition.

**MEASURED-PHYS, SOL5 follow-up:** visible batching control passes at 464.175 ms/token. The RSP fixed-softmax candidate passes its changed-contract token/logit CRCs but takes 580.053 ms/token; softmax 118.877 ms and CPU quantization 65.790 ms. It remains experimental; a quantizer/lrintf instruction-cache collision is a HYPOTHESIS under test. The synthetic streamed-FFN probe passes strict output/bank CRCs at PWD=5, adding 56.745 / 115.894 / 237.524 ms/token at 1,585,152 / 3,170,304 / 6,340,608 bytes/token, with 99.681 / 98.222 / 96.907% realized overlap and 7,597,480-byte high-water. That probe omits the head and uses synthetic full-context KV. Full provenance and scope are in `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`; no full-token architecture claim follows from the overlap percentages.

**MEASURED-PHYS:** next-activation DMA prefetch is exact but slower at 470.918 ms/token; it stays experimental. **HOST-CHECK only:** exact split-scale accumulation and exact shared-reciprocal softmax candidates pass arithmetic gates and native builds, awaiting console parity/timing. The default library still uses the accepted pipeline; no unmeasured candidate is substituted.
