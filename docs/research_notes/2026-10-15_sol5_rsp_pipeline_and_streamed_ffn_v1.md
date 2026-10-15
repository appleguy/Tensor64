# SOL5 RSP pipeline and streamed knowledge FFN

## Summary

**MEASURED-PHYS:** the source-pinned SOL4 opt6 baseline at full 128-token context passes exact token and full-logit CRC checks across all five prompts: **490.144 ms/token, 2.040 tok/s**, RDRAM high-water **6,369,328 bytes**. Unattributed time is **0.624 ms/token** after the accounting fixes. The existing short-context baseline was approximately 452 ms/token; the new result validates the earlier full-context estimate, not an optimization speedup.

The opt6 anomaly largely moves quantization work into norm: the old quant improvement was 13.509 ms while norm rose 11.077 ms (MEASURED-PHYS). SOL5 also attributes fused-call setup/scale handoff, step embeddings and attention residual loops. These were real operations outside their stage timers.

GEMV/head pipeline and batching, fixed-point softmax, RSP norm/quant and RoPE, full-width prepared-input SwiGLU, and the streamed-FFN probe now build. **HOST-CHECK:** 33 narrow tests pass; standalone and combined decoder candidates stay within the local error gates. The fixed candidates use exact changed-contract CPU oracles; original SOL4 logit identity is retained only for the exact pipeline/batching variants. Physical candidate comparisons are in progress.

**ANALYTIC configuration:** the streamed probe transfers 1,585,152 / 3,170,304 / 6,340,608 bytes/token, with synthetic unique INT4 FFNs and trained resident layers. It omits the tied head to fit the prefetch layout, so full-token/head contention remains outside its claim.

The owner-present Reset recovered the console. Upload, completion, capture and strict verification remain in one locked session per ROM. No GPU, queue changes or Mac-model restart occurred. SOL5 remains incomplete until the optimization and overlap measurements finish.

## Current cursor

- Updated UTC: 2026-10-15T08:38Z. Lane H; canonical main, baseline `8e73370`, checkpoint HEAD `0da39b2`. Existing implementation commits `d9c82f5`, `32b73a2`, `1132269`, `4e965e2`. Guard passed natively on resume. This root-owned checkout needs process-local Git `safe.directory` configuration; do not use the guard's offline bypass.
- Own only SOL5-specific files and this note. Dirty shared Engram/decoder/exporter/guard files belong to another worker. No worktree or extra checkout.
- Evidence root: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/`. `full128_run3/strict.json` is accepted; `pipeline_run1` is currently executing after successful AUX warm upload. Do not access SRAM during its timed work or request another Reset.
- Original failed AUX attempts `full128_run1/2` remain preserved. They stopped before upload; the successful third session included owner Reset while the listener and lock remained active.
- Refreshed artifacts: `pipeline_build12`, `batch_build13`, `softmax_build4`, `swiglu_build3`, `stream_build6`, `combined_build1`. Every artifact binds its CPU oracle digest into the ROM identity. Fixed softmax/norm/RoPE/SwiGLU use declared changed contracts and local host gates.
- Product extraction now reads ACC_LO explicitly after VMUDN. Computational `.e0` is confirmed broadcast lane zero by installed libdragon encoding; no undefined `.e8` change was made. Scalar product tests and native builds pass; target parity remains the gate.
- All five SwiGLU next-token IDs match baseline; full-width product max local relative L1 is 0.1306% (HOST-CHECK). The LUT include, tail-guard cache visibility and strict-verifier precision/canary gaps are fixed. CPU preparation/reconstruction remain timed, so full activation fusion is incomplete.
- Immutable pause recovery packet remains `checkpoint_20261015T055621Z/CONTINUE.md`, with verified owned-source archive, manifest and patches. It is historical; prefer this cursor and current live evidence on resume.
- Next: finish exact GEMV comparison, batching, fixed softmax, then streamed FFN physical measurements; evaluate the combined norm/RoPE/SwiGLU candidate afterward. Never add `SOL5_DONE` without actual timing/overlap evidence.

## Bounded SOL4 review — ANALYTIC interpretation of physical counters

The raw all-prompt averages, rather than one prompt's stage values, give:

| MEASURED-PHYS, ms/token | opt5 | opt6 | Difference |
|---|---:|---:|---:|
| Total | 451.684 | 452.582 | +0.898 |
| Norm, including fused quant in opt6 | 10.639 | 21.716 | +11.077 |
| Remaining standalone quant | 32.465 | 18.956 | −13.509 |
| Sum of reported stages | 451.005 | 448.773 | −2.232 |
| Total minus stage sum | 0.680 | 3.810 | +3.130 |

Moving fused-call setup and scale handoff inside `norm` fixes attribution without changing numerical arithmetic. Two other real vector loops were outside all stage scopes: per-pass step-embedding addition and the attention residual. SOL5 attributes them to `embed` and `act` and records that contract explicitly. The old unaccounted delta cannot be causally assigned to struct setup alone; changed cache/code behavior and those untimed loops require measurement. This accounting fix does not demonstrate a real execution saving.

The fused implementation still writes and rereads `y_out`; its nullable-scratch path recomputes the normalized values. Fusion removes a max-scan pass, not every intermediate store. Any later RSP fusion must measure conversions, metadata handling, cache maintenance and dispatch inside the declared scope.

## Numerical and API contracts

The original E2E builder selected duplicated resident-block overlays rather than library overlays. SOL5 explicitly selects the committed library sources and records each source digest, native GCC/SDK hashes, ROM/ELF SHA and CPU-oracle inputs. The exact oracle digest is included in the ROM source fingerprint. Cache reuse requires the same numerical contract; a fixed-precision oracle cannot be relabeled as baseline. The batch canary covers both QKV and full-width gate/up. Optional candidates patch only a private, source-pinned build copy of the core; concurrent shared decoder changes are untouched.

Exact GEMV preserves signed per-tile `floor(dot × Q15 / 512)` and signed accumulation. The product reconstruction uses unsigned-low/signed-high multiplication; independent arithmetic checks cover every low word at signed-high boundaries and random centered INT4 accumulations (HOST-CHECK). DMEM sums grow to support 4096-column projections (ANALYTIC shape).

Softmax queues all eight query heads before one fence. CPU score scaling, Q8.8 conversion, V-scale metadata conversion, cache maintenance and one output-scale materialization per head remain inside `asoft`. There is no hidden preparation outside the timer. The RSP performs max, block-floating exponential LUT, denominator accumulation and Q15 weight quantization. Input range errors reject; logits are not silently clamped. An untimed C/RSP canary plus exact full-context token/logit-CRC comparison gate every physical candidate. The local error bound is empirical on tested inputs, not a proof or a quality result.

The norm/quant primitive consumes FP32 inputs directly on the RSP, applies a Q14/block-floating contract and returns activation codes, group sums and scalar scale metadata. A mean-square precision defect was found by exponent/epsilon stress cases and fixed in C and RSP. Standalone HOST-CHECK: maximum restored-vector relative L1 0.0551%, code difference one, over the tested stress vectors. It rejects unsupported ranges; Decoder HOST-CHECK now covers 15,365 norm calls over the five full-context fixtures, with maximum restored-vector relative L1 0.3086% against a 0.6% gate and unchanged next-token IDs. Physical parity remains a separate gate.

## Streamed knowledge-layer probe

The compact trained core occupies 3,443,264 bytes (ANALYTIC file layout), including an eight-row embedding stub containing the original token-zero row and the original norm/step/RoPE tables. The loader checks every section and shape explicitly; it never passes a shortened allocation to the full decoder loader. KV starts as deterministic synthetic full context. This is an architecture timing probe, not a full trained-token decoder.

Synthetic INT4/Q15 banks are unique, with complete untimed transfer CRCs. One reusable 3,170,304-byte RDRAM bank receives each PI transfer; the two-bank case does not pretend both banks fit simultaneously (ANALYTIC allocation). Knowledge layers perform unit-gamma RMSNorm, gate/up projections, SwiGLU, down projection and residual. The first is inserted after resident pass six; a second after pass twelve. Prefetch begins before the preceding six passes; the second begins after the first bank is consumed. All configurations use twelve resident passes (ANALYTIC schedule).

Serial and overlapped modes execute identical arithmetic and must match full output-vector CRCs from the independent CPU backend. Three repetitions cover resident control and each serial/overlap case (ANALYTIC sampling plan). A 4096-column down-projection canary checks exact RSP dots, outer scratch guards and the active output-boundary poison. Every case includes DMA setup/cache work, residual wait and knowledge compute in total time. Canonical v1 `E2E_STAGES` rows cover resident plus knowledge work; custom case rows bind output CRC, transfer/wait counters and placement. All ROMs poll AUX between cases and remain serviceable afterward.

PI readback must be LAT/PWD/PGS/RLS = 5/5/15/1 (ANALYTIC requested profile). The verifier reports added latency relative to the resident control and realized overlap as `(serial_total − overlap_total) / serial_DMA_wait`. Negative overlap is retained. This metric includes contention; it is not a timestamp of the exact PI completion interrupt. Residual wait is reported separately. Head transfer and head/FFN PI competition are outside this probe and must be measured before claiming a full RCSK token rate.

## Build-only artifacts and physical continuation

The table identifies immutable builds. Physical acceptance is reported separately below; a successful build alone is not MEASURED-PHYS. Earlier numbered builds are superseded and retained as evidence.

| Artifact | Numerical scope | ROM SHA256 |
|---|---|---|
| `full128_build9` | SOL4 exact baseline, corrected accounting | `5e51b0328589dd5b850c956f4a12c579babd789a4775af9e556f377551fe9936` |
| `pipeline_build12` | Exact GEMV pipeline | `1d5712d75cc6f4c4de45c6661bd92337aec72aefa22ebc114af6c76b4ba836ad` |
| `batch_build13` | Exact GEMV + QKV/gate-up batching | `35b982fa9ec5e66730b3cbd73cdcb529c0bb423c4bde74ad70a96cc8fe042127` |
| `softmax_build4` | Fixed softmax + GEMV, exact changed-contract oracle | `d55084a7810a4088e0ab2d50476f90c35901c2a83db22e770fa6aec42d81738f` |
| `norm_build2` | Fixed norm/quant + GEMV/batching, exact changed-contract oracle | `3ca4cfb0fd447ccfc5d50b6a94eb2085331ef0ae10f295dbb707e74a76e6a4ed` |
| `stream_build6` | Synthetic streamed FFN + trained resident core; no head | `145d16da3eb3adc9ca1ee28fe39bbd63cde2334829457a453231574021df8d0b` |
| `rope_build3` | Fixed RoPE + GEMV/batching, exact changed-contract oracle | `01d30412433cd3536cc8ce1400788d54cc21f7b8ec8974836586694bbbe8bf24` |
| `swiglu_build3` | Prepared-input full-width SwiGLU + GEMV/batching | `3f062228d2b196f24d64b45f35bd1418a86ea7bcad3d2bf74dd2ac4cb16db0c2` |
| `combined_build1` | All four bounded kernels + GEMV/batching | `109b31111226a3d3a21a257dd9c40c7120afe6b7987779ab00b13786b92cf923` |

The upload runner accepts both full-decoder and streamed-probe manifests and dispatches to strict offline verifier siblings. It holds the shared SC64 lock through upload, passive USB completion, SRAM capture and verification, with a session deadline below twenty minutes. It never polls SRAM during timed work. A nonresponsive guest aborts before upload unless an operator is present for manual Reset in that same session.

Once the owner confirms availability, launch the baseline with `scripts/run_sol5_pipeline_v1_physical.py --build <private-root>/full128_build9 --output <fresh-evidence-dir> --manual-reset-in-session` via the native Moshi-visible wrapper. **Only after `SOL5_LISTENER_READY` appears should the operator press Reset.** Do not upload now and capture in a later session. Subsequent AUX-responsive guests can use ordinary warm upload/capture.

## Physical results

**MEASURED-PHYS:** each row uses the same full-context fixture and nominal 46,875,000 Count ticks/s conversion; raw start/end/deltas and payload CRCs are preserved. These five repeated-prefix correctness prompts are not a language-quality evaluation.

| Run / numerical scope | ms/token | tok/s | Body GEMV MMAC/s | Head MMAC/s | RDRAM high-water bytes | Strict status |
|---|---:|---:|---:|---:|---:|---|
| `full128_run3`, original SOL4 arithmetic | 490.144 | 2.040 | 97.398 | 96.935 | 6,369,328 | accepted bit-exact |

**MEASURED-PHYS**, baseline stage means in ms/token: GEMV 262.419; head 43.269; softmax 49.709; activation plus residuals 33.809; norm 22.388; standalone quant 18.980; CPU GEMV materialization 16.835; attention key/value 13.283/10.823; attention quant/finalize 8.204/2.055; RoPE 4.650; embedding 2.220; KV store 0.875; unattributed 0.624. The full tied head is resident in this decoder; its row does not include cartridge transfer.

**ANALYTIC MAC counts:** resident body 25.559040 million, full head 4.194304 million per token. Reported effective rates divide these counts by the corresponding physical stage time, including dispatch/cache work. The original short-context opt5/opt6 results above remain separate controls; context-sensitive stages cannot be compared as isolated kernel speedups.

Evidence: `full128_run3/strict.json`, SRAM SHA256 `a37d09ad879e17c0ce39e0f5fffb570bc6c57d715400351a7cae38d6aef6002a`; ROM identity is in the artifact table. Remaining: candidate timings, streamed added latency/overlap/high-water and target parity for bounded activation contracts. No `SOL5_DONE` marker yet.

## Development checkpoint — 2026-10-15T05:56:21Z

**HOST-CHECK:** the new RoPE contract passed 9,600 trained calls across the full-context fixtures, with maximum local relative L1 0.0363% against the 0.6% gate and unchanged next-token IDs. Root fixed a big-endian status check and accepted the legitimate Q14 endpoint 16384. The strict gate also requires transactional rejection of a NaN in the last input. No physical parity or timing is established.

**INCOMPLETE:** prepared-input SwiGLU's original two-stage rounding failed a trained fixture at 4.72% local relative L1. Preserving the full product reduced the maximum over 7,680 host calls to 0.1306%, within the unchanged 0.6% gate. However, `swiglu_build2` failed native assembly because `sol5_swiglu_lut_rsp.inc` could not be found. There is no completed ROM for this variant. Its README, DMA tail-guard cache handling and strict-verifier contract still require updates; the recovery packet lists the exact changes.

A reviewer alleged both a broadcast-selector defect and a VMUDN destination-clamp defect. The installed libdragon `rsp.inc` explicitly maps computational `.e0` to raw selector 8 (broadcast lane zero), contradicting the selector allegation; do not replace it with an undefined `.e8` accessor. The VMUDN concern remains open and must be resolved before target adoption. These review findings are not physical failures.

## Primary source locators

ISA review: SGI *Ultra64 RSP Programmer’s Guide*, internal Rev. 1.0, scalar/vector pipeline rules and VMUDN/VMADH/VMULF descriptions; provenance in the corpus `RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`. Private source text is not copied into the repo. Native SDK references are `include/rsp_queue.inc` (overlay ABI/saved state), `include/rsp_dma.inc` (DMA wait modes), `include/dma.h` (`dma_read_async` alignment and completion), and `include/rspq.h` (idempotent init and syncpoints); SDK/archive hashes are recorded per build. Original physical evidence is opt5/opt6 `hw_run1/e2e_strict.json` under the private working root.

## Development log — 2026-10-15T08:38Z

Resumed with the owner at the console. The single-session manual Reset recovered execution; `full128_run3` passed exact token/logit CRCs, guards and accounting at full context. Narrow host suite: 33 passed. SwiGLU now preserves the full product, resolves its assembler include relative to the source, exposes DMA overruns through uncached-visible guard checks and requires its declared precision contract/canary in the strict verifier. Combined bounded-kernel host references and native build passed. These code checks are not physical acceptance of the candidate kernels.
