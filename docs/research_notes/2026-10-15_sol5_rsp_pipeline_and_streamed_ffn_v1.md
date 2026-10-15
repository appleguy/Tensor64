# SOL5 RSP pipeline and streamed knowledge FFN

## Summary

**MEASURED-PHYS:** at full 128-token context, the exact GEMV pipeline reduces the source-pinned SOL4 decoder from **490.144 to 460.673 ms/token** (**2.040 to 2.171 tok/s**), passing every token and full-logit CRC. Body GEMV rises from **97.398 to 107.823 MMAC/s**; head throughput from **96.935 to 107.192 MMAC/s**. This is a real gain, below the requested throughput target. QKV/gate-up batching is slower overall at **464.075 ms/token** and remains optional.

The measured pipeline has been promoted into the durable library's RSP source; executable microcode bytes match the accepted physical artifact exactly. Portable library tests pass. The accounting review attributes fused-call setup, scale handoff, step embeddings and attention residual loops; baseline unattributed time is **0.624 ms/token** (MEASURED-PHYS).

**HOST-CHECK:** bounded RSP softmax, norm/quant, RoPE and prepared-input full-width SwiGLU have individual/combined decoder builds with local error gates and exact changed-contract CPU oracles. They are not original-SOL4 logit-identical. CPU preparation/reconstruction remains in SwiGLU; standalone activation quantization remains CPU work. Full activation fusion is incomplete.

The owner requested visible liveness. New ROMs show status/step text and a one-second interrupt-driven heartbeat. The first display build asserted on an unsupported filter; its USB traceback is preserved. The corrected filter boots and the owner confirms the display works. Video-on controls are being measured separately because VI traffic changes the setup.

**ANALYTIC:** the streamed probe transfers 1,585,152 / 3,170,304 / 6,340,608 bytes/token using synthetic unshared INT4 FFNs and trained resident layers. Its head is omitted. Softmax/stream timing and activation-candidate parity remain pending. No GPU, queue changes or Mac-model restart occurred.

## Current cursor

- Updated UTC: 2026-10-15T08:59Z. Lane H; canonical main, HEAD `b5acb92` pushed. Numerical baseline `8e73370`; main-only guard passes natively with process-local `safe.directory` for this root-owned checkout. Never use an offline bypass.
- Own only SOL5 paths, the promoted `kernels/rsp_scaled_i4.S`, its API documentation and this note. Shared dirty Engram/decoder/exporter/guard files belong to another worker. No worktree/clone.
- Evidence root: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/`. Accepted: `full128_run3`, `pipeline_run1`, `batch_run1`. Current locked session: `video_batch_run3`, then queued `video_softmax_run1`, `video_stream_run1`, each upload/capture under its own lock and deadline. Read host USB logs only during timing; no SRAM/SC64 polling.
- Live job wrapper: `20261015T085638Z-56338`, `/tmp/sol5_video_corrected_sessions.sh`. The owner reset and confirms the corrected visible display works; prompt progress is advancing. Recheck actual processes/lock before any new operation. Another agent used the console between our runs; do not disturb or bypass its lease.
- Corrected visible artifacts: `video_batch_build3`, `video_softmax_build2`, `video_stream_build2`, `video_actprefetch_build2`, `video_combined_build1`. Older visible build names contain the failed FILTERS_DISABLED setup; never upload them. All artifacts bind their CPU oracle into ROM identity.
- Durable GEMV promotion is currently uncommitted; its executable `.text` SHA256 `e59aec8780457afb9671c8a3a70c4a04b910a7297074337cb775bea2828e1ae7` matches measured `pipeline_build12`. Host kernel suite passes. Batching remains opt-in; fixed approximations and activation-prefetch remain isolated probes.
- New experimental `rsp_gemv_pipeline_actprefetch.S` overlaps the next activation DMA after the first row tile. Read-only review found no lifetime/queue defect; it restores helper-clobbered t2. Performance remains HYPOTHESIS. No physical result yet; never promote without exact parity and timing.
- Failed attempts: initial AUX run1/2 before upload; `video_batch_run1` before upload on absent AUX; `video_batch_run2` boot assertion, own capture interrupted without SRAM scrape; traceback/receipt retained. Corrected video run3 is distinct. A lock-rejected launch created no run directory.
- Current source changes: HUD header/hooks in both harnesses, builder source/manifest binding, strict HUD evidence gates/tests, runner rejection of video-off uploads and fatal-assert cancellation, promoted GEMV/API comment, new prefetch candidate, this report. Narrow suite 35 passed; library CPU suite and native builds pass. GPU/WRX80/GLM untouched.
- Next: finish visible control → softmax → streamed FFN; measure combined activation kernels and the activation-prefetch candidate afterward. Commit only owned files; update cumulative library table and coordinator cursor. Full activation fusion still has CPU preparation/standalone-quant gaps; do not claim it complete or append SOL5_DONE prematurely.
- Historical pause backup: `checkpoint_20261015T055621Z/CONTINUE.md` with 73-source archive, patches and manifest. Prefer this live cursor over that historical snapshot.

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
| `pipeline_run1`, exact GEMV pipeline | 460.673 | 2.171 | 107.823 | 107.192 | 6,369,472 | accepted bit-exact |
| `batch_run1`, pipeline + QKV/gate-up batching | 464.075 | 2.155 | 107.744 | 107.148 | 6,388,224 | accepted bit-exact |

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

## Development log — 2026-10-15T08:59Z

**MEASURED-PHYS:** the exact pipeline saves 29.471 ms/token against the full-context baseline. Batching adds 3.401 ms/token relative to pipeline alone; CPU materialization rises from 16.837 to 19.499 ms/token, so the extra adapter is not promoted by default. The accepted pipeline is now copied into the durable RSP library source, with native executable-byte parity established.

The owner requested on-screen status. The new diagnostic uses one 256×240 16-bit framebuffer (122,880 bytes, ANALYTIC allocation) with VI resampling, CPU timer heartbeat and explicit prompt/case progress. Timer IRQ work is included in token timing and counted in telemetry; status rendering occurs between measured steps. Display traffic persists during every timed stage. Strict verification requires heartbeat counters for declared video-on builds. An unsupported-filter assertion was preserved and corrected; the owner confirms the corrected display works. Compare video-on variants against video-on controls.

The next deeper kernel experiment is activation-DMA prefetch: ACT DMEM is dead after loading v16–v23; queue its next block after one row tile while current vector values remain live. A DMA helper destroys t2, so the candidate reloads the centered sum. The FIFO can still stall, and no ≥10% gain is established. Keep the candidate isolated until the existing numerical canary and full-context physical parity/timing pass.
