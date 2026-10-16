# SOL5 RSP pipeline and streamed knowledge FFN

## Summary

**SOL5 complete. Latest MEASURED-PHYS:** the promoted exact GEMV pipeline passes full-context/wide gates at **439.815 ms/token (2.274 tok/s)**, **120.662 body / 121.866 head MMAC/s**. Final RSP activation fusion passes at **638.807 ms/token**, **121.082 body / 121.769 head MMAC/s**, with integer BFP24 staging, one fence, direct code consumption by down GEMV and no FP32 RDRAM intermediate. Changed-contract activation kernels remain optional because the exact default is faster. See the completion audit below.

**MEASURED-PHYS:** at full 128-token context, the exact GEMV pipeline reduces the source-pinned SOL4 decoder from **490.144 to 460.673 ms/token** (**2.040 to 2.171 tok/s**), passing every token and full-logit CRC. Body GEMV rises from **97.398 to 107.823 MMAC/s**; head throughput from **96.935 to 107.192 MMAC/s**. This is a real gain, below the requested throughput target. QKV/gate-up batching is slower overall at **464.075 ms/token** and remains optional. A fresh visible control measures **469.572 ms/token**; exact split-scale and strided scale DMA measure **466.588 / 462.091 ms/token**, respectively. The latter reaches **110.897 body / 110.132 head MMAC/s**, still below target.

The measured pipeline has been promoted into the durable library's RSP source; executable microcode bytes match the accepted physical artifact exactly. Portable library tests pass. The accounting review attributes fused-call setup, scale handoff, step embeddings and attention residual loops; baseline unattributed time is **0.624 ms/token** (MEASURED-PHYS).

**MEASURED-PHYS:** corrected norm/quant, RoPE and SwiGLU pass startup canaries bit-exactly, including scale metadata, invalid-input preservation and guards. Earlier combined implementations measured740.227/659.159 ms/token; the former FP32-staged direct activation candidate measured636.118. Final integer-staged fusion measures638.807, including fused SwiGLU/FFN quantization in `act` and all preparation, cache, dispatch and scale work in their declared stages. Vector norm measures40.045 ms/token and reciprocal softmax93.457 in that final candidate. The fixed contracts and empirical0.6% host gates are unchanged; no trained-quality gain or overall speedup is claimed.

**MEASURED-PHYS:** the corrected visible control passes at **464.175 ms/token**, with status text and a one-second heartbeat. The initial fixed-point softmax integration passes its changed-contract oracle at **580.053 ms/token**: softmax takes **118.877 ms** and unrelated CPU quantization rises to **65.790 ms**. That CPU quantization anomaly does not recur in the reciprocal-softmax run (**19.219 ms**); its cause remains unestablished. Softmax stays experimental. An initial RSP command-length/argument ABI defect was fixed before the accepted run; the failed dump is preserved.

**MEASURED-PHYS:** the streamed probe now passes every bank CRC and full output-vector check at PWD=5. For **1,585,152 / 3,170,304 / 6,340,608 bytes/token**, added latency is **56.745 / 115.894 / 237.524 ms/token**, with **99.681 / 98.222 / 96.907%** realized overlap. RDRAM high-water is **7,597,480 bytes**. The synthetic unshared FFNs and synthetic full-context KV measure architecture feasibility; the head is omitted. Initial CRC failures were a corrected CPU-alias/physical-DMA-address bug, not PWD instability. No GPU, queue changes or Mac-model restart occurred.

## Current cursor

- Updated UTC: 2026-10-16T16:30:47Z. **SOL5 complete**; code commits `40a786b` (default GEMV) and `afdf022` (optional integer fusion), canonical Mac Pro main. Concurrent Lane M commits and unrelated untracked G3 verifier/results, `scan_results.json` and Nintendo Power material preserved. No GPU/queue/local-heavyweight-model/worktree changes by SOL5.
- B: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/`. Final strict revalidation of all seven required captures: `completion_reverify_20261016T162758Z.json`. Timing/stage rows: `decoder_analysis_resume_20261016_v2.json`. Raw SRAMs, build/source/ROM/oracle hashes and run receipts remain private.
- Default accepted/pushed GEMV: `video_cached_wait_build1` → `video_cached_wait_run2`, 439.814810 ms/token,120.661903 body/121.865833 head MMAC/s,6,498,368 B high-water; matching `video_cached_wait_wide_run1` passes including4096 columns. Native library text/data equal physical artifact (`promoted_wait_parity_20261016.json`); six host test groups pass.
- Final fusion: `video_bfp_fusion_build4` → `video_bfp_fusion_run2`, **638.806562 ms/token**,121.082495 body/121.769100 head MMAC/s,6,897,040 B high-water. All intermediates/codes/sums/scale/guards/invalid cases and five full-context token/logit CRCs pass.43 verifier/cache/product tests pass. Source-to-commit equality: `fusion_committed_source_binding_20261016.json`. Producer/consumer text2928/2448 B; data+BSS3052/1424 B, within separate4-KiB limits.
- Reuse completed `video_stream_run3` architecture evidence; reciprocal softmax, combined GEMV and vector norm handoff candidates all accepted. No new streaming architecture measurement. Provisional fusion build2/run1 is retained but is not final evidence; builds1/3 never uploaded.
- Console **idle/AUX rebooted**, no staged continuation. Final physical PID23706 is terminal/missing; final DONE captured, strict acceptance,379.61-second session, successful AUX teardown. Nonblocking flock verifies lock free; no serial holder observed. Recheck live ownership before any future hardware use.
- Native Luna xhigh audit complete/idle in Herdr codex `sol5-luna-fusion-v2` (`w2:p7`); report/adjudication below. No more SOL5 worker work remains. Owner-authorized usage; remaining provider budget UNKNOWN.
- Next: coordinator may integrate these scoped performance results into its model. Further activation speed tuning or accumulator-carry research is independent future work, not required SOL5 completion. Retain exact default and explicit changed-contract/empirical-quality limits.

SOL5_DONE 2026-10-16T16:30:47Z afdf02259cca07b8a1037ab36bc22f8d6abbaf9e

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

**MEASURED-PHYS**, accepted `video_stream_run3`, three repetitions per configuration:

| Bytes/token | Unshared FFNs (ANALYTIC shapes) | Serial ms/token | Overlapped ms/token | Added ms/token | Serial DMA wait ms | Residual wait ms | Realized overlap |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,585,152 | one 512→2048→512 SwiGLU | 580.187 | 473.233 | 56.745 | 107.297 | 0.001 | 99.681% |
| 3,170,304 | one 512→4096→512 SwiGLU | 743.140 | 532.382 | 115.894 | 214.573 | 3.079 | 98.222% |
| 6,340,608 | two independent 512→4096→512 SwiGLUs | 1,069.894 | 654.012 | 237.524 | 429.157 | 11.988 | 96.907% |

The resident-only control is **416.488 ms/token** and high-water **7,597,480 bytes** (MEASURED-PHYS). The overlap metric below includes contention and compute variation; high overlap does not remove FFN compute cost. The largest case adds approximately **238 ms/token** despite hiding most DMA. ROM SHA `445adf10b9b51aa16631ae205c2c6f1dc4e8ab712c84d4dbfdf13b1f36eb948d`; SRAM SHA `84216d40a0cae4853e089ab41e1a188c1082a1689e5be29d7f11104e4e3e5d51`; complete per-stage rows are in `video_stream_run3/strict.json` and the retained SRAM.

**ANALYTIC limitation:** high-water leaves 791,128 bytes before the 8 MiB limit. The full resident INT4 vocab head cannot simply be added to this allocation. A rank-128 head's approximate 0.56 MB weights may fit with runtime scratch, or the bank/head lifetimes must be scheduled differently; neither head arrangement is measured here. Do not add a head time and call the sum an established complete decoder result.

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

Use `scripts/run_sol5_pipeline_v1_physical.py --wait-lock 0 --build <fresh-video-build> --output <fresh-evidence-dir>` via the native Moshi-visible wrapper. Video-off historical controls are retained for offline verification but rejected for new uploads. If AUX is unavailable and the owner confirms console availability, add `--manual-reset-in-session`. **Only after `SOL5_LISTENER_READY` appears should the operator press Reset.** Do not upload now and capture in a later session.

## Physical results

**MEASURED-PHYS:** each row uses the same full-context fixture and nominal 46,875,000 Count ticks/s conversion; raw start/end/deltas and payload CRCs are preserved. These five repeated-prefix correctness prompts are not a language-quality evaluation.

| Run / numerical scope | ms/token | tok/s | Body GEMV MMAC/s | Head MMAC/s | RDRAM high-water bytes | Strict status |
|---|---:|---:|---:|---:|---:|---|
| `full128_run3`, original SOL4 arithmetic | 490.144 | 2.040 | 97.398 | 96.935 | 6,369,328 | accepted bit-exact |
| `pipeline_run1`, exact GEMV pipeline | 460.673 | 2.171 | 107.823 | 107.192 | 6,369,472 | accepted bit-exact |
| `batch_run1`, pipeline + QKV/gate-up batching | 464.075 | 2.155 | 107.744 | 107.148 | 6,388,224 | accepted bit-exact |
| `video_batch_run3`, matching batching + visible HUD | 464.175 | 2.154 | — | — | 6,513,536 | accepted original-SOL4 bit-exact |
| `video_softmax_run2`, HUD + bounded fixed softmax | 580.053 | 1.724 | — | — | 6,536,704 | accepted changed-contract bit-exact; slower |
| `video_actprefetch_run1`, HUD + next-ACT DMA prefetch | 470.918 | 2.124 | — | — | 6,516,640 | accepted original-SOL4 bit-exact; slower |
| `video_combined_run5`, all four bounded kernels | 740.227 | 1.351 | 108.376 | 107.957 | 6,698,896 | accepted changed-contract bit-exact; slower |
| `video_norm_recip_run1`, exact reciprocal norm in combined decoder | 659.159 | 1.517 | 108.369 | 107.881 | 6,699,088 | accepted same changed-contract bit-exact; slower than default |
| `video_pipeline_control_run1`, matched HUD pipeline control | 469.572 | 2.130 | 107.878 | 107.192 | 6,497,888 | accepted original-SOL4 bit-exact |
| `video_split_scale_run1`, exact split-scale epilogue | 466.588 | 2.143 | 109.039 | 108.411 | 6,497,872 | accepted original-SOL4 bit-exact |
| `video_scale_dma_run1`, strided scale DMA | 462.091 | 2.164 | 110.897 | 110.132 | 6,498,320 | accepted original-SOL4 bit-exact |

**MEASURED-PHYS**, baseline stage means in ms/token: GEMV 262.419; head 43.269; softmax 49.709; activation plus residuals 33.809; norm 22.388; standalone quant 18.980; CPU GEMV materialization 16.835; attention key/value 13.283/10.823; attention quant/finalize 8.204/2.055; RoPE 4.650; embedding 2.220; KV store 0.875; unattributed 0.624. The full tied head is resident in this decoder; its row does not include cartridge transfer.

**ANALYTIC MAC counts:** resident body 25.559040 million, full head 4.194304 million per token. Reported effective rates divide these counts by the corresponding physical stage time, including dispatch/cache work. The original short-context opt5/opt6 results above remain separate controls; context-sensitive stages cannot be compared as isolated kernel speedups.

Evidence: `full128_run3/strict.json`, SRAM SHA256 `a37d09ad879e17c0ce39e0f5fffb570bc6c57d715400351a7cae38d6aef6002a`; ROM identity is in the artifact table. Remaining: further candidate timings, direct activation fusion and the requested GEMV throughput target. Streamed overlap and combined changed-contract physical parity are established within their stated scope. No `SOL5_DONE` marker yet.

**MEASURED-PHYS:** visible softmax-run stage means are GEMV 237.260, head 39.071, softmax 118.877, standalone quant 65.790, norm 21.962, activation 35.362 and CPU materialization 19.320 ms/token; unattributed time is 0.645 ms/token. The slow scalar restoring-division implementation is not a speedup. The separate quantization regression requires a discriminating experiment before a causal claim. `video_softmax_run2/strict.json` binds ROM SHA `19c64ded934de3c972f3c450d39c11243b2d9828753ca5724592055a52a28ab1` and SRAM SHA `8c3f84afda980eae7739c28ac0be9e8fdea3f7fc8894a0197f63f9a63460f294`.

**MEASURED-PHYS:** the visible batching control differs by +0.101 ms/token from its video-off counterpart in this single comparison. This does not isolate a general VI/IRQ overhead. Its heartbeat advanced 267 times, with 226,439 interrupt-handler ticks across the complete run. ROM SHA `21ff8c25606bd3d3bddc028418dc54d015c108948fa274acf6ac79df984339a9`.

## Development checkpoint — 2026-10-15T05:56:21Z

Historical checkpoint; the Current cursor and later development entries supersede its incomplete build/review status.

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

## Development log — 2026-10-15T13:05Z

The exact GEMV promotion and visible heartbeat were committed in `97f61e7`. Softmax's initial command ABI overran rspq: two arguments occupy eight command bytes, with the first in a0. Correcting the length and argument registers makes startup canaries and the complete changed-contract token/logit-CRC gate pass on hardware. The measured regression above prevents default promotion.

The streamed probe's initial checksum failures are retained as failed experiments. Diagnostic run2 compares full and 65,536-byte transfers at PWD=7 and PWD=5 (ANALYTIC diagnostic design). Every mode failed, while CPU cart reads returned the expected first words. Telemetry exposes a KSEG1 source address passed unmodified to async DMA. The installed SDK's `dma.h` explicitly documents that legacy blocking `dma_read` forces addresses into the physical ROM window; asynchronous `dma_read_async` accepts the full peripheral address. The probe now converts DragonFS's alias to a checked physical ROM address. Timing stays rejected until a fresh build passes all banks, the wide canary and the complete output-vector checks. This failure does not invalidate the owner's measured PWD=5 planning rate.

## Development log — 2026-10-15T13:26Z

**MEASURED-PHYS:** corrected stream build4/run3 passes all three banks, the wide canary and every serial/overlap output-vector CRC. The table above replaces pending streaming status. Activation-prefetch build3/run1 is exact but slower; it is not promoted. Combined build3/run1 asserts before timing because an eight-byte metadata output was invalidated through the SDK's strict complete-cache-line API. The same issue existed in RoPE's eight-byte status; both wrappers are corrected in `f82edd9`, with exclusive output-edge-line ownership documented. Corrected combined build4 passes native compilation and host oracles but has no physical acceptance. Its predecessor's USB traceback is retained. Shared automatic crash recovery did not recover this SDK assertion/inspector path; AUX teardown failed, so further physical work awaits operator Reset availability with no ROM staged.

**ANALYTIC:** the new exact GEMV candidate decomposes `S=512*q+u`, `r=128*u`. With unsigned low D and signed high D, the four SGI mixed multiplies leave `floor(Dlo*r/65536)+Dhi*r+Dlo*q+(Dhi*q<<16) = floor(D*S/512)` directly in ACC. VSAR LO/MD yields the existing signed output. This follows the guide's double-precision multiply recipe (printed pages 61–64, Figure 3-10, Table 3-4); clamp-sensitive VD results are ignored. Seven vector arithmetic instructions disappear; scalar coefficient setup adds work. Native text falls by 24 bytes to 3,632 bytes. No throughput projection is treated as measured.

**HOST-CHECK:** split-scale tests cover every low word at signed-high/scale boundaries and every positive Q15 scale at dot boundaries. Shared-reciprocal softmax computes exact `R=floor(2^31/d)` once per head. For `n<32768`, provisional `floor(n*R/65536)` is low by at most one; its residual is below `1.5*d<65536`, allowing an exact low-word product and one correction. Original half-up rounding follows. All 536,870,912 normalized-domain pairs and 16,384 reciprocal constructions pass; the tracked C test reproduces this arithmetic gate. This preserves q8_bf_v1, rather than introducing another approximation contract. Native build and independent full-context CPU oracle pass; RSP instruction parity/timing is pending.

Recommended deeper kernel increment: finish direct FP32 SwiGLU preparation and output quantization on the RSP as one declared numerical contract, then remove the CPU intermediate round trip. Existing prepared-input SwiGLU does not fulfill that fusion yet. Keep this separate from the now-measured streaming architecture result, and retain the measured exact library as the default until every candidate passes the physical gate.

## Development log — 2026-10-15T17:24Z

The owner Reset recovered the console. Combined run2 failed its untimed norm canary; the listener incorrectly treated its RUN save marker as terminal completion and captured a partial payload. Strict verification rejected it. Its CRC-valid diagnostic payload identifies the phase before any timed cases began; the original receipt is retained alongside a correction record. The listener now accepts only an exact final-DONE marker with a positive sequence. Failed guests emit a separate USB failed-idle signal, ending the session without SRAM access. Five pipe-level tests exercise RUN, incomplete, fragmented, malformed and valid completion; the full narrow suite passes 44 tests (HOST-CHECK).

The norm encoder's shifted input prefix was not masked to one bit per division iteration. A host counterexample demonstrated a wrong quotient/remainder; the mask correction is committed in b3bc0e8. MEASURED-PHYS: all seven norm target canaries now match codes, sums and Q31 scale metadata exactly. RoPE passes all four valid vectors and transactional last-element NaN rejection. SwiGLU then exposed a separate ISA immediate bug: literal 32768 in SLTI encoded as negative 32768. The old ELF disassembly proves both encodings. Materializing the threshold in a register makes all three SwiGLU lengths pass output/exponent/guard checks exactly. The combined full-context run5 is advancing; its timing remains pending strict final capture.

ANALYTIC: the new norm-reciprocal candidate uses R=floor(2^31/d), P=floor(n*R/65536), Pc=min(P,32767), then q0=floor(Pc*8191/32768). For 0<=n<=d<=32767, q0 is low by at most one; the exact residual is below 1.375*d<65536. One correction and the original ties-to-even round recover the unchanged contract. VMADM consumes unsigned Rhi, including 32768 at d=1; MFC2 is masked before clipping P. A host gate caught and corrected the reciprocal constructor's d=1 leading-bit case. HOST-CHECK: all 536,887,295 pairs pass; native build and independent decoder CPU oracle pass. Physical timing/parity is pending; no default-library promotion.

## Development log — 2026-10-15T17:37Z

**MEASURED-PHYS:** complete combined build8/run5 now passes final-DONE, every token/full-logit CRC, guards and all target canaries. Total 740.227 ms/token, with norm 133.511, softmax 119.012, activation 88.759 and RoPE 28.828 ms/token. ROM SHA `f72200d7e5b908362abf2d844e83449488a84164cd9835f0bd870a1a78150dc7`; SRAM SHA `69dcf39bd9dcf364710482b195b589b24011c2a9b2446697f7cbd0cf1f3dff3c`. This proves the bounded numerical implementation, not a speedup or a trained quality improvement.

**MEASURED-PHYS:** exact shared-reciprocal norm build1/run1 preserves that complete changed-contract oracle and reduces norm to 52.265 ms/token and total to 659.159 ms/token (1.517 tok/s), high-water 6,699,088 bytes. Softmax remains 119.321 ms/token, activation 88.738, RoPE 28.805 and standalone quant 19.859. ROM SHA `ae6df70d281521dc892b8845a64bc97b0c71fffb189bf14a2fc6316548a4623c`; SRAM SHA `8782f200536d6b521dc27dedd88ab0f1ed11ac67316e9ad73ae52ad3a57d73f7`. The reciprocal changes arithmetic scheduling only, preserving the existing rounding, codes and metadata. **HOST-CHECK:** 536,887,295 numerator/denominator pairs plus every reciprocal constructor pass the tracked C proof. Remaining FP32 conversion and scalar work explain why this experimental RSP norm still trails CPU norm; no default promotion.

**ANALYTIC scheduling candidate:** `rsp_gemv_pipeline_scale_dma.S` gathers the four tile scales per 32-row chunk in a single two-dimensional SP DMA: width 8 bytes, height columns/64, source pitch rows/4. Scales occupy a 512-byte DMEM slab for at most 64 K groups. PARAM and accumulator scratch move above that slab; native microcode text/data are 3,600/3,984 bytes. The accepted GEMV arithmetic is unchanged. An independent Luna source audit finds no address/stride hazard under the current shape bounds. Build-only until the wide canary and full decoder pass physical verification; no throughput claim yet. Potential benefit is fewer metadata DMA commands and less FIFO pressure, not fewer weight bytes.

## Development log — 2026-10-15T17:51:27Z

**MEASURED-PHYS:** matched visible pipeline control passes at 469.572 ms/token; exact split-scale candidate passes at 466.588. Body GEMV changes 236.925→234.403 ms/token and head 39.129→38.689; other stages are close in this pair. The fresh control's activation stage is 43.055 ms/token, versus the older baseline's 33.809; source/ELF layout differs, so whole-token comparisons must retain the control identity. No cause is established for that older difference.

**MEASURED-PHYS:** strided scale DMA passes both the wide streamed gate and full decoder. Full decoder: 462.091 ms/token; body/head 110.897/110.132 MMAC/s; high-water 6,498,320 bytes. Detailed stages and raw evidence remain in `video_scale_dma_run1/strict.json` and `decoder_analysis_handoff.json`. No ≥120 MMAC/s claim or default promotion. Owner requested handoff; capture completed and the lock was released before yielding.

`video_pipeline_control_run1` ROM SHA `31a6618711691a3c1619f7339ba89b3240d9e197a3525c5d62eb4adeecd7a895`; SRAM SHA `83cb1a84e1c0dc296c2171b62365ddbff9d7fce40173bf6444af41e7f1380b42`.

`video_split_scale_run1` ROM SHA `eaa60d21d2c718a8abb304df1d014aca3b3e621748097577be339639f19268df`; SRAM SHA `4c7b276feead43a638703246888da308b11f5e344a363ba42cb25dc27fe5c9df`.

`video_scale_dma_run1` ROM SHA `b0d0c5cec2a8c63e10b5bbcca1519c7e24ff43d479fdabec0a4ca111d8e02db7`; SRAM SHA `7923e33381ed8eee833075cafc7c2bb37a96732391b8e4c9a1280095fb12e3a6`.

## Independent ideas backlog (resume only within SOL5 scope)

- **SOL5-K1 — Eight-lane norm quotient.** Done within prototype scope: physical canary/full decoder CRC acceptance, norm40.006 ms/token. Default promotion is not established; total timing was confounded by older GEMV source.
- **SOL5-K2 — Retain dot accumulator through nibble extraction.** Status: HYPOTHESIS; source review only. Current unpack multiplies destroy ACC. LHV alternate-byte loads plus masks could expose nibble values shifted7/11; separate low/high-column VMUDN/VMADN passes may retain ACC, then exact shift/add/centering feeds the existing scale epilogue. No tile-byte or training change intended. Extra LSU work may erase savings. Verify address+1/wrap and load shift semantics in primary guide, prove 48-bit bounds, then build an isolated exact dot canary before integration. No measured speed claim. Luna review findings, if completed, follow below.
- **SOL5-K3 — Complete activation fusion.** DONE in SOL5 scope: normalized integer BFP24 staging, one fence, direct down-GEMV code consumption and complete physical acceptance. No FP32 RDRAM intermediate or CPU element loop. It is optional at638.807 ms/token versus439.815 default; additional speed tuning is future work.

**SOL5-K2 review result — source evidence, unresolved:** SGI RSP Programmer's Guide printed pp.185–186 supports LHV alternate-byte addressing and byte<<7 placement, with three load-delay slots. However, its VMADN operation notation on pp.270–271 names ACC31:0 without explicitly establishing carry into ACC47:32. The proposed high-nibble path can exceed 32 bits even at the current activation bound: 32 × 0x7800 × 8191 = 8,052,080,640 (ANALYTIC). No implementation has been written. Before any decoder integration, a focused 8×64 row-distinct physical canary must test mapping, signs and all three accumulator slices under overflow. This is an unresolved source/ISA question, not an observed hardware defect. An xhigh fresh-context review is recommended for this proof and activation-fusion design; high remains suitable for builds/captures. No high-versus-xhigh task comparison was measured.

## Development log — 2026-10-15T18:35:00Z

Resumed the three immutable handoff candidates with exclusive, Moshi-visible, <=20-minute upload/capture sessions. Every row below passes exact tokens/full-logit CRCs, guards, final DONE, strict verifier and AUX teardown. No staging/GPU/queue changes. Reciprocal softmax reduces its stage from 118.877 to 93.652 ms, still slower than CPU softmax; the earlier CPU quantization regression does not recur (19.219 ms). Vector norm's own stage falls from 52.265 to 40.006 ms. Its complete decoder uses the older pinned GEMV (97.716 body MMAC/s), so the 676.794 ms total is not a controlled regression measurement of norm alone.

| MEASURED-PHYS run | ms/token | body MMAC/s | head MMAC/s |
|---|---:|---:|---:|
| `video_soft_recip_run1` | 508.801 | 107.775 | 107.423 |
| `video_scale_dma_split_run1` | 459.418 | 112.074 | 111.259 |
| `video_norm_vector_run1` | 676.794 | 97.716 | 97.258 |
| `video_cached_act_run1` | 449.070 | 116.273 | 117.358 |

The new cached-ACT overlay passes the wide physical gate and decoder; it saves 10.349 ms/token against combined scale-DMA/split-scale. Mode-dependent DMEM storage caches up to512 activation columns per command; larger shapes retain streamed ACT and strided metadata. The initial Luna alias allegation confused M0=0x080 with M1=0x090; the corrected audit checks actual SHA and installed DMA helpers, and identifies no fault. Native text/data are3680/3968 bytes. No >=120 claim or default promotion.

HOST-CHECK: standalone quant Q14/Q15 prototypes failed the unchanged trained 0.6% added-error gate on sparse vectors (0.89%/0.80%) and were replaced by24-bit aligned significands with exact scalar rational quotients. Build7 passes all five trained CPU oracles (15,360 calls, max0.00399%) and native linking. Boundary suite560 cases and1,000,000 quotient pairs passes. Exact half-code adversarial vectors show why one-code bounds do not imply a universal0.6% L1 bound (observed2.271%); the decoder gate remains empirical and unchanged. Physical startup canaries pass; full capture/timing is still pending at this checkpoint. Full SwiGLU preparation/reconstruction fusion remains open.

Raw and derived evidence: `decoder_analysis_resume_v2.json`, each create-only run's `strict.json`, `run_receipt.json` and SRAM under B. Luna source/design audits are preserved there. This entry is a progress checkpoint, not SOL5 completion.

`video_soft_recip_run1` ROM SHA `3c4f597a3dba942f6c97b7e2d13d4ea138b74a6c351d2a7c4674bb10840f5563`; SRAM SHA `914b4dd17ce4da97411b22906286b49598b435fc0b56212ae5ac738b4ca32938`.

`video_scale_dma_split_run1` ROM SHA `0c4c5d7885ce9020dc2f5cc2552553eb90640116b29ae4638747ef36d6a4760f`; SRAM SHA `fadb84fb199d59db1889f25022954e3544cfab196d6eed0cee6ea3a3df4d8ccd`.

`video_norm_vector_run1` ROM SHA `29f086ecc146985931e5efc25efc754c76b4f118b37941543ab1158a67e0d11b`; SRAM SHA `4852042cf8b979bc633ad994277d31893ffdc3c6c929a24f5277690de9e12011`.

`video_cached_act_run1` ROM SHA `5802ee3e24d42bcb9f909971017b9167ef970041873f654882b2a512d35880ae`; SRAM SHA `2d36f49a9af80591e1ff130dc20221b51aa5e6a1a9ccf4f9a6829358ad2a26ba`.

## Development log — 2026-10-15T19:01:55Z

Owner requested a repository checkpoint. Finished the live activation capture before stopping; no further ROM was uploaded. Every following result passes final DONE, strict full token/logit CRCs, guards and AUX teardown. Source/ROM/oracle bindings and SRAMs remain under B; derived rows are `decoder_analysis_checkpoint_v3.json`.

| MEASURED-PHYS run | ms/token | body MMAC/s | head MMAC/s | locked seconds |
|---|---:|---:|---:|---:|
| `video_quant_run1` | 574.394 | 97.306 | 96.919 | 343.4 |
| `video_cached_flag_run1` | 447.910 | 116.803 | 117.817 | 267.6 |
| `video_cached_sched_run1` | 441.771 | 119.674 | 120.737 | 264.6 |
| `video_direct_fusion_run1` | 636.118 | 117.163 | 117.869 | 379.8 |

The accepted schedule moves pointer work/next-scale fetch into VU result gaps and the high output store into the branch delay slot (SGI RSP Guide Rev1.0 pp. 39, 43); arithmetic and DMEM remain unchanged. The matching wide gate passes all vectors/CRCs. Inlining the identical DMA idle predicate is built but unmeasured; body throughput is still 119.674 MMAC/s, so the 120 body MMAC/s target and default promotion remain open.

Direct SwiGLU moves all FP32 preparation and reconstruction onto RSP while preserving the existing prepared contract bit-exactly. A root pre-upload review caught misaligned input BSS; corrected build4 links 09d0/0ad0 input buffers and rejects overlapping output. Target canaries cover 1024/2048/4096, exact FP32 output bits, tails and last-element NaN preservation. The complete changed-contract decoder now includes all bounded activation kernels and standalone Q24 quantization; exact CRC acceptance establishes its declared arithmetic, not a trained-quality gain or a speedup. RDRAM FP32 staging between separate RSP phases remains, so further dataflow fusion/performance work is explicit.

Root arithmetic gates: 560 quantization stress cases plus 1,000,000 independent quotient pairs; 1,026,398 reconstruction cases against native FP32 casts. Five trained CPU fixture next-token IDs equal the original baseline. The focused suite of 52 tests passes. Native Luna audits and root adjudications are preserved; no active worker edits remain. Shared dirty changes and other agents' mainline commits were retained.

`video_quant_run1` ROM SHA `e052329e882180aeb171f9c75a0411a4c6e3b8d4fa419def970e66e216510e52`; SRAM SHA `d0513922b52b67b8447a0ccfbedc4d63f6194def641995ce9413de3e59cd0b1c`.

`video_cached_flag_run1` ROM SHA `66462afc157712f7578a0501de0ad0d6f36d951fc1b4bb19e6d5a5c887e91d08`; SRAM SHA `0407f0520e4adcf7743aad1cf483e5bef06df682d2621156da34940840108391`.

`video_cached_sched_run1` ROM SHA `bd646997e8aeb9f28aae8e7da1c5a5bfcd76b1af6229f9eb089d95da54013aca`; SRAM SHA `a093b9a1ae7acc9e80ff5e771b62d5a80966c83e7aa66f253bfa7528eac91797`.

`video_direct_fusion_run1` ROM SHA `2e04ae7718c3318149fccd23ae3385477ebab851172bb7ba14c5dd660a717880`; SRAM SHA `146d0516bd9036fd000613bf56d77ba8a41da90b3482804ab5f97b73ba17f658`.

## Development log — 2026-10-16T16:13:07Z

Resumed from the live cursor after checking main-only policy and ownership. The first inline-wait attempt stopped before upload because the console was off; the owner powered it on. Automatic AUX then worked, with no manual Reset required. `video_cached_wait_run2` passes at **439.814810 ms/token**, **120.661903 body / 121.865833 head MMAC/s**. The matching wide physical gate passes including 4096-column down projection. Both sessions completed with final DONE, strict verification and successful AUX reboot, at 263.94 and 35.93 seconds. ROM SHA `ebea3564ce12a9345410eae318186c7b5f79522361bd55a1d8b9fbac2df4b96f`; SRAM SHA `72771307f841c7aa2ad93db8870deb40f27af5d426b9c53fec95f2f7f1a3b2ba`.

Promoted that exact GEMV source to the durable library. Fresh library build text/data bytes equal the physical artifact: text 3664 B, SHA `0dcbf284f75a9a034f32c7a41e9a8deb4e66814253c55e758dbc716d8b206218`; data 3968 B, SHA `2bd408a772d77b155c80f9bc0970261303304adeca647a0dfe694e4883553a06`. All six portable library test groups pass. The timing result is a five-prompt full-128 decode measurement on this console with existing nominal Count conversion; no population-wide or trained-quality gain is implied.

Integer-staged fusion is native/host ready and in physical validation. No repeated streaming architecture run, GPU/queue change or additional checkout. SOL5 remains incomplete until fusion and the final audit pass.

## Development log — 2026-10-16T16:21:52Z

Implemented optional `--fused-swiglu-quant`: signed **int32** normalized 24-magnitude-bit significands plus int8 unbiased exponents flow between two RSP overlays; no FP32 activation vector crosses RDRAM, and both phases share one CPU fence. The patched down GEMV consumes emitted codes directly. The CPU materializes only scalar scale metadata. Normalization uses the accepted direct-output RNE/carry path once per element; consumer bit packing retains every significand bit. For nonzero full-product mantissas, raw power >=-73 and magnitude <=2^28 imply a normal binary32 result and normalized exponent within [-73,22]; zero is canonical. Integer staging remains5 bytes/value and increases staging traffic25% versus FP32, so this is dataflow fusion, not an assumed bandwidth saving.

Luna audit: `fusion_bfp_luna_audit_20261016.md`, completed native xhigh. Root adopted producer normalization, a nonzero status sentinel and exact intermediate-bit canaries. Its source line/old single-size-loop findings refer to the earlier concurrent prototype: final canaries cover1024/2048/4096, and each normalized record is checked against native FP32 reconstruction. Consumer rejects producer failure before act/sum writes; last-element NaN preserves codes/sums/scalar scale. The native linker enforces separate4-KiB IMEM/DMEM limits; producer text/data+BSS2928/3052 B, consumer2448/1424 B. Primary sources: pinned libdragon `rsp_dma.inc:42-94`, `rsp_queue.inc:536-563`, `rsp.ld:9-27`; SGI RSP Guide printed pp.96-97. No private source payload was copied into Git.

Provisional physical run1 passes its initial complete decoder gate at638.685798 ms/token; final run2 is active with stronger intermediate-bit/profile evidence. This is not a speedup over439.814810 ms/token default. Final host fixtures preserve all five prior changed-contract CRCs and baseline next-token IDs; empirical0.6% gates are unchanged (max norm0.3453%, softmax0.2155%, SwiGLU0.1221%, quant0.00745% on these fixtures).43 verifier/cache/product tests pass. Original three candidate captures, completed streaming result and new GEMV captures reverify under current strict code in `completion_reverify_20261016T161657Z.json`. Await final capture before completion.

## Completion audit — 2026-10-16T16:30:47Z

Final `video_bfp_fusion_run2` passes the current strict verifier with final DONE, all five full-128 token/full-logit CRCs, intermediate significand/exponent reconstruction, every emitted code/group sum/scale, tails and last-element invalid preservation. MEASURED-PHYS:638.806562 ms/token (1.565419 tok/s),121.082495 body/121.769100 head MMAC/s,6,897,040 B high-water;379.609-second exclusive session. ROM SHA `f4bb7649d1bea981fed6ea473d1321bc50327293e7c925a5d7c23fda2a6a9c40`; SRAM SHA `37224e4c9d8560885885136efdaf39cacfb0668baef3c7825208f32a6e68624b`. AUX reboot succeeded and lock/serial state is free.

| Required outcome | Authoritative evidence inspected | Result |
|---|---|---|
| Resume live state, canonical main, preserve concurrent work | Main-only guards; scoped commits40a786b/afdf022; current Git/index; subsequent Lane M commits retained | Complete |
| Reciprocal softmax, combined GEMV, vector norm candidates | `video_soft_recip_run1`, `video_scale_dma_split_run1`, `video_norm_vector_run1`: raw SRAM/ROM/oracle strict revalidation | Complete |
| GEMV/head >=120 MMAC/s and wide shapes | `video_cached_wait_run2`120.662/121.866; every prompt body120.555–120.698; wide bank/output CRCs through4096 columns | Complete |
| Durable default promotion | Identical native text/data in `promoted_wait_parity_20261016.json`; six portable host groups | Complete |
| RSP activation fusion with preserved precision/guards | Final build4/run2; integer int32 significand + int8 exponent, one fence, direct down GEMV; unchanged exact CPU CRCs and empirical0.6% gates; seven committed source bindings | Complete |
| Focused verification and source limits |43 verifier/cache/product tests; native4-KiB linker bounds; six target cases plus late invalid; private Luna audit/root adjudication | Complete |
| Reuse streaming architecture evidence | `video_stream_run3` strictly reverified; synthetic FFN/KV/no-head limits retained | Complete |
| Exclusive <=20-minute visible physical sessions, final capture, teardown | Receipts/passive USB DONE/SRAMs and native Moshi transcripts; revalidation checks all7 sessions; successful AUX teardown, missing final PID, free flock/serial | Complete |
| Report/coordinator handoff and scoped changes | This report/current cursor and principal cursor; completion marker references implementation commit | Complete |

All seven captures were freshly reverified using current code; exact artifact pointers and verifier SHA are in `completion_reverify_20261016T162758Z.json`. The new result completes the requested dataflow and throughput work. The optional all-RSP bounded activation candidate is slower overall than the exact default; no default activation promotion, general trained-quality result or full streamed-head decoder claim follows. Count-to-ms uses the retained nominal46875000 Hz profile and claims remain bounded to this console/setup. No SOL5-required work remains.

SOL5_DONE 2026-10-16T16:30:47Z afdf02259cca07b8a1037ab36bc22f8d6abbaf9e
