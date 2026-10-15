# SOL5 RSP pipeline and streamed knowledge FFN

## Summary

**MEASURED-PHYS:** at full 128-token context, the exact GEMV pipeline reduces the source-pinned SOL4 decoder from **490.144 to 460.673 ms/token** (**2.040 to 2.171 tok/s**), passing every token and full-logit CRC. Body GEMV rises from **97.398 to 107.823 MMAC/s**; head throughput from **96.935 to 107.192 MMAC/s**. This is a real gain, below the requested throughput target. QKV/gate-up batching is slower overall at **464.075 ms/token** and remains optional.

The measured pipeline has been promoted into the durable library's RSP source; executable microcode bytes match the accepted physical artifact exactly. Portable library tests pass. The accounting review attributes fused-call setup, scale handoff, step embeddings and attention residual loops; baseline unattributed time is **0.624 ms/token** (MEASURED-PHYS).

**MEASURED-PHYS:** corrected norm/quant, RoPE and prepared-input SwiGLU pass startup canaries bit-exactly, including scale metadata, invalid-input preservation and guards. The complete changed-contract decoder passes at **740.227 ms/token**; exact reciprocal norm reduces this to **659.159 ms/token**, with norm falling from **133.511 to 52.265 ms/token**. Both remain slower than the accepted library. **HOST-CHECK:** exact split-scale GEMV and shared-reciprocal softmax are built, with **536,870,912** reciprocal arithmetic pairs checked; neither has physical timing yet. Full activation fusion remains incomplete: SwiGLU preparation/reconstruction and standalone quantization remain CPU work.

**MEASURED-PHYS:** the corrected visible control passes at **464.175 ms/token**, with status text and a one-second heartbeat. Fixed-point softmax passes its changed-contract oracle but regresses to **580.053 ms/token**: softmax takes **118.877 ms** and unrelated CPU quantization rises to **65.790 ms**. It stays experimental; that CPU regression is under investigation. An initial RSP command-length/argument ABI defect was fixed before this accepted run; the failed dump is preserved.

**MEASURED-PHYS:** the streamed probe now passes every bank CRC and full output-vector check at PWD=5. For **1,585,152 / 3,170,304 / 6,340,608 bytes/token**, added latency is **56.745 / 115.894 / 237.524 ms/token**, with **99.681 / 98.222 / 96.907%** realized overlap. RDRAM high-water is **7,597,480 bytes**. The synthetic unshared FFNs and synthetic full-context KV measure architecture feasibility; the head is omitted. Initial CRC failures were a corrected CPU-alias/physical-DMA-address bug, not PWD instability. No GPU, queue changes or Mac-model restart occurred.

## Current cursor

- Updated UTC: 2026-10-15T17:37Z. Lane H, canonical main. Own latest code commit `b3bc0e8` is pushed: exact final-DONE listener, norm divider fix and direct canary diagnostics. SwiGLU immediate fix and norm-reciprocal candidate are newer work. Guard passes natively; preserve shared dirty infrastructure. Use process-local safe.directory, no offline bypass/worktree/clone.
- Evidence root: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/`. Accepted decoder runs: `full128_run3`, `pipeline_run1`, `batch_run1`, `video_batch_run3`, `video_softmax_run2`. The last is exact only to its changed fixed-point oracle and slower; never promote it by default.
- Durable GEMV promotion is committed in `97f61e7`. Executable `.text` SHA256 `e59aec8780457afb9671c8a3a70c4a04b910a7297074337cb775bea2828e1ae7` matches the accepted physical pipeline. Batching and approximate activations remain optional probes. No measured throughput reaches the requested 120 MMAC/s yet.
- Softmax ABI correction is committed in `b2a94bd`: two arguments require an eight-byte command and a0/a1. `video_softmax_build3` / run2 is corrected; build2 and `video_combined_build1` have the bad ABI. Never upload those obsolete artifacts.
- `video_stream_run3` / build4 is accepted with all bank/output CRCs and the wide GEMV canary. Results appear in the streamed table. Runs1/2 retain the untimed KSEG1 alias defect and diagnostic evidence; do not confuse their rejected counters with accepted timing.
- Completed `video_combined_run5` / build8 and `video_norm_recip_run1` / build1: both accepted changed-contract bit-exact at 740.227 and 659.159 ms/token. All startup norm/RoPE/SwiGLU canaries pass. No manual Reset is needed; AUX teardown works. Active physical session: `video_scale_dma_wide_run1`, wrapper `20261015T173456Z-70395`, checking the strided scale DMA at 4096 columns before a full decoder test. Keep each lock through final DONE/capture/strict verification; no AUX/SRAM polling while timing. Run2 is a rejected partial capture: RUN was misrecognized as completion. Its diagnostic payload identifies an untimed norm failure; correction evidence preserves the original receipt.
- Shared recovery/session infrastructure is being edited by another agent. Preserve its dirty crash-recovery, sc64aux, Makefile, runner, guard and builder hunks. Our stream harness/runner also contain their hunks: stage only our changes. Stream builder snapshots recovery source and links it without editing that source. Use `--wait-lock 0` to respect nonblocking HIL exclusivity; upload/capture in one bounded session, never stage ROMs or read SRAM during timing.
- Failure fixes: cache-line invalidation (`f82edd9`); missing one-bit mask in norm restoring division (`b3bc0e8`, now all seven target canaries exact); signed SLTI literal 32768 in both SwiGLU normalization checks (materialize threshold in a register; now all three lengths exact). RoPE valid vectors and transactional NaN rejection also pass. Build8 SHA `f72200d7e5b908362abf2d844e83449488a84164cd9835f0bd870a1a78150dc7`. Runs1–4 are diagnostic failures, never accepted timing.
- Luna audit confirms static 16 KiB direct-mapped I-cache aliasing in the slow softmax build. Causality remains HYPOTHESIS. Recovery-enabled softmax control already relocates quantizer away from lrintf, so control/aligned builds both have disjoint indices; they cannot alone isolate the old conflict. `video_soft_layout_control_build1` is ready, not run. `video_soft_align_build1` is build-only; avoid redundant physical testing unless needed.
- New exact candidate `rsp_gemv_pipeline_split_scale.S`: split S into quotient/remainder at 512; VMUDL/VMADM/VMADN/VMADH leave floor(D*S/512) directly in ACC. Primary SGI recipe corroborates signedness. Host exhaustive low-word/boundary and all-scale gates pass; `video_split_scale_build1` SHA `75114da32f3bdd19f61981d8344020872797443b3806cbbebcac4426b1e7b3da`, native text 3,632 bytes. No physical run; original command0 remains unchanged.
- New exact `rsp_sol5_softmax_recip.S`: compute floor(2^31/d) once/head, vector multiply to provisional quotient, one exact residual correction and original half-up round. Same q8_bf_v1 CPU oracle. Exhaustive host proof covers every normalized denominator/numerator pair; evidence `reciprocal_arithmetic_v1/`. `video_soft_recip_build1` SHA `25460e2c06f7e598f882e1d57830ee4cb3755ebeb26b15206c906d5ed3774be9` passes host/native build. It is not run. Builder `--softmax-overlay` binds the source.
- Host gate wrapper `20261015T132454Z-78779` passed 38 checks plus the tracked exhaustive ratio test, then committed only four owned cache-wrapper/header files. Other-agent shared recovery/session edits remain dirty and preserved. Check current HEAD/index before staging anything.
- Next after the wide scale-DMA gate: matched video-on pipeline control (`video_pipeline_control_build1`) then exact GEMV (`video_split_scale_build2`) then reciprocal softmax (`video_soft_recip_build2`), each in a fresh bounded locked upload/capture. Rebuild manifests identify the failure-aware harness. Full activation fusion still has CPU preparation and standalone-quant gaps. Do not append SOL5_DONE prematurely.
- Luna's final static register/instruction audit found no concrete fault in the reciprocal candidate. Its result is not a physical gate. The exhaustive proof permits numerator greater than denominator, provided numerator is below 32768; do not narrow the contract to numerator ≤ denominator.
- Historical pause backup: `checkpoint_20261015T055621Z/CONTINUE.md`, 73-source archive plus patches/manifest. This cursor supersedes that snapshot. GPU/WRX80/GLM untouched.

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
