# SOL5 RSP pipeline and streamed knowledge FFN

## Summary

**Checkpointed at owner request; physical gate pending.** Gemini's SOL4 opt6 kernels remain the source-pinned baseline. The full-context probe, exact GEMV pipeline, QKV/gate-up batching, bounded fixed-point RSP softmax/norm-quant/RoPE, and streamed-FFN architecture probe now build. SwiGLU remains incomplete. Existing dirty Engram work is preserved. No new physical latency or overlap percentage is claimed.

**MEASURED-PHYS, existing SOL4 evidence:** opt5/opt6 total latency is 451.684/452.582 ms/token. Quant decreases 13.509 ms while fused norm increases 11.077 ms; unattributed time increases 3.130 ms. SOL5 fixes attribution for fused-call setup, scale handoff, step embeddings and the attention residual, without changing baseline arithmetic. This does not establish a real speedup.

**HOST-CHECK:** the fixed-point softmax initially failed on trained activations, exposing insufficient block-floating normalization. The corrected C/RSP implementation passes 2,306 coefficient fixtures plus 61,440 trained-decoder attention-head comparisons across five full-context prompts. Maximum local relative coefficient error is 0.217% against a 0.6% gate; all five next-token IDs match baseline. Its full logit vectors intentionally differ; the exact changed-contract CPU oracle is the hardware parity target. These are correctness fixtures, not language-quality evidence.

**ANALYTIC configuration:** the stream probe uses unshared widths 2048, 4096, and two distinct width-4096 banks: 1,585,152 / 3,170,304 / 6,340,608 bytes/token. It compares resident-only, serial and overlapped execution with full-vector CRC oracles. The tied head is omitted explicitly to make the prefetch layout fit; head-transfer contention remains unmeasured.

Both console attempts stopped before upload because the guest did not echo AUX. Locks were released and nothing was staged. Next: owner-present Reset during one locked upload/listener/capture session, then the amended full-context → GEMV/head → softmax → streamed-FFN measurements. No GPU, queue changes or Mac-model restart occurred.

## Current cursor

- Saved UTC: 2026-10-15T05:56:21Z; owner requested a durable checkpoint before further budget use. Lane H, canonical main. Guard passed at 05:56:38Z through native Moshi. Numerical baseline is `8e73370`; implementation commits are `d9c82f5`, `32b73a2`, `1132269` and `4e965e2`. At checkpoint these four were local above fetched `origin/main` `ac69bef`; recheck before integration.
- Ownership: only SOL5-specific source/scripts/tests and this note. Shared dirty Engram decoder/exporter/guard paths belong to another worker. No additional checkout or worktree exists.
- Host builds/checks are visible in Moshi. Raw immutable artifacts and failed-session receipts are under `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/`.
- `full128_run1` and `full128_run2` aborted before upload: SC64 command completion arrived, but AUX echo did not. Session durations were 4.49 / 4.56 seconds (HOST session accounting, not console timings). No physical job remains active. Operator availability for a manual Reset inside the next session is pending.
- The full-context oracle repeats each locked prompt prefix to context 128 and generates one token (ANALYTIC fixture shape). It uses the committed CPU core without timing changes. The probe explicitly polls AUX during prefill, decode and terminal idle.
- Exact pipeline candidate: accumulators retained across column groups, SP-DMA ping-pong buffers, packed-vector lookahead loads after last uses, and unsigned-low/signed-high scale products. Scalar arithmetic tests pass. A late review raised a VMUDN destination/clamping question affecting product extraction; resolve against primary ISA semantics before adopting the candidate. No target execution has established its parity. The final unused lookahead loads may contend with DMA; speedup remains HYPOTHESIS.
- Layer batching queues loop-0 Q/K/V and each gate/up pair before one fence; recurrent KV remains frozen from loop zero. It does not change the independent projection arithmetic. A separate canary checks batch output.
- Softmax, norm/quant and RoPE decoder variants pass host gates. RoPE is built but uncommitted; SwiGLU's full-width CPU variant passes its local gate but native integration fails to find its LUT include. The prepared-input SwiGLU path retains timed CPU conversion/reconstruction; full fusion is incomplete. All Luna workers are complete; no SC64/build job was active at checkpoint.
- Durable recovery packet: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/checkpoint_20261015T055621Z/CONTINUE.md`. It records exact next steps, caveats, Git ownership, evidence paths and console protocol. Beside it: verified `owned_sources.tar.gz`, source-SHA manifest, tracked WIP patch, four-commit patch and relevant visible-run logs. Restore only individually verified missing owned paths; never unpack over another agent's changes.
- Next: revalidate live state; resolve the SwiGLU include/product/guard/verifier gaps documented in the packet and rerun narrow tests. Then, when owner availability is confirmed, execute the full-context baseline followed by GEMV/head, softmax and streamed-FFN hardware measurements. Do not append `SOL5_DONE` or add physical table rows until strict physical evidence exists.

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

All entries below are **BUILD-ONLY**, not MEASURED-PHYS. Earlier numbered builds are superseded; preserve them as development evidence.

| Artifact | Numerical scope | ROM SHA256 |
|---|---|---|
| `full128_build9` | SOL4 exact baseline, corrected accounting | `5e51b0328589dd5b850c956f4a12c579babd789a4775af9e556f377551fe9936` |
| `pipeline_build10` | Exact GEMV pipeline | `0b5cf466936fe0f524ccb715c01d3b862f83c043e879968e1f2f375f25e0b75f` |
| `batch_build11` | Exact GEMV + QKV/gate-up batching | `29eb427fc3a6c80ecea77964577fc85afb3f8fbf930cb2b915615ebb5e29f899` |
| `softmax_build3` | Fixed softmax + GEMV, exact changed-contract oracle | `ea68361497f7a6589d37ba50ae6d0022627f1ab98e0f12d3e4f4ce8c35f597a5` |
| `norm_build2` | Fixed norm/quant + GEMV/batching, exact changed-contract oracle | `3ca4cfb0fd447ccfc5d50b6a94eb2085331ef0ae10f295dbb707e74a76e6a4ed` |
| `stream_build5` | Synthetic streamed FFN + trained resident core; no head | `c9cd10d4256f5ef35c7330db1ec34a36fc7d5d7ec55f644cf31279d1621dfd0d` |
| `rope_build3` | Fixed RoPE + GEMV/batching, exact changed-contract oracle | `01d30412433cd3536cc8ce1400788d54cc21f7b8ec8974836586694bbbe8bf24` |

The upload runner accepts both full-decoder and streamed-probe manifests and dispatches to strict offline verifier siblings. It holds the shared SC64 lock through upload, passive USB completion, SRAM capture and verification, with a session deadline below twenty minutes. It never polls SRAM during timed work. A nonresponsive guest aborts before upload unless an operator is present for manual Reset in that same session.

Once the owner confirms availability, launch the baseline with `scripts/run_sol5_pipeline_v1_physical.py --build <private-root>/full128_build9 --output <fresh-evidence-dir> --manual-reset-in-session` via the native Moshi-visible wrapper. **Only after `SOL5_LISTENER_READY` appears should the operator press Reset.** Do not upload now and capture in a later session. Subsequent AUX-responsive guests can use ordinary warm upload/capture.

## Physical results

Pending. Existing short-context SOL4 results are not full hot-KV measurements. No new cumulative physical row or `SOL5_DONE` marker has been written. Remaining deliverables: strict full-context timing/accounting replay; GEMV/head throughput measurements; RSP softmax measurement; streamed-FFN added latency, realized overlap and RDRAM high-water; any activation kernels still required after the amended priorities.

## Development checkpoint — 2026-10-15T05:56:21Z

**HOST-CHECK:** the new RoPE contract passed 9,600 trained calls across the full-context fixtures, with maximum local relative L1 0.0363% against the 0.6% gate and unchanged next-token IDs. Root fixed a big-endian status check and accepted the legitimate Q14 endpoint 16384. The strict gate also requires transactional rejection of a NaN in the last input. No physical parity or timing is established.

**INCOMPLETE:** prepared-input SwiGLU's original two-stage rounding failed a trained fixture at 4.72% local relative L1. Preserving the full product reduced the maximum over 7,680 host calls to 0.1306%, within the unchanged 0.6% gate. However, `swiglu_build2` failed native assembly because `sol5_swiglu_lut_rsp.inc` could not be found. There is no completed ROM for this variant. Its README, DMA tail-guard cache handling and strict-verifier contract still require updates; the recovery packet lists the exact changes.

A reviewer alleged both a broadcast-selector defect and a VMUDN destination-clamp defect. The installed libdragon `rsp.inc` explicitly maps computational `.e0` to raw selector 8 (broadcast lane zero), contradicting the selector allegation; do not replace it with an undefined `.e8` accessor. The VMUDN concern remains open and must be resolved before target adoption. These review findings are not physical failures.

## Primary source locators

ISA review: SGI *Ultra64 RSP Programmer’s Guide*, internal Rev. 1.0, scalar/vector pipeline rules and VMUDN/VMADH/VMULF descriptions; provenance in the corpus `RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`. Private source text is not copied into the repo. Native SDK references are `include/rsp_queue.inc` (overlay ABI/saved state), `include/rsp_dma.inc` (DMA wait modes), `include/dma.h` (`dma_read_async` alignment and completion), and `include/rspq.h` (idempotent init and syncpoints); SDK/archive hashes are recorded per build. Original physical evidence is opt5/opt6 `hw_run1/e2e_strict.json` under the private working root.
