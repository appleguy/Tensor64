<!-- ChatGPT Web (GPT-6 High) output, copied UNMODIFIED 2026-10-27; PROPOSAL; its patch applies cleanly to HEAD experiments/teacher_transfer_v1 and its 50 tests pass in a scratch copy (t64-codesign), not applied to main. Full artifacts: AI_Agent_Runtime/state/zd/20261027-040717-7c38/artifacts/ -->

# Soft-label cache codec decision RESULT (2026-10-27)

**Status:** isolated implementation and 50-test CPU verification completed; **no leased Tensor64 worktree was available for repository integration**. No repository files, existing teacher writer, GPU, cloud, console or Private files were changed/read. Candidate files and an apply-ready patch are in this task artifact directory.

## Current writer (verified REPO)

`experiments/teacher_transfer_v1/kd_cache_v1.py:186-190` allocates top-i uint16, top-logp fp16, tail fp16 and valid uint8, all with the full (micro,B,S) allocation. Its per-allocated-position cost is **4k+3 B**: k32 **131 B**, k64 **259 B**, k128 **515 B** (ANALYTIC). `:112-136` projects the full teacher softmax, divides by projectable mass, and collects summary samples, but does not store a per-row M. `:205-217` saves temperature, projection hash and sampled M statistics in metadata. `soft_label_cache_audit.py:89-98` models a different fixed core record and must not be used as the old writer's actual byte count.

## Candidate wire format and scope

`soft_label_codec_v1.py`: (ANALYTIC) little-endian fixed valid-row record of `k*(index_width + probability_bytes) + 4B M + (4B conditional tail if bucket) + 1B validity + (12B per-row log quant header if log8/log4) + (4B T if per-row)`. Four-bit probability codes are two per byte. Each log quant header has float32 minimum, maximum and **log mass correction**; this corrects an observed synthetic 3-7 percentage-point sum drift without overwriting the true conditional tail. Stores only VALID row payloads, with **one bitmap bit per queried position** and per-reason drop counts in the shard manifest. This is a new candidate format, not a backward-compatible `.npy` writer change. Original teacher input IDs use exact uint32 context sidecars, while sparse projected target indices are student uint16. Map `.npy` SHA-256 is checked before use; temperature fixed at write and captured in manifest (optional per-row T). Required floor M>=0.001 is provisional. Decoder fails closed on malformed indices, hashes, nonfinite values and inconsistent closure (>0.002). No exact sparse re-tempering is supported.

The per-valid-row counts below **exclude** the bitmap amortization (~0.125 B/queried), context-ID sidecars, headers, checksums, transport and compression. All storage totals are **ANALYTIC decimal GB** for respectively 1B/5B/20B **VALID eligible positions**, not blanket model input tokens. Synthetic metrics are mean over **32 SYNTHETIC/TOY Zipf-like full-support 16K-class distributions**, 20261027 RNG seed. The public `fixtures/toy_mass_comparison_20261024.json` contributes a separate 3-class test, not actual teacher logits.

| Variant | B/valid | GB @ 1B | GB @ 5B | GB @ 20B | SYNTHETIC top-k mass | SYNTHETIC KL (k+1 buckets) | SYNTHETIC full-uniform-tail KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| k32_fp16_u16_bucket | 137 | 137 | 685 | 2,740 | 0.4644 | 1.3e-07 | 0.709605 |
| k32_log8_u16_bucket | 117 | 117 | 585 | 2,340 | 0.4644 | 2.96e-06 | 0.709607 |
| k32_log4_u16_bucket | 101 | 101 | 505 | 2,020 | 0.4644 | 0.00086247 | 0.710467 |
| k64_fp16_u16_bucket | 265 | 265 | 1,325 | 5,300 | 0.5272 | 1.7e-07 | 0.492457 |
| k64_log8_u16_bucket | 213 | 213 | 1,065 | 4,260 | 0.5272 | 4.46e-06 | 0.492461 |
| k64_log4_u16_bucket | 181 | 181 | 905 | 3,620 | 0.5272 | 0.00136164 | 0.493818 |
| k128_fp16_u16_bucket | 521 | 521 | 2,605 | 10,420 | 0.5861 | 2.1e-07 | 0.328209 |
| k128_log8_u16_bucket | 405 | 405 | 2,025 | 8,100 | 0.5861 | 8.37e-06 | 0.328217 |
| k128_log4_u16_bucket | 341 | 341 | 1,705 | 6,820 | 0.5861 | 0.00225604 | 0.330465 |
| k64_fp16_u32_bucket | 393 | 393 | 1,965 | 7,860 | 0.5272 | 1.7e-07 | 0.492457 |
| k64_fp16_u16_drop | 261 | 261 | 1,305 | 5,220 | 0.5272 | N/A (drop) | N/A (drop) |
| k64_log8_u16_bucket_T_row | 217 | 217 | 1,085 | 4,340 | 0.5272 | 4.46e-06 | 0.492461 |

**Interpretation:** KL on k+1 coarse bins compares quantized head plus the exact same aggregated tail; it isolates the codec precision. Full-uniform-tail KL invents an arbitrary uniform distribution over omitted classes and is **not** the correct residual-bucket KD loss. Forward KL from the full teacher to a hard-truncated, zero-tail target is infinite whenever omitted teacher mass is positive. Top-1 agreement was 100% on synthetic data because top-1 is explicitly retained by construction, **not an independent quality signal**. Retained mass here is particularly poor (SYNTHETIC mean 0.4644 / 0.5272 / 0.5861 for k32/64/128). It is **not** a Lightning tail measurement.

## Quota budget and decision

**ANALYTIC** at a full 1 TB (1,000 decimal GB), ignoring per-shard/context overhead: k64 fp16 holds at most **3.77B valid positions**, k64 log8 **4.69B**, k64 log4 **5.52B**; k32 log8 **8.55B**. At **5B valid positions** k64/log8 is **1,065 GB**, just over a 1 TB host cap, and k64/log4 is **905 GB**, leaving 95 GB before overhead and staging. At **20B valid positions** even k32/log4 needs **2,020 GB**. At the **85.52% HOST-MEASURED** alignment rate on the independent 64-document panel, a 1B *queried* position pool would have **~0.8552B** potential valid rows before any low-M drops, plus 0.125 GB bitmap (ANALYTIC conditional scenario). The production valid fraction and per-domain drops remain UNKNOWN; do not equate all tokens with eligible rows.

**Recommendation (HYPOTHESIS pending empirical validation):** pilot k32/64/128 **fp16 + residual bucket + fp32 conditional tail + fp32 projectable M + uint16 student IDs + frozen T=1 in manifest**. Use k64/log8 with per-row mass correction as the **first compression challenger**: **213 B/valid (ANALYTIC), 19.6% below 265-B k64/fp16**, at very small coarse-bucket quantization KL on synthetic data (~4.46e-6). Defer k64/log4 (181 B/valid, but ~1.36e-3 synthetic coarse KL and more tail sensitivity), and never default to a tail-dropping or renamed student/teacher ID format to save a few bytes. Do not freeze k32 or k64 on synthetic means. First obtain actual full-softmax, canonically conditioned Lightning P1 rows, stratified by corpus domain, alignment and entropy, then measure k32/64/128 tail mass lower percentiles, M p01/p05/p50, worst quant KL and *matched student gradient/held-out BPB*, with paired seeds and uncertainty by document. Require separate reader/writer parity, shard/manifest integrity, actual end-to-end IO and disk-watermark gating before integration.

## Verification, evidence and limitations

**CPU-TESTED:** `python -m pytest -q test_soft_label_codec_v1.py`: **50 passed in 0.17 s**, with format/width/k parameter cases, integer losslessness, bounded log-probability error, residual presence, temperature pinning, corrupt tail/correction rejection, NaNs, duplicate/out-of-bounds IDs, mask stream, P1 scatter, source-ID sidecar, SHA-256 map check, low-M/unaligned drops, public toy fixture. `soft_label_codec_fidelity_v1.py` generated `soft_label_codec_fidelity_RESULT.json` on 12 settings. Full project suite **not run**; none of the isolated changes have been applied to trainer/cache writer.

**UNKNOWN:** actual Lightning teacher projectable mass and tails, representativeness of synthetic generator, reader/trainer integration, exact metadata/CRC/staging costs, compression ratio, decoding throughput, end-to-end student gradients/quality, future disk headroom. The candidate needs t64-codesign review and authorized integration by its Lead.

**STATUS: CONTINUE**
