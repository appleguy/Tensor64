# Principal architecture assessment and long dense queue (2026-10-13)

Labels: **MEAS-PHYS** physical N64 measurement; **MEAS-TRAIN** reproducible WRX80 training/eval; **ANALYTIC** calculation; **HYP** unvalidated hypothesis.

## Owner directives folded in
- Foundation model is English/facts/reasoning only: no code, no authored persona data.
- Hot KV target is now **128 tokens** (reduced from 256); longer context goes through external memory.
- WRX80 RTX 4090 must stay busy with properly sized (≥0.5–1B token) gated experiments; 48-step canaries are machinery checks only.
- CPU training only where it adds throughput.
- **Planning PI rate is 13.99 MB/s** (owner: achieved on real hardware with aggressive PI timing); 11.98 MB/s is the latest accepted G3 ROM rate. Budgets at 13.99: 14.0 MB/token @1.0 tok/s, 9.3 MB @1.5, 7.0 MB @2.0. Reproduce the 13.99 configuration in the production decoder path.
- **Be aggressive on memory targets**: prefer squeezing via extra quantization (INT3 / mixed per-layer precision, quantized KV) over shrinking the model; validate quality cost with QAT + export parity.

## Verified facts
- PI sustained 11.98 MB/s; RSP/PI concurrent/serial 0.894 only with `rspq_flush()` (MEAS-PHYS, trained-G3 ROM `bdc9e46a…`).
- G3 trained INT4 groups 8,454,144 B; high-water with one group + 256-token KV ≈7.78 MB, ≈0.33 MB headroom (MEAS-PHYS partial; not a full decoder).
- G11 trains at ~111–124k tok/s on the 4090 (bf16, no compile, 8k tok/step underfills GPU at 2.5 GB) (MEAS-TRAIN, run `overnight_streamed_group_sections_20261012_v4`).
- 48-step canaries (393K tokens, ≈0.03% of the 1.22B refined corpus) emit 79–86% repeated 3-grams; the historical 655M-token G11 emits fluent low-repetition English with wrong facts (MEAS-TRAIN).

## PI PWD=5 production result (2026-10-14) — supersedes the planning rate below
- **MEAS-PHYS, strict-verified:** trained-G3 ROM with PWD=5 (ROM `b3af7365…`) streams real trained groups at **14.76 MB/s** (median of 3; +23.3% vs PWD=7), RSP fully hidden (concurrent/serial 0.873), solo/concurrent output signatures equal, free heap 324,000 B. Evidence: `2026-10-14_trained_G3_PI_PWD5_physical_v1.md` + `_strict_v1.json`. **New planning rate 14.76 MB/s**: budgets 14.8 MB/token @1.0, 9.8 MB @1.5, 7.4 MB @2.0. G3 groups alone now 572 ms/token.
- Bus notes (`2026-10-14_n64_concurrent_bus_capabilities_v1.md`): PI per-DMA setup ≈1.9 µs → coalesce Engram/expert rows into ≥1–4 KB reads; PI∥SP-DMA and PI∥CPU ≈99% concurrent (MEAS-PHYS); CPU uncached reads stall SP DMA. SD→SDRAM background paging concurrent with PI is **unverified (HYP)**.

## PI 13.99 MB/s reproduction pathway
- 13.99 MB/s (MEAS-PHYS, isolated DMA benchmark 2026-10-11, SC64A9NQ69): PI DOM1 LAT=5 **PWD=5** PGS=15 RLS=1, 64 KiB DMA chunks (docs/transcripts/2026-10-11-hil-codesign/TRANSCRIPT.md ~L1913–1930).
- 11.98 MB/s trained-G3 ROM: LAT=5 **PWD=7** PGS=15 RLS=1. PWD 7→5 = 10→8 cycles/word, matches the 16% gap. No CRC/corruption incident recorded at PWD=5; the revert was conservatism.
- Reproduction: build-time PWD option (default 7) in the decoder ROM (`benchmarks/n64/t64_q1_decoder.c`), create-only PWD=5 variant of the trained-G3 ROM, run under the SC64 exclusive lock, strict SRAM verifier (CRC, ROM identity, INT4 correctness during PI). Any CRC/correctness failure rejects PWD=5. **Physical run awaiting owner approval.**

## Conclusions
1. **The dominant failure is undertraining, not architecture or tokenizer.** All recent architecture comparisons were made on effectively untrained models and carry no information about mature quality. 1B tokens costs ≈2.5 h on the 4090.
2. **G3 per-token bytes were understated.** The 8.45 MB figure excludes the tied 8192×512 head (2.11 MB INT4). It cannot also be resident at 0.33 MB headroom, so G3 needs ≈10.5 MB/token → ≈0.88 s PI-only (ANALYTIC at measured rate). A rank-128 factorized head is 0.56 MB.
3. **A fully resident core is feasible (ANALYTIC).** d512/FFN1024 layer ≈1.11 MB INT4; 3 physical layers ≈3.3 MB + 0.56 MB factorized head fits in place of the G3 group buffer, making PI ≈0 and the decoder compute-bound. (A worker estimate of 3.05 MB/layer at FFN1792 was a 2× arithmetic error; correct ≈1.70 MB.)
4. **The largest unmeasured quantity is RSP/CPU compute per token** (G3 ≈54M MAC/token ANALYTIC). Until measured, no tok/s claim is possible for any candidate.
5. CPU training on the 5955WX is ~100× slower than the 4090; use CPU for tokenizer/data studies and eval, not model training.

## Trainer defects found (train_t64cs.py / matched trainer)
- HIGH: `--v2-corpus-root` path lacked the 9-document locked-eval exclusion → leakage risk.
- HIGH: matched trainer hard-blocks any stage beyond canary48 at 8,192 tok/step.
- MED: forced persona eval per checkpoint; matched trainer applies weight decay to norms/embeddings; no checkpoint retention; GPU underfilled.

## Architecture frontier (ranked)
| # | Candidate | Streamed B/token | PI s/token | Status |
|---|---|---|---|---|
| 1 | G3/G11 dense, fully trained, factorized head | 8.4–10.2 MB | 0.75–0.90 | near-term; ≤~1 tok/s ceiling |
| 2 | Resident core 1×3 phys ×4 loops, d512, FFN1024, factorized head | ~0.6 MB | ~0.05 | N64-native; compute-bound; quality risk (HYP) |
| 3 | Resident attention + streamed FFN/experts from SC64 SDRAM, overlapped | 4–8 MB | 0.35–0.70 | highest upside; after 1–2 |
| 4 | MoE32 E128/E256 | — | — | hold until a trained dense baseline exists |
| 5 | Engram | — | — | deprioritized (prior causal ablation negative) |

## Long queue (owner-promoted 2026-10-13)
Refined corpus, exclusion-aware, 1.0B tokens each, 131,072 tok/step, seq 256, QAT final 25%, locked 48×128 eval after each.
- L10 G11 — undertraining go/no-go.
- L20 G3 — physically staged architecture.
- L30 resident core — quality cost of RDRAM residency.
- L40 12 unique layers — compute-matched no-recurrence control.
- L50 G11 one pass — half-compute control.

**Go criteria (48×128, real decoded text first):** ≥70% coherent English answers, mean repeated-3-gram <20%; factual correctness reviewed per item.

## Tokenizer study (MEAS-CPU, T:\z-scratch\t64q1\tokenizer_study_20261013)
Fresh byte-level BPE on 200 MB refined train text, measured on 20 MB val_general:
| V | bytes/tok | seq vs frozen8k | head INT4 MB full / rank-128 | chars in 128 hot-KV tokens |
|---|---|---|---|---|
| 4096 | 3.37 | 1.124 | 1.05 / 0.29 | 429 |
| 6144 | 3.64 | 1.042 | 1.57 / 0.43 | 463 |
| frozen 8192 | 3.79 | 1.000 | 2.10 / 0.56 | 483 |
| 12288 | 4.07 | 0.931 | 3.15 / 0.82 | 519 |
| 16384 | 4.23 | 0.896 | 4.19 / 1.08 | 539 |
**Decision: keep frozen 8K.** Smaller V costs sequence length and hot-KV context for little head saving; factorizing the head (2.10→0.56 MB) is the real lever. 12K + factorized head is the only re-tokenization worth revisiting (≈7% gain; needs full retrain).

## First 1B-token results (2026-10-14, MEAS-TRAIN; checkpoint SHAs re-verified)
| Job | Params | Val NLL gen / reas | tok/s | mean rep-3gram | 128-cap |
|---|---|---|---|---|---|
| canary48 refined | 24.7M | 7.26 / 7.17 | — | 0.83 | 1.00 |
| L10 G11 | 24.7M | **3.14** / 2.87 | 164k | 0.37 | 0.98 |
| L20 G3 | 21.0M | 3.18 / 2.91 | 152k | 0.40 | 0.88 |
| L30 resident core | 10.9M | 3.42 / 3.11 | 199k | 0.41 | 0.92 |
- **Generations first (principal read):** L10 writes grammatical English sentences ("We're thinking about how climate change is impacting our environment…"); all three continue text rather than answer, often echoing "Assistant: <question>". **0/9 sampled answers correct** for every model.
- **Verdict:** undertraining hypothesis CONFIRMED for fluency (NLL 7.3→3.1, prose replaces punctuation noise). Answering requires SFT; pretrain-only bases are not judgeable on the 48×128 QA set. Next: SFT v5 on L10 (queued next), then SFT on the resident-family winner.
- Data artifacts in outputs (`@bootgroup.net /etc/bin/…`, name-list loops) suggest residual code/path/boilerplate in the refined corpus → data audit in flight.
- Resident core costs +0.28 NLL at half the params; G3 vs G11 ≈ equal (+0.04). This raises the value of Engram / streamed-knowledge capacity for the resident family.

## SFT v5 on L10 + L35 (2026-10-14, MEAS-TRAIN; SHA verified)
- L90b SFT (2336 steps, 249M supervised tokens, 32.5 min): held-out assistant NLL 2.71→**1.91**; rep-3gram 0.157 (top-k) / 0.072 (rep-penalty 1.1). Assistant style learned. **Strict grade 0/48 correct**, 3 partial, 18 wrong, 27 off-topic ("The largest prime number … is 2^2 = 1"; Berlin Wall "a significant architectural achievement"). Extract: T:\z-scratch\t64q1\evals\L90b_extract_20261014.md.
- L35 resident INT3 (14.4M): val NLL **3.61** vs L30 INT4 10.9M 3.42 → INT3 QAT at 1B tokens costs >0.2 NLL despite +32% params. INT3 stays confined to streamed weights pending a better INT3 recipe.
- **Diagnosis:** knowledge not stored, not format. Knowledge storage needs ~10²–10³ exposures per fact in varied phrasings (Allen-Zhu & Li, Physics of LMs 3.x); one-pass web text gives elementary facts only a few exposures.
- **Decisions:** (1) teacher-distilled core-knowledge corpus (local Qwen on Mac Pro; ~10K vital topics, 15% topics held out; explanations + Q&A + paraphrases), trained multi-epoch mixed with web text; (2) 600-item likelihood-scored factual eval (discriminative when generation is weak) + 100 free-form; 48×128 stays the final gate; (3) knowledge capacity off-RDRAM (Engram, streamed layers) gains priority.

## Corpus audit (2026-10-14, MEAS-CPU; artifacts T:\z-scratch\t64q1\data_audit_20261014b\, spot-checked)
(An earlier Haiku audit claiming "0% code, production-ready" had no artifacts and is discarded.)
- 400 seeded windows: prose 84%, list/table 12%, code/markup 2%, paths/URLs/handles 1.3%, boilerplate 0.5%, garbled 0.5% (heuristic; 35/40 agree with a manual read, disagreements prose↔list only).
- 50M-token scan: braces 2.1%, LaTeX 1.7%, URLs 1.6%, paths 2.2%, @handles 0.7% of windows. Worst source **finemath0** (206.5M tokens): braces 20%, LaTeX 17%, line repeats 4%. Sources: dclm_edu 359M, fineweb 291M, finemath 207M, cosmopedia 206M, wikipedia 194M.
- "bootgroup" occurs **0** times in the corpus → the `@bootgroup.net` output is model hallucination (sub-word mashup), not data leakage. Corpus is mostly clean; not the cause of 0/9 answers.
- **Decision:** keep refined_v2 for all matched architecture runs (data contract). Build a separate **refined_v3 data arm** later: cap finemath and drop windows with URLs/paths/handles/LaTeX-heavy markup, plus teacher-distilled simple-English facts; test as one matched data comparison on the winning architecture.

## Sol red-team integration (2026-10-14, `2026-10-13_sol_red_team_and_compute_model_v1.md`)
- **MEAS-PHYS:** archived RSP INT4 dot fixtures imply **100–134 MMAC/s** incl. unpack/SP-DMA/dispatch, excl. trained scale application (CPU scale epilogue may cost comparable time — HYP).
- **ANALYTIC @13.99 MB/s:** G3 + full head 10.57 MB/token → 756 ms PI floor; G11 + full head 12.42 MB → 888 ms. With ~54M MAC/token at ≤134 MMAC/s (≥400 ms compute), streamed G3/G11 cap near ~1 tok/s even with good overlap.
- **HYP:** resident INT4/FFN1024 core + resident factorized head 364–783 ms/token (≈1.3–2.7 tok/s); mixed INT3 larger core 642–1407 ms. Only the resident family plausibly reaches 1.5 tok/s.
- Halving G3 KV (256→128) frees 128 KiB — not enough to make G3's full head resident.
- **Decisive next physical measurement:** one complete resident recurrent block (scales, attention, RMSNorm, RoPE, SwiGLU) timed on hardware. Requires owner approval for console use.
- Sol agrees: keep current queue; then head/precision ablations from checkpoints, teacher/data controls, bounded MoE/Engram.

## Next increments
1. SFT v5 on the best L-base; factorized-head ablation; staged QAT with INT4 export parity.
2. Measure RSP INT4 GEMV + attention compute per token on hardware (needs SC64 lock).
3. CPU tokenizer study: 4K/6K/8K/12K BPE compression on the refined corpus, with head-cost tradeoff.
4. Synthetic simple-English factual data from local Qwen on the Mac Pro while WRX80 trains (one large model per host).
