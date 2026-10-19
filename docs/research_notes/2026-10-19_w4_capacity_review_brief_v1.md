# W4 senior capacity review brief v1 (2026-10-19; FROZEN, see sha256 in the ledger)

Owner-authorized reviewers (selector 15:3x 10-19): GLM-5.3 Full on the Mac (slot tentatively 7:30-11:00 PM PDT via GLM-Mac Lead),
Codex Sol 6.1 xhigh (`gpt-6.1-sol`, web), ONE scoped Cloud Fable 5 run (paid; one run only; cost recorded in the ledger).
Owner selector ~16:25 (relayed by the T64 Lead): "Add Flash to review (Recommended)": GLM-5.3 Flash is the 4th reviewer (local, no paid
inference). All FOUR get the byte-identical text (same sha256), blind to each other. Grade per question in `ULTRA_DECISION_LEDGER.md` (pattern: 10-19 13:30 merge: points only it found / wrong claims / acted on);
the Flash-vs-Full graded comparison also goes to the z-agent Lead for `ops/fleet/model_fit.json`.
Pre-registered predictions (Q2, Q4, Q5c) are graded later against proxy runs and physical probes; reviewers never see results.

STATUS: frozen 2026-10-19 ~17:00 PDT. Only the System and User sections below are sent (extracted byte-identically into
`2026-10-19_w4_capacity_review_request_v1.json` and `2026-10-19_w4_capacity_review_prompt_v1.txt`).

## System

You are a senior ML-systems reviewer for a tiny-language-model project that runs on a real Nintendo 64. Be concrete and quantitative.
Label every number MEASURED (from the brief), DERIVED (your arithmetic from MEASURED numbers; one line) or HYPOTHESIS. Do not restate
the brief. English-only data policy is fixed (no code, math or non-English). Answer only the questions asked, in order, within the
word caps. Prefer rejecting an idea with a reason over listing many. Cite a paper only if you are confident of authors and year.

## User

### Fixed facts
Labels: MEASURED-PHYS = real N64 + SummerCart64 (SC64); MEASURED-GPU = training/eval on our GPUs; SIM = our calibrated simulator;
ANALYTIC = arithmetic.

**Hardware (NTSC N64, 8 MiB RDRAM, SC64 cart with 64 MiB SDRAM + 512 MB microSD).**
- Target 1.0-1.5 tok/s = 1000-667 ms/token. RDRAM safety rule 7,597,480 B (MEASURED-PHYS high-water rule).
- Closest physical decoder (SOL5, L30-shaped: d512, 3 blocks x 4 loops, FFN 1024, tied 8192x512 head, ctx 128): 439.8 ms/token,
  6,498,368 B RDRAM (MEASURED-PHYS). Stage split ms: RSP GEMV 211.8, head 34.4, attention key/value dots 13.3/10.9; CPU (VR4300):
  softmax 50.3, SwiGLU+residual 43.1, norm 21.8, act-quant 18.9, epilogue 16.8, attn-quant 8.1, RoPE 4.7, other 3.1. CPU and RSP
  run serially today (CPU waits during RSP calls): 270 ms RSP-call wall + 169 ms CPU stages (MEASURED-PHYS).
- RSP INT4 GEMV 120.7 MMAC/s = 24% of the 500 MMAC/s vector issue peak (MEASURED-PHYS); INT2 / per-row-scale INT4 / batch-k kernels
  are being measured now (frozen predictions not shown to you).
- PI cart bus 14.76 MB/s sustained at PWD=5 (MEASURED-PHYS). Streamed FFN banks overlapped with compute: 1.59 / 3.17 / 6.34 MB per
  token added 56.7 / 115.9 / 237.5 ms (MEASURED-PHYS); i.e. a streamed weight costs ~2.2x its pure RSP MAC time once CPU quant /
  epilogue / activation work is included.
- Engram v2 lookup (hashed 2-/3-gram tables, 4 heads x 64 dims, 8 lookups/token) end-to-end on N64: 8.07 ms/token with a compact
  table in cart SDRAM (MEASURED-PHYS). SD card: random 512 B read 793 us p50; 8 unbatched random reads/token add +6.5 ms
  (uncontended) / +7.6 ms (contended profile); an SD read issued during a PI DMA does not overlap it (serializes); bulk SD->SDRAM
  22.2 MB/s (all MEASURED-PHYS).
- SC64 SDRAM budget: 64 MiB minus 8 MiB code reserve = 56 MiB for model data (ANALYTIC). The INT4 Engram table is 35.65 MB at 1x
  rows, 53.5 MB at 1.5x (ANALYTIC), so 1.5x fills SDRAM; a 512 MB SD holds ~14x rows.

**Model and training (all MEASURED-GPU unless noted).**
- L255 (current best base): d512, 8 heads / 2 KV heads, 3 physical blocks looped 4x (12 passes), FFN 1024, tied head, vocab 8192,
  INT4 QAT, Engram 1.5x rows; 11.4M unique dense params (3 blocks 6.69M + embedding/head 4.19M + Engram projections 0.53M) +
  100.7M Engram table params; 2.8B tokens English (78% general, 6% simplewiki, 16% facts), WSD schedule. Fixed-set val NLL
  3.0917; MC600 acc_norm .308 (chance ~.25).
- Replicated deltas: Engram rows 1x -> 1.5x: -0.017 NLL (3 seeds; seed spread 0.006); 0.5x -> 1x: -0.018; WSD vs cosine -0.022.
  Factorized head rank 128 (to save RDRAM): +0.10 NLL (worse).
- L257 = L255 with FFN 2048 (16.1M unique dense): NLL -0.068, but MC600 acc_norm paired -0.030 [95% -0.060, +0.002]; after the
  same IF SFT: prompt-strict +.025 [+.002, +.048], MC600 +.003 [-.027, +.033], clean-EOS .957 (failed the .98 guard). As trained
  (tied head) it needs ~9.0-9.3 MB RDRAM: does NOT fit the N64 (SIM). L258 = L255 with 6 loops: result pending.
- MoE history (1.0B tokens, d512, 3 layers, no Engram, not compute-matched; val NLL): Engram + full tied head 3.170, Engram + rank-128 head 3.286; MoE 16 experts
  top-1 (expert 320 + shared 1024) at-layer route 3.422, previous-token route 3.434; dense 12.0M 8 loops 3.460.
- GPU: one RTX 4090 runs ~146k tok/s at L257 size (2.8B tokens ~5.3 h). Proxy ladder: screen at 50M (~6 min), rank at 200M (~23 min),
  confirm at 650M (~1.2 h); rank transfer from 200M/650M to 2.8B is unvalidated.

**Simulator.** Per-stage model recalibrated on SOL5 (in-sample -0.08%); one earlier held-out shape (FFN 1536 / 6 loops) scored
+2.9% time / +32 B RDRAM. Streamed-FFN term fitted to the three physical banks (leave-one-out within 1%). MoE, SD lookup, INT2 and
CPU+RSP overlap terms are extrapolations.

**Candidates (each changes ONE thing vs L255 at matched data; configs are trainer-ready unless noted).**
- C1 Engram rows 4x (142.6 MB) and 12x (~428 MB), tables on the SD card (8 random SD reads/token).
- C2 MoE on top of Engram, compute-matched: shared FFN 512 + top-1 of 8 (C2a) or 32 (C2b) experts x FFN 512, previous-token routing
  (prefetchable), experts chosen once per layer and reused across loops; experts streamed from SDRAM over PI.
- C3 Streamed "ping-pong" cores: 2 distinct 3-block groups x 2 loops (still 12 passes = compute-matched), both groups streamed over
  PI each token (2x unique core params).
- C4 FFN 1344: the widest FFN that keeps the tied head inside RDRAM.
- C5 L258 (6 loops: +50% compute, 0 new params).
- Not yet trainable: INT2 weights (kernel being measured), per-layer embeddings, per-loop low-rank deltas, SD prompt-time topic banks.

**W1 simulator screen of the candidates (all SIM: SOL5-calibrated stage model + streamed-FFN fit; no held-out physical run of
any candidate yet; Engram table on SD unless noted).**

| Model | Unique params dense / table / experts | ms/token [80%] | RDRAM MB (limit 7.60) | SC64 SDRAM MB (budget 58.7) | SD MB | PI MB/token | Binding |
|---|---|---|---|---|---|---|---|
| L255 as-is (table in SDRAM) | 11.4M / 100.7M / 0 | 447.5 [419, 477] | 6.78 | 59.5 (over) | 0 | 0.0005 | RSP GEMV |
| L255 recipe, table on SD | 11.4M / 100.7M / 0 | 455.1 [426, 484] | 6.50 | 6.1 | 53 | 0 | RSP GEMV |
| C1 Engram 4x / 12x on SD | 11.4M / 268M or 805M / 0 | 455.1 [426, 484] | 6.50 | 6.1 | 143 / 428 | 0 | RSP GEMV |
| C2a MoE 8x512 (+shared 512) | 9.1M / 100.7M / 18.9M | 535.4 [489, 582] | 7.76 (6.5 with 3 reused slots) | 14.8 | 53 | 1.25 | CPU stages |
| C2b MoE 32x512 (+shared 512) | 9.1M / 100.7M / 75.5M | 538.7 [492, 585] | as C2a | 44.9 | 53 | 1.25 | CPU stages |
| C3 ping-pong 2 groups x 2 loops | 18.1M / 100.7M / 0 | 526.9 [488, 566] | 6.82 (single core buffer) | 9.6 | 53 | 7.11 | RSP GEMV; 66 ms exposed PI wait |
| C4 FFN 1344 | 12.9M / 100.7M / 0 | 521.9 [484, 560] | 7.29 | 6.8 | 53 | 0 | RSP GEMV |
| C5 L258 (6 loops), table in SDRAM | 11.4M / 100.7M / 0 | 644.7 [598, 691] | 6.78 | 59.5 (over) | 0 | 0.0005 | RSP GEMV |
| L257 as trained (FFN 2048) | 16.1M / 100.7M / 0 | 661.3 [611, 712] | 9.32 (does not fit) | 62.0 | 0 | 0.0005 | RDRAM |

C2 RDRAM: holding the next token's experts as a second full set exceeds the limit by 0.16 MB; reusing each layer's slot after its last
use in the final loop (prefetch window ~100 ms vs ~28 ms per 0.42 MB expert) fits. A combined design (C1 table on SD + C2 experts in
SDRAM + C3 streamed cores) would share the PI bus: ~8.4 MB/token, i.e. PI-bound near ~570 ms (SIM arithmetic, not run).

### Questions (total cap 2,500 words)

Q1 (300 words). Rank the candidate families by expected product-quality gain (knowledge MC, free-form factual, instruction
following) per ms/token at 1.0 tok/s: (a) wider/deeper resident dense, (b) streamed unshared FFNs / streamed core groups,
(c) top-1/top-k MoE with streamed experts + shared expert, (d) lookup memories (Engram rows, per-layer embeddings), (e) INT2/ternary
weights, (f) CPU+RSP concurrent GEMV, (g) RSP kernel redesign, (h) multi-token verify / speculative decoding. Name your top 3 and the
ones to drop, each with one reason.

Q2 (pre-registration, table only). For each candidate C1-C5 vs L255 at matched data and 2.8B tokens: val NLL delta (point + 80%
interval) and MC600 acc_norm delta (point + 80% interval). Also: at which proxy budget (50M / 200M / 650M tokens) does the ranking of
C1-C5 first match the 2.8B ranking?

Q3 (250 words). L257 (FFN 1024 -> 2048) improved val NLL by 0.068 but MC600 acc_norm moved -0.030 [-0.060, +0.002]. What does this
imply for where extra capacity should go (dense FFN vs experts vs lookup memory vs depth), and what single experiment would
discriminate the explanations?

Q4 (pre-registration + 250 words). The INT4 GEMV runs at 120.7 MMAC/s (24% of the 500 M MAC/s vector-issue peak). Predict the
best achievable sustained INT4-weight MAC rate (point + 80% interval) for: per-row-scale symmetric INT4; batch-4 GEMM (4 activation
columns per weight unpack); INT2. Which hardware lever moves the Pareto frontier most, and what does it require of training?

Q5 (300 words). Streaming and SDRAM: (a) routing source for streamed experts (token-ID hash, previous-token, early-layer, at-layer)
given that PI fetch must hide behind compute; (b) split of the ~56 MiB free SC64 SDRAM between Engram rows and experts;
(c) pre-registration: does top-1 MoE with a shared expert beat the equal-active-MAC dense control at 2.8B tokens (probability)?

Q6 (150 words). The 512 MB SD card (facts above). Which use, if any, is worth building: per-token lookup tables (as C1), prompt-time
staged expert/topic banks, or none? Give the main failure mode of your choice and a cheap test for it.

Q7 (200 words). Simulator: which two frozen-prediction physical experiments give the most decision value for choosing among C1-C5?

Q8 (200 words). What are we most likely missing (architecture, training recipe or data) for a 10-100M-parameter English assistant
under these limits? Give at most 3 items, each with a cheap test.
