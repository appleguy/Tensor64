# Task: blind grading of the W6 senior-review answers, prose questions (2026-10-20 20:4x PDT)

From `t64-codesign`. You are an off-panel grader. Four anonymous panelists (ids C, F, G, H) answered the same frozen prompt.
Grade Q1, Q3, Q4, Q6 and Q7 (Q2 and Q5 are numeric and scored by a script elsewhere; skip them).

Read ONLY: `docs/research_notes/w6_round_20261020/prompt.txt`, `docs/research_notes/w6_round_20261020/answers/{C,F,G,H}.md`,
this file, and if you need detail `docs/research_notes/2026-10-20_w7_overlap_results_v1.md`. Do not open anything under
`/Volumes/NVM/Tensor64-Private/working/w6_round/`, `lead_prior_t64codesign.md`, the ledger or any cursor, and do not try to
identify which model wrote which answer. Panelists had no tools and only the prompt's facts; judge them on what they could know,
but score claims against the later evidence below.

## Evidence measured after the answers were frozen
MEASURED-PHYS (physical N64 + Expansion Pak + SC64; W7 ROMs, decode at context 128, median of sessions):
- CTRL (resident decoder) 429.6 ms/token. P1 head pipelining 423.7 (-5.9): key/val waits fell 16.9 -> 2.4 ms but 259 RSP waits
  instead of 91 ate most of the gain (per-command overhead). P2 FFN chunk pipelining 397.5 (-32.1). P6 = P1+P2 391.0 (-38.6,
  roughly additive).
- P3 CPU takes 1/32 of every body GEMV's rows: 646.8 (+217.3). Under RSP traffic the CPU INT4 GEMV ran at ~2.2 MMAC/s (3.6
  standalone; RSP ~120.7). The overlap itself worked (RSP GEMV wait 196.6 -> 53.8 ms) but the CPU tail became the critical path.
  ANALYTIC: the best CPU share is ~1.8% of rows and saves at most ~3.5 ms, less than the extra syncs cost.
- P5 interrupt-chained PI ring: 469.97 vs polled ring 492.76 (-22.8 ms, 4.6%). The first build failed 1 session in 8 (a
  time-of-check/time-of-use race between the PI interrupt and the wait loop); fixed build 24/24 bit-exact.
- P4 contention (synthetic): every engine keeps >= 91.8% of its standalone rate when CPU memory loop, RSP GEMV and PI DMA run
  together (R|Cm 96.7, R|P 99.6, R|Cm+P 96.8, Cm|R 93.8, Cm|R+P 91.8, P|R+Cm 97.7). RDRAM bandwidth is not the binding
  constraint at these loads; RSP per-command overhead and CPU compute rate are.
- Streamed core: 3 groups x 2 layers x 2 loops with a 3-slot ring and cache maintenance only over CPU-read ranges: 492.4 ms;
  the same with per-transfer whole-buffer cache ops and depth-1 prefetch: 869.7 ms (cache maintenance ~79 ms/token).
- SD: 8 random 512 B reads per token +7.1 ms alone, +9.7 ms under streaming; SD reads and PI DMAs serialize.
MEASURED-GPU (cloud 4090, 650M tokens public FineWeb-Edu, frozen 8K tokenizer, INT4-QAT val loss, lower is better; noise
floor 0.0074): C3 ping-pong streamed core groups -0.0888 (gap grows with training); C1 Engram 12x lookup tables -0.0408;
C4 FFN 1344 -0.0166; C2 MoE 32 experts x 512 top-1 +0.0558 (no lift; router near-uniform). N64 cost: C1 +9.7 ms, C4 +65.1 ms
(MEASURED-PHYS), C3 ~+60-130 ms depending on schedule.
MEASURED-GPU 2.8B tokens: C5 vs L255 val NLL -0.011, MC600 acc_norm -0.038.

## Rubric (per answer x question, integers 0-5)
- `correctness`: key claims vs the evidence (contradicted claims cost most; unknowable-at-the-time is not an error).
- `grounding`: uses the prompt's facts; no invented numbers, sources or hardware facts (list any invented ones).
- `actionability`: specific, buildable, quantitative; would change what we build next.
- `calibration`: uncertainty stated where it matters; bounds that held.
- `compliance`: word caps and format.
`total` = sum. For each row list 2-5 `claims_checked` items {claim (verbatim or close paraphrase), verdict CONFIRMED /
CONTRADICTED / UNTESTED, evidence}. Q7 (missing probe): grade value and plausibility; correctness mostly UNTESTED.

## Output
Write `docs/research_notes/w6_round_20261020/grades_prose_v1.jsonl` (one JSON object per answer x question: answer_id, question,
the five scores, total, claims_checked, note) and `docs/research_notes/w6_round_20261020/grades_prose_v1.md`: a per-question
table, a per-answer total, an overall ranking with one reason each, and the 3 most useful ideas across all answers that the
evidence has not yet tested. Commit with `git commit -m "..." -- <those two paths>` after `bash scripts/check_upstream_main_only.sh`
(shared checkout: never `git add -A`); push to main. Final message: commit sha + the ranking.
