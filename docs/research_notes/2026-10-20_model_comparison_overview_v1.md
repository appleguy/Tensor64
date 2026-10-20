# Model comparison overview v1: deep research R2 + senior panels W4 / W6 (2026-10-20 10:2x PDT, t64-codesign)

Owner ask 09:58 10-20: "Check Google Docs for the last Gemini deep research report. Then give me an overview on how all of the
deep research reports compared, as well as the senior audits if you ran Argon, etc".

## 1. Deep research round R2 (4 topics x 4 engines), blind graded

Gemini engram report: Drive doc "N64 LM Engram And Tokenizer" (1xowp9j7..., 09:56 PDT) -> `research_r2_20261019/manual_gemini_engram.md`
(verbatim, af7d880). Engram was regraded 4-way by a fresh off-panel Opus grader (pack `Tensor64-Private/working/research_r2/blind_v2/engram`,
source-header comments stripped for better blinding, seed 202610201; raw `grades/engram_v2_{grades,factcheck}.jsonl`,
key `grades/labels_v2_unblinded.json`). Other topics: `grades_blind_v1.md` (799f8be).

Sum of the four axis means (correct / depth / fit / action, max 20); fact-checks HELD / WRONG / UNVERIFIABLE.

| Topic | Claude Sonnet DR | Codex Luna xhigh | GPT-6 Sol DR (manual web) | Gemini Argon DR (manual web) |
|---|---|---|---|---|
| KD | **19.2** 6/0/0 | 16.0 6/1/0 | 14.7 6/0/0 | 11.0 3/6/0 |
| Eval / benchmark | **19.2** 11/0/0 | 15.4 8/2/0 | 16.6 9/0/0 | 14.0 5/7/1 |
| Engram + tokenizer, v1 (3-way) | **19.8** 4/1/0 | 16.0 5/0/0 | 14.8 5/0/0 | - |
| Engram + tokenizer, v2 (4-way regrade) | **19.75** 5/0/0 | 17.0 5/0/0 | 15.5 5/0/0 | 13.0 3/2/0 |
| Teacher transfer | **19.2** 6/1/0 | 15.8 6/0/1 | 16.2 6/1/0 | 13.0 5/2/0 |
| Fact-checks, all (engram v2) | 28/1/0 | 25/3/1 | 26/1/0 | 16/17/1 |

- Retest: the v2 grader reproduced the v1 order (Sonnet > Luna > Sol) within +-1.0 on every report. The engram ranking held across two grader instances.
- Gemini engram WRONG items: Qwen3.5 vocabulary given as 151,936 (config: 248,320; our Stage 0 receipt has 248,320), which
  invalidates its native-teacher head cost; the 5.7x convergence credited to over-decoding / MTP is the over-encoding result.
- Gemini is last on all 4 topics and holds more WRONG than HELD checks overall (17 vs 16). Sol vs Gemini (unblinded, my earlier
  spot-check, `manual_service_comparison_v1.md`): Sol better on KD 4.2/3.4, eval 4.2/3.8, teacher 4.6/3.4.
- Caveats unchanged (`grades_blind_v1.md`): Opus graders (Claude-family bias possible; fact-checks less exposed); agent runs had
  repo + tools, web runs had the web brief only (fit/depth not comparable); Sonnet DR cost $48.75 list incl. the 429 resume.

## 2. Senior panel W4 (capacity review, 10-19): Fable 5.1 xhigh, Sol 6.1 xhigh, GLM-5.3 Full, GLM-5.3 Flash

- Interim, Fable vs Sol against measured evidence (`2026-10-19_w4_fable_vs_sol_interim_grading_v1.md`): both rank Engram/lookup
  1st and streamed cores 2nd (matches the SD data); Fable more decisive and proposed the cheaper decisive test (no-training
  re-score for L255 vs L257); Sol more independent on its own ms predictions (Q7); both over-predicted per-row INT4 gains
  (measured: none); Fable right that INT2 is slower than INT4. Neither clearly better.
- GLM Full (Mac, 1,485 words, run r3 complete 23:28) and GLM Flash (WRX80 3090, 1,530 words, 22:42) answered; **not graded yet**.
- W4 Q2 numeric predictions are still waiting on GPU proxies. W5D (T64 Lead, 10-20) located the MoE fault in the look-ahead
  routing pass (arms without it land within 0.03-0.09 NLL of dense), so the W4 MoE answers get re-scored after the MoE re-run.

## 3. Senior panel W6 (CPU+RSP overlap, frozen e263923): Argon High, Opus Max done; GLM Full/Flash not yet run

Answers anonymized (`w6_round_20261020/answers/`, key private). Unblinded first read by t64-codesign, NOT a grade: Q5 is scored
by the W7 console runs (ROMs A/B built 08:51, review pending) and the blind grade follows.

| | Argon High | Opus Max |
|---|---|---|
| Cost | 6.5 min; 16.8k in / 32.5k out (25.3k thinking); agy subscription | 42 min; $6.37 list; 262k out (257.6k thinking); Claude subscription |
| Q1 top 3 | Engram, streamed cores, CPU+RSP stage overlap | Engram, streamed cores, RSP kernel redesign |
| Q1 drops | MoE, resident dense, spec decode, RSP redesign, INT2 | spec decode, MoE, CPU GEMV share, INT2 |
| Q3 CTRL with overlap (from ~435 ms) | 357 [348, 368], floor ~295-300 | ~365 [350, 392], floor 296.5 |
| Q4 | PI busy: yes (except SD lookups, over-streaming); RDRAM busy: no | same, with a 16 KiB-chunk rule while lookups pend |
| Q5 P1 / P2 / P6 | 417 / 403.5 / 385.5 | 417 / 404 / 388 |
| Q5 P3 (CPU 1/32 GEMV share) | **480** (CPU share becomes the critical path) | **447** |
| Q5 P5 (IRQ-chained ring) | 468 | 464 |
| Q2 C3 ping-pong NLL | -0.075 | -0.042 (more conservative throughout) |
| Q6 | stream a 2nd 3-block group + 12x Engram at ~370-390 ms | 6 unique blocks on the 3-slot ring (~467 ms floor); says C3's 2x3 grouping needs a 4th RDRAM slot |
| Q7 missing probe | norm/reduction pipelining (P7, predicts -28.5 ms) | Engram SD reads under a saturated PI (predicts +10 ms) |

- Strong agreement on everything the console can check except P3 (33 ms apart), so W7 separates them mainly on P3 and P5.
- Seat issues: (1) Opus Max's first text block stopped at max_tokens and `result` held only the second half; recovered from the
  session transcript (lesson: read all text blocks). (2) Argon's answer ends "Needs you: nothing" and its input was 16.8k tokens
  for a ~3.1k prompt: the agy seat loaded the host's agent instructions, so it was not a clean no-context seat (report to
  z-agent Lead, T7). (3) GLM W6 r1 stopped "Queue Full run stopped" and r2 failed "Applied RAM ceiling differs from qualified
  profile", both 08:53; glm-lead owns the rerun.

## 4. What this suggests (n is small; not a routing rule yet)
- Deep research with repo access: Sonnet DR (high) gave the deepest, most actionable reports with Sol-level accuracy, at real
  Claude cost; Luna is accurate and shallower; Sol is the most accurate web-only engine; Gemini adds breadth but must be
  fact-checked line by line.
- Senior reviews: the frontier seats converge on the architecture direction (Engram on SD + streamed unique cores); they split
  on numeric predictions, which the W5 proxies (W4) and the W7 console runs (W6) will score.
