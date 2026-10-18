# GLM Mac prompt queue v3 (2026-10-18, from ~16:30 PDT) - for the GLM-Mac Lead

Owner direction (~09:15 selectors, relayed; first relayed as 09:45, corrected): prioritise the Flash-vs-Full comparison and useful work; T64 Lead directs more
varied prompts; machine speed is incidental (no matched same-prompt-on-both-machines runs).

Budgets for every item: 32K context, completion <= 12,288 tokens, final answer <= 3,500 tokens, effort high, partial output
kept. Send the System block below plus ONE User block. Answers go to the T64 Lead for grading against the four criteria of
`2026-10-18_glm_bounded_prompts_v2.md` (labelled numbers, falsifiable decision with thresholds, no restating, word caps).

## Queue (priority order)

| # | Model | Prompt | Why |
|---|---|---|---|
| 1 | Mac **Full** | P1 in `2026-10-18_glm_bounded_prompts_v2.md` (bca62a9 text) | Second Flash-vs-Full pair; P1 now has experimental ground truth (P3 context below), so Full's reasoning can be graded objectively. Do NOT add the new results. |
| 2 | Mac **Flash** (qualifies the F_NOCACHE fix) | P3 below | New content; short, bounded. If Flash stalls the Mac, stop and fall back to Full for #2. |
| 3 | Mac **Full** | P4 below | Eval-design question where Full's depth matters most. |
| 4 | **Flash** (Mac or WRX) | P5 below | Data-design question; Flash answer is enough, Full only if Flash is graded not useful. |

WRX Full is running P2 (2026-10-18 morning); no Mac P2 run needed.

---

## System (all prompts)

You are a senior ML-systems reviewer. Be concrete and quantitative. Label every number MEASURED (from the brief), DERIVED
(your arithmetic from MEASURED numbers; show it in one line) or HYPOTHESIS. Do not restate the brief. Do not discuss code,
math, or non-English data use; that policy is fixed. Answer only the questions asked, in order, within the stated word caps.
Prefer rejecting an idea with a reason over listing many.

## P3 User - The final pretraining recipe after the Engram sweep

Context: Tensor64 Ultra is an English-only assistant for a real Nintendo 64 (8 MiB RDRAM, 64 MiB cart SDRAM). Backbone ~25M
params (d_model 512, four shared loops), plus a hashed n-gram Engram table (orders 2+3, 4 heads x 64, keyless, learned gate)
stored in cart SDRAM; INT4 QAT throughout. Cart budget allows INT4 tables up to ~1.53x rows.

MEASURED, val NLL (general English) on ONE fixed held-out set (1,024 sequences), all 1B tokens / seed 1996 unless noted:
- v3 INT4 1x rows (L240): 3.1766. Same config, seed 2027 (L252): 3.1709.
- INT4 1.5x rows (L241): 3.1575. Same, seed 2027 (L253): 3.1552 (paired with L252: -0.0157).
- INT8 1x (L220): 3.1718. INT8 0.5x (L242): 3.1894. INT4 2 heads x 128: 3.1783; 8 heads x 32: 3.1690.
- WSD schedule (10% linear cooldown to the same final LR) instead of cosine, INT4 1x (L249c): 3.1499.
- Knowledge-heavy mix (general 78 / simplewiki 6 / facts 16%), 1x: 1B tokens 3.1974 (facts NLL 0.677); 2.8B tokens 3.1275 (0.676).
- Fact upsampling x3 (facts 48% of tokens, same fact set), 1B: 3.2782 (facts NLL 0.760 - worse).
- Factual MC600 (chance 0.245, SE ~0.018) sits at .27-.30 for every arm; free-form win-rate .57-.64 (n=300) with no replicated
  difference between arms.
- Current best SFT base (L231) was trained for 3.5B tokens with a cosine schedule, before these results.

Q1 (<= 400 words). Treating 0.006 as the measured seed spread, which effects are you confident are additive (WSD + 1.5x rows +
more tokens)? Give the expected val NLL of a 1.5x-rows, WSD, knowledge-mix run at 3.5B tokens, with a range.
Q2 (<= 400 words). Specify the single final base run: tokens, mix, WSD cooldown fraction, rows, and what to checkpoint for SFT.
Name one cheaper 1B pilot that must pass first, with a numeric pass threshold.
Q3 (<= 300 words). Val NLL moved up to 0.15 across arms (0.05 among the non-negative ones) while MC600 stayed flat. Is MC600 the wrong factuality metric at 25M params,
or is factual recall capacity-bound regardless of NLL? Name one measurement that distinguishes the two.

## P4 User - An evaluation suite that can actually rank arms

Context (same model). Every decision so far has been single-run. MEASURED facts about the current evals:
- A training-time val NLL on 64 sequences, whose sample depended on the run seed, misread one replicate by 0.135 NLL; on a fixed
  1,024-sequence set the seed spread is 0.006 (one replicate pair). Rescoring a checkpoint takes ~13 s on one GPU.
- MC600 multiple-choice factual (chance 0.245, SE ~0.018): all arms within .27-.30.
- Free-form factual win-rate vs a reference answer (n=300, judged): one apparent +0.05 gain did not replicate on a second seed.
- IFEval-lite-120: prompt-strict .008-.075 across all SFT arms, instruction-strict .16-.24.
- Clean EOS rate and median answer tokens at 96-token cap; physical N64 ms/token.
Budget: eval compute is cheap (minutes per checkpoint); judged evals and new item writing are the expensive part.

Q1 (<= 400 words). For each metric, the minimum detectable difference at 80% power given the sizes above (DERIVED), and which
metrics can never rank arms at current sizes.
Q2 (<= 500 words). Design the replacement suite: item counts, paired vs unpaired designs, how many seeds per arm for a
pretraining decision vs an SFT decision, and a decision rule (one line per metric).
Q3 (<= 300 words). Which single metric should gate Ultra v1 release for "intelligence", and what value would you require?

## P5 User - Fact diversity instead of fact repetition

Context (same model). Repeating the same fact set 3x (facts 48% of tokens) made held-out fact NLL worse (0.677 -> 0.760) and
general NLL worse (3.197 -> 3.278), MEASURED. 2.8x more tokens of the 16%-facts mix left facts NLL flat (0.677 -> 0.676) while
general NLL improved 0.07. Engram-muted evaluation drops MC600 .290 -> .265 (the table holds some factual recall). Data must be
English prose, clean-licence, no code/math.

Q1 (<= 400 words). Why might fact NLL stay flat with 2.8x tokens? Rank three hypotheses and name the cheapest test for each.
Q2 (<= 400 words). Specify a "paraphrase bundle" data arm (facts per bundle, paraphrases per fact, share of tokens, how to keep
the held-out fact set disjoint) at a 1B-token budget, with a pass threshold on held-out fact NLL and MC600.
Q3 (<= 200 words). Should facts live in the Engram table (more rows) or the backbone (more exposure)? One falsifiable test.
