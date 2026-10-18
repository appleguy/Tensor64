# GLM bounded Tensor64 prompts v2 (2026-10-18) - for the WRX80 GLM owner's 4090 window

Run AFTER the 402c235 prompt (Flash, then Full). Priority order: P1 then P2. Same System block and budgets as
`2026-10-17_glm_full_bounded_prompt_v1.md`: completion <= 12,288 tokens total, final answer <= 3,000 tokens, effort high,
32K context, no source appendix, save partial output. Send System + the chosen User block only.

"Useful" means: (1) every number labelled MEASURED (from the brief) / DERIVED (one-line arithmetic) / HYPOTHESIS; (2) a concrete,
falsifiable decision with thresholds that the coordinator can act on next week; (3) no restating the brief; (4) stays within the
word caps. Graded by the coordinator against these four.

P1 data note: L246/L247 rows filled 2026-10-18 00:45 PDT. Note val NLL for L246/L247 is not directly comparable to the
general-mix arms (their training mix differs; the held-out general set is the same).

---

## System (both prompts)

You are a senior ML-systems reviewer. Be concrete and quantitative. Label every number MEASURED (from the brief), DERIVED
(your arithmetic from MEASURED numbers; show it in one line) or HYPOTHESIS. Do not restate the brief. Do not discuss code,
math, or non-English data use; that policy is fixed. Answer only the questions asked, in order, within the stated word caps.
Prefer rejecting an idea with a reason over listing many.

## P1 User - Engram v3 capacity sweep: what to deploy and what to train next

Context: Tensor64 Ultra is an English-only assistant for a real Nintendo 64 (8 MiB RDRAM, 64 MiB cart SDRAM). Backbone ~25M
params (d_model 512, four shared loops), plus a hashed n-gram Engram table (orders 2+3, multi-head, keyless, learned RMSNorm
gate, table LR 5x dense, weight decay 0) stored in cart SDRAM. Deployed today: INT8 Engram v2 at 433 ms/token on hardware.
Cart budget allows INT4 tables up to ~1.53x rows (~52 MiB). All arms below: same 1B-token clean-English pretraining, single
seed, INT4 QAT backbone; evals 1B checkpoints without SFT.

MEASURED (val_nll_general on a fixed held-out set; MC600 factual accuracy, chance 0.245, SE ~0.018; free-form factual
win-rate vs reference, n=300; IFEval-lite prompt-strict, n=120):

| arm | table | val NLL | MC600 | free-form | IFps |
|---|---|---|---|---|---|
| L220 | v2 INT8 1x (reference) | 3.1962 | .283 | .570 | - |
| L240 | v3 INT4 1x, 4 heads x 64 | 3.2103 | .283 | .590 | .025 |
| L241 | v3 INT4 1.5x rows | 3.1858 | .278 | .640 | .042 |
| L242 | v3 INT8 0.5x rows | 3.2132 | .277 | .620 | .075 |
| L244 | v3 INT4 1x, 2 heads x 128 | 3.2085 | .283 | .600 | .033 |
| L245 | v3 INT4 1x, 8 heads x 32 | 3.1905 | .275 | .597 | .042 |
| L246 | v3 INT4 1x, knowledge-heavy data mix (general 78% / simplewiki 6% / facts 16%) | 3.2298 (facts-set NLL 0.682) | .282 | .603 | .042 |
| L247 | v3 INT4 1x, knowledge mix, 2.8B tokens | 3.1612 (facts-set NLL 0.681) | .297 | .573 | .050 |

Also MEASURED: at 1B tokens an earlier 4x-rows arm did not help, while longer training on the 1x table did. The 2.8B-token
L247 is the only arm past 1B. Eval-time diagnostics on the best SFT model (L98b): zeroing the Engram branch drops MC600 .290 ->
.265 with IFEval unchanged (.075 -> .067); an FP16 output head instead of INT4 changes nothing measurable (MC .297, IFps .083).

Q1 (<= 500 words). Which differences above are likely real versus single-seed noise? Give your estimate of the run-to-run SE
of val NLL at this scale and which comparisons survive it. Is "1.5x rows" or "8 heads x 32" the better use of the INT4 budget,
and does INT4 cost quality relative to INT8 at matched rows?
Q2 (<= 400 words). Recommend the deployable table for the next model (rows, heads x dim, precision) and the ONE confirmatory
experiment (seeds, tokens) that would change your mind, with a numeric threshold.
Q3 (<= 300 words). Should table capacity scale with training tokens (rows per token exposure)? Give a rule of thumb from these
numbers and say what L247 must show to support it.

## P2 User - Instruction-following: design the first teacher-data arm

Context (same model as P1; SFT on the 3.5B-token base L231). Answers are capped at 96 tokens (128 when the user asks for
length); 128-token hot context.

MEASURED SFT results (IFEval-lite-120 prompt-strict / instruction-strict; MC600; clean EOS; median answer tokens):
- S1 c96, ~5M tokens: .058 / .214; MC .297; EOS 98%; median 58.
- Constraint SFT, 4,105 rows (~0.6M tokens): .033 / .219.
- S3 open SFT, 13.5M tokens, 1 and 2 epochs: .008 / .210 and .075 / .240.
- S4 relaxed-filter open SFT, 41.4M tokens (127K dialogues), 1 and 2 epochs: .033 / .172 and .042 / .168; MC .297 / .283;
  EOS 98-100%; median 69-76.
- Teacher pilots (50 prompts: 30 verifiable-constraint, 20 factual): Artemis-31B (Gemma-derived RP fine-tune, Q8 and IQ4_XS)
  29/30 constraint prompts, 20/20 factual, 0 refusals; ~94 tok/s aggregate on one 3090.
- Planned: a generator of 40-60K verifier-checked constraint prompts from constraint definitions (40/40/20 single/two/three
  constraints), teacher answers filtered by checkers, near-miss DPO pairs (rejected answer breaks exactly one constraint).
- Pre-registered prediction (GLM Full r1): a 50M-token KD arm reaches prompt-strict 22-30%; < 15% would rule out exposure.

Q1 (<= 400 words). The open-SFT scale-up (5M -> 41M tokens) did not move prompt-strict at all. What does that imply about
the cause, and how should it change the teacher arm (mix of constraint vs general data, answer length, number of epochs)?
Q2 (<= 500 words). Specify the first arm exactly: data mix by source and tokens, steps/epochs from the L231 base, whether DPO
is in the same arm or a follow-up, and the evaluation gate. Keep total teacher generation under 10M output tokens.
Q3 (<= 300 words). Revise or keep the 22-30% prediction for this arm, with a number, and name the result that would make you
recommend spending parameters on the backbone instead of more data.
