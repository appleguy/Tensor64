# ChatGPT Deep Research reports: coordinator synthesis (2026-10-17)

Inputs (owner-run ChatGPT DR, saved by owner): `2026-10-17_dr_tiny_instruction_following_chatgpt_v1.md` (IF),
`2026-10-17_dr_knowledge_capacity_chatgpt_v1.md` (KC), `2026-10-17_dr_hashed_ngram_memory_chatgpt_v1.md` (HN).
Spot-checked against main@a85a24b. Citations are DR's; individual paper numbers not re-verified here.

## Already in place (DR recommendation matches current code)
- HN "highest-value missing knob" (table LR 4-5x, zero WD): **already default** - `train_t64cs.py:260`
  `--engram-lr-mult 5.0`, engram group `weight_decay 0.0` (`:218`). An LR sweep {2,5,10} remains a cheap arm, not a fix.
- HN gate normalisation + near-no-op init: **already** - `engram_v2.py:7` gate = sigmoid(RMSNorm(h)·RMSNorm(W_K e)), `W_V` zero-init (`:148`).
- HN 2+3 orders, 4x64 heads, independent hashes, untied table: **already** the v2/v3 design.
- IF "128-token feasibility audit": **largely addressed** - IFEval-lite-120 selects 128-feasible prompts (`ifeval_lite_v1.py:6-8`,
  "at least N words" only N<=80). New gap found: 80 words ~ 100-110 student tokens > the c96 SFT cut, so some length prompts
  are infeasible *under our SFT prior*; count them.
- IF Wilson CIs: in progress (Luna T4). DR confirms 3-7% movements are noise (7/120 = 5.8%, CI 2.9-11.6%).

## Convergent new findings (>= 2 independent sources)
1. **Stop scaling rows; exposure is the bottleneck.** KC + HN + our own 4x-rows-at-1B result. HN predicts 1.5x (L241)
   is too big at 1B (35-40 MiB optimum at 1B, 44-50 MiB at 2.5-3B). L240-L242 scores test this directly.
2. **WSD with ~10% cooldown vs cosine for INT4 QAT:** KC (25M INT4: 1.0 -> 1.215 bits/param, +22%) + Luna gap-A v2
   (WSD-S vs cosine on L231). Not implemented in `train_t64cs.py`.
3. **Teach fewer facts more often, in several forms.** KC: 300-1,000 exposures per selected fact, 8-12 reusable surface
   forms incl. QA and inverse, order shuffling, capacity-aware head selection; a reserved `<|fact|>` domain token (junk 1:7
   penalty 20x -> 2x in Allen-Zhu Part 3.3). Not implemented.
4. **IF needs diversity + preference, not repetition.** IF: 40-60K unique verifier-checked constraint prompts generated from
   constraint *definitions* (IFBench verifiers Apache-2.0; never IFEval text), 1 epoch; then 1 DPO epoch on near-miss pairs
   (Falcon-90M +12.7/+16 IFEval). Matches our planned seq-KD + DPO, adds the generator and near-miss pair design.

## Diagnostics to run first (zero or near-zero training)
- D1 Engram-muted eval (IF + factual) on best checkpoint (IF report: local n-gram logits may fight global constraints).
- D2 FP16/INT8 output head vs INT4 head on the same checkpoint (KC: quantized-head rounding).
- D3 Count IFEval-lite prompts infeasible under <=96-token answers.

## Disagreements / rejected
- IF report: "reallocate the table budget to a 50-90M neural core". Physically bounded: dense weights not resident in
  RDRAM must stream over PI at 14.76 MB/s -> at 1.5 tok/s ~9.8 MB/token ~ 20M INT4 params/token on top of the resident core.
  A 50-90M *active* dense core cannot hit 1.0 tok/s. Larger neural capacity only via MoE/streamed experts (ties to the SD/
  streaming probes and GLM Full Q1). Keep as a branch, not the plan.
- HN "train FP master, post-quantize rows": we use STE fake-quant INT4 during training; worth one ablation, low priority.
- Sweep arms L243 (orders 2-4) and L248 (orders 2-4, 2x rows): all three reports predict negative at our token budgets;
  candidates to replace with exposure / `<|fact|>` / WSD arms.
