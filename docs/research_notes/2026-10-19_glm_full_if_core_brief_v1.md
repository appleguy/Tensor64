# GLM Full brief: IF lever + core-size pre-registration (2026-10-19 v1)

Run on GLM Full (Mac) during the Tape 4 write window (owner 2026-10-19 ~09:20 PDT: "make sure the Full run is put to good use").
Machine-readable request: `2026-10-19_glm_full_if_core_request_v1.json` (same text). Grade in ULTRA_DECISION_LEDGER.md.
Q3 is a pre-registration: grade it against L257/L258 when they finish, without showing GLM the results.

## System

You are a senior ML reviewer for a tiny-language-model project. Be concrete and quantitative. Label every number MEASURED (from
the brief), DERIVED (your arithmetic from MEASURED numbers; show it in one line) or HYPOTHESIS. Do not restate the brief. Do not
discuss code, math or non-English data; that policy is fixed. Answer only the questions asked, in order, within the word caps.
Prefer rejecting an idea with a reason over listing many. Cite a paper only if you are confident of its authors and year.

## User

### Fixed facts (MEASURED unless marked)

- Goal: the most capable English-only assistant that runs bit-exact on a real Nintendo 64 at >= 1.0 tok/s, 128-token KV.
- Model: 11.4M unique dense params = 3 physical transformer blocks (d_model 512, GQA 8/2, shared FFN hidden 1024; 6.69M) each
  applied 4x (12 effective layers) + tied 8192-vocab embedding/head (4.19M) + 0.53M other; INT4 QAT. Plus a hashed 2/3-gram
  "Engram" lookup table, 100.7M INT4 params (1.5x rows), cart-resident, with a learned gate. N64 simulator: 440 ms/token (2.27 tok/s).
- Seed spread of fixed-set val NLL: 0.006 (3 seed pairs). Adopt rule for a base change: better by > 0.018.
- Best base L255: 2.8B tokens, WSD schedule, val NLL 3.0917; MC600 .308 (chance .245); free-form factual .627.
- Measured knobs: WSD -0.022 at 2.8B; 1.5x table rows -0.017 (3 seeds); INT4 vs INT8 table +0.005 (noise); head geometry ~0;
  upsampling a small facts set 3x was worse on general and held-out fact NLL.
- Running now: L256 = L255 recipe at 10B tokens on a new 4.26B-unique general pool (2.2 epochs), ends tonight.
- Core-size tests running now, both = L255 exactly except one change: L257 shared FFN 1024 -> 2048 (~16.1M unique; N64 1.63 tok/s);
  L258 loops 4 -> 6 (0 new params, 18 effective layers; N64 1.80 tok/s). Prior evidence (older recipe: 1B tokens, no lookup table,
  different data): training at 8 loops gave -0.03 NLL vs 4 loops; running a 4-loop-trained model at 6 or 8 loops at inference was worse.
- Compute: 2x RTX 4090 (~180k tok/s each, 1B tokens ~1.5 h), 1x RTX 3090 for the teacher and evals. Data-parallel training was
  measured at 18% of one GPU on this host and rejected; arms run on independent GPUs.
- Teacher: a local open-weight model on the 3090, ~60 requests/min. Teacher and student tokenizers differ, so no logit
  distillation.
- Student outputs are capped at 96 tokens in SFT data; gates also need clean EOS >= 98% and median length <= 80 tokens.

### Instruction-following (IF) results so far

- Eval: IFEval-lite-120 (120 official IFEval prompts feasible at 96-128 tokens, 1.98 instructions/prompt), 5 sampling seeds,
  prompt-cluster bootstrap CIs. Gate: prompt-strict >= .15, instruction-strict >= .24. IFEval-ext-197 (the other official prompts,
  1.10 instructions/prompt, easier) is used only pooled with lite (n=317) to rank arms.
- Bases (no SFT): prompt-strict lite .042-.050; pooled .086-.089.
- L97g, prior SFT without teacher data: lite .053 [.025,.085]; pooled .121.
- Teacher SFT "ifc1": 20K teacher answers to verifier-checkable constraint prompts (template-generated, decontaminated against all
  541 IFEval prompts) -> 16,958 pass the verifier -> SFT corpus 16,017 constraint rows + 4,004 general rows (80:20), 3.06M tokens.
  Best arms: lite .092 [.055,.132] (1 epoch on L255), pooled .170 [.139,.203] (2 epochs on an older base). Paired lift vs L97g is
  real (+.033 to +.050, CIs exclude 0) but no arm can reach .15 on lite (best upper bound .132).
- In progress: ifc2 = 40K more teacher answers (done); ifc1+ifc2 corpus (~3x) 1-epoch arms on two bases, results tomorrow.
  Pre-agreed rule: if that stays below .12 lite prompt-strict, move to checkpoint-mining DPO.
- Available: 15,190 preference pairs from the teacher (chosen = verifier pass, rejected = a teacher alternative that violates
  exactly one constraint, length within 15%).
- Published reference (headline harness, not comparable to our prompt-strict): a 90M model (Falcon-H1-Tiny) reports IFEval
  40.77 -> 53.47 with DPO, and 50.11 -> 66.08 with instruction-rich pretraining plus DPO, after 800B tokens.

### Questions

Q1 (<= 450 words). Rank these IF levers for the next 2 days (one 4090 + the 3090): (a) more teacher SFT volume; (b) DPO on the
15,190 off-policy teacher pairs; (c) on-policy DPO: sample k answers per prompt from our SFT student, label with the verifier, pair
pass vs fail; (d) instruction-rich mid-training: mix IF/chat data into the WSD decay phase of a base run; (e) at most one other.
For each give a predicted lite-120 prompt-strict (HYPOTHESIS, with a reason) and say which two arms to run first.

Q2 (<= 400 words). A concrete on-policy DPO recipe for this model: prompt count, k, temperature, pair selection, beta, learning
rate, epochs, reference model, length and EOS guards, and the early signals that should stop a run.

Q3 (<= 300 words). Pre-register: predicted fixed-set val NLL change vs L255 for L257 and for L258, each with an 80% interval, and
what each outcome region should decide given the tok/s costs (including whether to rerun a winner at 10B tokens).

Q4 (<= 200 words). The single biggest way our current evals or grading could mislead a skeptical external ML reviewer, and the
cheapest fix.
