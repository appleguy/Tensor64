# Turn 3: tokenizer assumptions, corrected and extended

**Decision:** Keep 16K as a conditional student-vocabulary challenger, not a frozen default; retain 12K and frozen 8K comparisons. No repository files touched or commits made.

**Corrections:** The turn-2 0.15-vs-0.47 probability gap is a deliberately naïve prefix-projection *counterexample*, **not** an observed defect in Tensor64 P1. Canonical-token BPB and true decoded-string marginal BPB remain distinct. Real subword segmentation may not be prefix-stable, and top-k renormalization can hide omitted probability mass. Separate teacher, tokenizer, head and budget treatment effects.

**Completed next increment:** Created a self-contained standard-library **synthetic CPU oracle** under this task directory. It enumerates two finite teachers with *identical decoded-string and induced student-token distributions*, but **50% versus 100%** canonical boundary coverage for the toy string `ab`. This directly disproves treating a boundary-agreement percentage as a numeric KD-transfer penalty. The oracle verifies exact probabilities `P(ab)=47/100`, `P(b|a)=47/75`, the intentionally wrong projection `3/20`, top-k missing mass `1/4`, NFC byte differences, and non-prefix-stable tokenization.

**Tests:** `python3 -B turn-3.synthetic_oracle.py --receipt turn-3.oracle_receipt.json`: **7 tests, 0 failures, 0 errors, PASS**. Only synthetic rational-probability fixtures were used. No downloads, real model inference, GPUs, private datasets or N64 hardware.

**Task-local artifacts:**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-3.synthetic_oracle.py`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-3.oracle_receipt.json`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-3.oracle_audit_v1.md` (full-length mathematical audit, corrected scoring and preregistration handoff)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-3.result.md` (this handoff)

**Remaining:** Test the actual P1 projection and Q16 scorer against the synthetic fixture using read-only repository code; validate real tokenizer/normalizer and tail semantics; then paired quality experiments and physical-head validation when separately authorized. The 9–19% observed boundary mismatch still has **unknown** impact on trained-student quality.

STATUS: CONTINUE
