# Task: grade the L256 IF-transfer pipeline against the adopted DPO s50 on L97n (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). All GPU work is finished: launcher `direct/L256_sft_dpo/launcher.log` ends `finished ok=True` (01:38 AM). Only
CPU analysis is left. Do NOT use any GPU and do NOT touch the queue, run dirs or the frozen tokenizer.

## The rule (pre-registered 2026-10-19 23:30 PDT, before any run; copied from the docstring of
`experiments/t64_quality/direct_runs/L256_sft_dpo_direct_launcher.py`, commit 54d9552 / fix 546df75)
The L256 pipeline (DPO-L97p s50) replaces DPO s50 as the IF best iff, paired vs DPO s50 on L97n:
IFP prompt-strict diff CI includes or exceeds 0 AND MC600 chat acc_norm diff CI includes or exceeds 0 AND pooled clean EOS >= .98
AND median tokens <= 80 AND at least one of the two point estimates is better.

## Inputs (WRX80, read-only; copy what you need to the Mac scratch)
- New arm: label `DPOoff_L97p_lr5e-6_s50` (checkpoint `runs\direct_DPOoff_L97p_lr5e-6_s50\final.pt`); evals under `T:\z-scratch\t64q1\evals\`
  named `direct_DPOoff_L97p_lr5e-6_s50_*` (`factual_likelihood_v1\factual_likelihood_v1.json`, `ifeval_lite_v1_seed1996..2000`, `ifeval_ext_v1_seed*`,
  `ifeval_ifp_v1_seed*`; launcher.log lists the exact out dirs). Also the SFT-only intermediate `L97p_ifc12_c96_e1_on_L256` (same pattern).
- Baseline arm: `DPOoff_L97n_lr5e-6_s50` (the adopted IF best, final.pt sha 202be7ff..), L97n for context. Find its eval dirs the same way
  (`direct_DPOoff_L97n_*`; check the ledger `docs/research_notes/ULTRA_DECISION_LEDGER.md` entries 2026-10-19 20:35 and 22:10 for the method and numbers,
  which you must reproduce for the baseline first as a self-check: DPO s50 on L97n pooled lite+ext PS .228, IFP PS .084, EOS .992).
- Tools: `experiments/t64_quality/ifeval_bootstrap_ci_v1.py` (prompt-cluster bootstrap, 10k resamples, paired mode) and
  `experiments/t64_quality/mc600_paired_v1.py` (MC600 paired). Do not write new statistics if these tools cover it; read their `--help`.

## Deliverable (everything saved, nothing from memory)
1. A script (or the exact commands) and its raw output under `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/l256grade/` (create it).
2. A table: arm / IFP prompt-strict + instr-strict [95% CI] / pooled lite+ext PS / MC600 chat acc_norm / pooled clean EOS / median tokens, for
   DPO-L97p s50 (new), DPO-L97n s50 (baseline), L97p SFT-only, L97n; then the paired diffs (new minus baseline) with CIs for IFP PS and MC600 chat acc_norm.
3. The four conditions evaluated one by one, each PASS/FAIL with its number, and the verdict (REPLACE / KEEP DPO s50 on L97n / INCONCLUSIVE).
4. Also report the L256 vs L255 knowledge delta only if it is already in a receipt; do not run new evals.
Report what you could not compute. If the baseline self-check does not reproduce the ledger numbers, stop and report that instead of grading.

## Never
No GPU, no paid services, no edits to ledger/cursor/queue/run dirs. Do not commit; leave the files in the scratch dir. Reply to the Lead with one
line plus the table path: `herdr agent prompt t64-lead "[peer <you> via herdr; not the owner] L256 IF grade: <verdict>, table <path>"`
(authorized by the Lead for this task).
