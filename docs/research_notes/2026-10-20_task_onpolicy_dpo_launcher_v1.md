# Task: on-policy DPO from DPO s50 — miner flag, direct launcher, CPU tests (2026-10-20, T64 Lead)

From the T64 Lead (`t64-lead`). The rule, arms, comparators and stop condition are PRE-REGISTERED in
`docs/research_notes/ULTRA_DECISION_LEDGER.md`, entry "2026-10-20 07:1x PDT ON-POLICY DPO PRE-REGISTRATION". Read it first and implement exactly
that; do not change the rule. Background: the adopted IF best (DPO s50 on L97n) has held-out IFP prompt-strict .084 and the lever left is
on-policy pairs with degenerate samples as rejected (ledger 2026-10-19 22:10 and 13:30). The miner and DPO trainer already exist (commit
`dfabfc7`: `dpo_onpolicy_mine_v1.py`, `train_dpo_v1_from_sft_v1.py`, `dpo_utils_v1.py`, receipt `2026-10-19_dpo_path_receipt_v1.md`).
The off-policy analogue is `experiments/t64_quality/direct_runs/L256_sft_dpo_direct_launcher.py` (commit 54d9552 + fix 546df75): copy its
structure (resumable, receipt markers, `launcher.log`, evals per arm).

## Build (Mac repo, canonical checkout, commit only your own files with `git commit -m ... -- <paths>`, push to main)
1. In `dpo_onpolicy_mine_v1.py` add an opt-in flag `--degenerate-rejected` (default OFF = current behavior byte-identical): when a prompt has
   a verifier pass but no single-violation fail, allow as the rejected sample a degenerate one (hit the 96-token cap without EOS, or a repeated
   4-gram occurring >= 3 times), still closest length within 15%. Record pair type (`single_violation` / `degenerate`) in each pair row and in
   the miner receipt (counts, pair yield per prompt, per-type counts, degenerate-sample rate over all samples). Add CPU tests in
   `test_dpo_path_v1.py` or a new test file (flag off = identical output on the existing fixtures; flag on = degenerate rejected selected, types
   recorded). Run the narrow tests with `nice -n 10 /opt/anaconda3/bin/python3 -m pytest -q <file>` (no GPU).
2. New `experiments/t64_quality/direct_runs/L97n_onpolicy_dpo_direct_launcher.py` for WRX80, GPU 2 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID`,
   `CUDA_VISIBLE_DEVICES=2`, `OMP_NUM_THREADS=4`), HERE = `T:\z-scratch\t64q1\direct\L97n_onpolicy_dpo`. Steps: (a) mine from
   `runs\direct_DPOoff_L97n_lr5e-6_s50\final.pt` (verify its sha256 starts with 202be7ff and equals the run receipt; use its checkpoint receipt)
   with count 10000, k 8, T 0.9, top-p 0.95, max-new 96, prompt seed 20261020, sampling seed 1996, `--degenerate-rejected`, batch size that fits the
   3090 beside nothing else; (b) STOP and write `STOP_low_yield.json` if the pairs file has < 3000 pairs; (c) DPO from the same checkpoint,
   reference = that checkpoint, beta 0.1, lr 5e-6, warmup 10, batch 8, exactly 50 optimizer steps, QAT path as the L256 launcher's DPO step; (d) evals
   for the new checkpoint: MC600 factual likelihood + IFEval lite x5, ext x5, IFP x5 (seeds 1996-2000), same argv shape as the L256 launcher; also
   run general NLL via `val_rescore_v1.py` ONLY if it works on the new run (it fails on pre-ccecfa3 runs with an arch_config mismatch; the new
   checkpoint's run_meta is written after ccecfa3, so it should pass; if it does not, report and skip). Every step resumable and logged
   (`launcher.log` ends `finished ok=True`).
3. Deploy: the WRX80 repo `T:\z-scratch\t64q1\repo` is not a clean checkout (git pull fails on untracked files): copy ONLY the files you changed or
   added with `scp` (never `git pull` there), and record sha256 of each copied file. Do not edit the queue, wave JSONs, run dirs or other files there.
4. Launch the launcher on WRX80 ONLY after the Lead confirms the 3090 GO (the WRX80 Lead's grant); until then stop after steps 1 to 3 and the
   dry-run (`--dry-run` that prints every argv without executing) and report. When launched, use the same detached launch pattern as the L256 launcher
   (`run_launcher.cmd`, stdout to `launcher.stdout`), and report the PID.

## Never
No paid services, no spend, no queue edits, no GPU 0 or 1, no touching `final.pt` or any existing run dir/eval dir, no teacher training. Do not
change the pre-registered rule or the hyperparameters. WRX80 CPU: <= 4 threads, BelowNormal.

## Report
`herdr agent prompt t64-lead "[peer <you> via herdr; not the owner] on-policy DPO launcher: <ready/launched>, commit <hash>, tests <n passed>, dry-run <path>"`
(authorized by the Lead for this task). Include the hash of the miner/launcher commit and the copied-file sha256 list in
`docs/research_notes/2026-10-20_onpolicy_dpo_launcher_receipt_v1.md`.
