# Task: L18d NorMuon vs AdamW at 1 B tokens, WRX80 GPU 0 (2026-10-23, T64 Training)

Owner words (verbatim, 22:3x 10-23): "Work on optimizations for training, runpod effectiveness, and distillation etc". Rule, arms and metric: ledger entry "PRE-REGISTRATION, L18d" in `docs/research_notes/ULTRA_DECISION_LEDGER.md` (22:4x); it overrides this file if they differ. Build on `2026-10-20_task_optimizer_pilot_gpu_c_200m_v1.md` (same recipe, launcher and post-run chain).

## Do
Two arms, sequential on GPU 0, `--steps 7630` (1,000.0 M tokens), QAT on: `L18d_normuon_s1997` (normuon, lr 0.002, muon-lr-mult 2.0) then `L18d_adamw2e3_s1997` (adamw, lr 0.002). Take each argv from `C_normuon_s1997` / `C_adamw2e3_s1997` `.command.json` in `T:\z-scratch\t64q1\optimizer_pilot_20261020\launcher\` and change ONLY `--steps` to 7630, `--ckpt-every` to 7630 and `--save-dir` to `...\runs\<arm id>`. Same trainer copy, torch 2.14.1 venv, `--compile model`, `--log-every 10`, `--val-every 100`. Run the same `val_rescore_v1` chain (val seed 1996, 1,024 seqs) on each `final.pt`.
First check that the trainer accepts 7630 steps under the exposure caps; if it refuses, stop and report the exact message and token counts. Change no cap.

## Setup
GPU 0 only; start after `T:\z-scratch\t64q1\u_dense_DONE.txt` exists. Before the second arm check `T:\z-scratch\t64q1\gpu0_wanted_t64training.txt`; if present, finish the first arm's rescore, write the done marker and stop. Cap 200 minutes of GPU time. Done marker: `T:\z-scratch\t64q1\l18d_done_t64training.txt`.

## Report
Per arm: final train loss, fixed-val NLL general/simplewiki/facts, peak GB, non-finite count, grad-norm min/median/max, median and MARGINAL tok/s (same method as L18c), and the in-run val at every 100 steps (CSV). No verdict, no adoption claim: T64 Training applies the ledger rule.

## Never
No spend, cloud or system-wide change. No change to arms, steps, seeds, lr or caps. Do not touch GPU 1, the 3090 or other agents' runs.
