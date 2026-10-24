# Task: N3B NorMuon on the matched 3 B MoE/dense pair, WRX80 (2026-10-24, T64 Training)

**CONDITIONAL.** Launch only if the ledger holds a verdict "L18d seed 2001: CONFIRMED" from T64 Training. If it says NOT CONFIRMED, this task is void (NorMuon does not ride the 3 B pairs). H6 (`2026-10-24_task_h6_engram_moe_2x2_v1.md`) has priority on GPU 0; N3B runs after it or on any GPU wrx-lead has idle. No spend.

Rule, arms, metric: ledger entry "PRE-REGISTRATION, A-LADDER ROW N3B" (2026-10-23 09:1x, `docs/research_notes/ULTRA_DECISION_LEDGER.md` line ~399, commit df57fa1f); it overrides this file. No optimization flags (ledger 2026-10-24 02:5x screens verdict).

## Arms (2, serial; fresh output dirs)
`N_moe` and `N_dense`: copy `T:\z-scratch\t64q1\a2_cdb3moe.cmd` and `a2_cdb3.cmd` (A2 seed 1996 launchers, 22,888 steps x 131,072 = 3.0 B tokens) and change ONLY: (1) `CUDA_VISIBLE_DEVICES` to the granted GPU; (2) optimizer flags to `--optimizer normuon --lr 2e-3 --muon-lr-mult 2.0` (exactly the L18d NorMuon arm; copy its optimizer argv from `T:\z-scratch\t64q1\l18d_wrx.ps1`); (3) `--save-dir` to `F:\Tensor64\runs\n3b_n_moe` / `n3b_n_dense` (and the smoke dir); (4) add `--finite-guard abort`; (5) PYTHONPATH = the same source snapshot (>= dde99f85) used for H6. Keep `--moe-dispatch static` on the MoE arm, seed 1996, Engram settings as in A2.

The 40-step smoke in each launcher prints parameter counts per group (matrix vs AdamW) into `F:\Tensor64\runs\n3b_param_counts.txt` (ledger disclosure: 3-D expert weights stay on AdamW).

## After each arm
Synthesize receipt.json (final progress row + sha256 of final.pt) as for L18d, then `val_rescore_g2_v1.py` with the run's OWN code dir on PYTHONPATH, val seed 1996, 1,024 seqs, after check-train-val64 PASS. Report general/simplewiki/facts NLL, max nonfinite_total, median tok_s (ratio vs the matching AdamW A2 arm), peak GB, host_mem. Markers `T:\z-scratch\t64q1\n3b_n_moe_DONE.txt` / `n3b_n_dense_DONE.txt` (or `_FAILED`).

## Never
No cap/lr/arm/seed change; do not touch the GPU running the Q9B cache (C3). Mail results to t64-training.
