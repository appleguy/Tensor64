# Task: H6 Engram x MoE 2x2 at 3 B tokens, WRX80 GPU 0 (2026-10-24, T64 Training)

Rule, arms, metric: ledger entry "PRE-REGISTRATION, A-LADDER ROW H6" (2026-10-23 13:4x, `docs/research_notes/ULTRA_DECISION_LEDGER.md`, commit 2e8e3741); it overrides this file. No optimization flags (ledger 2026-10-24 02:5x screens verdict). No spend.

## Arms (2, serial; GPU 0 after the L18d seed 2001 pair frees it, expected ~04:20; either order, MoE first)
`E_moe` and `E_dense`: copy `T:\z-scratch\t64q1\a2_cdb3moe.cmd` and `a2_cdb3.cmd` (A2 seed 1996 launchers, 22,888 steps x 131,072 = 3.0 B tokens) and change ONLY: (1) `CUDA_VISIBLE_DEVICES=0`; (2) in `--arch` delete the whole `"engram_v2": {...}` object (everything else, incl. `use_engram: false`, `capacity_factor 2.0`, 10 experts, top_k 1, stays); (3) `--save-dir` to `F:\Tensor64\runs\h6_e_moe` / `h6_e_dense` (and the smoke dir); (4) add `--finite-guard abort`; (5) PYTHONPATH = a source snapshot >= dde99f85 (the d5322369 bundle, as used for the KD/CE arms; no kernel-opt/trainopt flags); (6) done/failed/rc markers `T:\z-scratch\t64q1\h6_e_moe_DONE.txt` etc. The 40-step smoke in each launcher must print parameter counts per group (total, Engram, non-Engram) into `F:\Tensor64\runs\h6_param_counts.txt` for both arms.

## After each arm
Synthesize receipt.json (final progress row + sha256 of final.pt) as for L18d, then `val_rescore_g2_v1.py` with the run's OWN code dir on PYTHONPATH, val seed 1996, 1,024 seqs, after check-train-val64 PASS. Report general/simplewiki/facts NLL, max nonfinite_total, median tok_s, peak GB, host_mem (private/working-set GiB; the A2 runs had none) so I can give the RAM/threads wrx-lead asked for.

## Never
No cap/lr/arm/seed change; do not touch GPU 1 (cache C3) or GPU 2. N3B (NorMuon on the 3 B pair, ledger df57fa1f) is NOT part of this task: it waits for the L18d seed 2001 verdict.
