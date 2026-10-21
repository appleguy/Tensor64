# G2 val fixed-set rescore of wave40 finals, receipt, 2026-10-20

Script: `experiments/t64_quality/val_rescore_g2_v1.py` (new; val_rescore_v1.py and the trainer untouched). Builds the sampler as `train_t64cs.main()` does with `general_root` / `general_view_train` / `general_view_val` (G2 `g2_root_a`, val view), config-tolerant arch check, one process, sampler built once and re-seeded per run (`validate` seeds only from `sampler.seed`).
Host: WRX80 GPU 1 only (`CUDA_VISIBLE_DEVICES=1`, PCI_BUS_ID), 4 threads, BelowNormal, venv torch_upgrade_20261020. Launched via scheduled task wrapping `T:\z-scratch\t64q1\rescore_g2w1_{check,run}.cmd` (tasks deleted after). Evidence class: host-GPU eval of saved checkpoints, not physical N64.

## Commands
- check: `val_rescore_g2_v1.py --check-train-val --run-dir longq_G2W1_X0_s1996_20261013 --run-dir longq_G2W1_COMBOnoC4_20261013 --out rescore_g2w1\check_train_val.json`
- fixed: `val_rescore_g2_v1.py --val-seed 1996 --val-seqs 1024 --run-dir <5 runs> --out rescore_g2w1\g2val_all.json --out-dir rescore_g2w1`

## check-train-val (run's own seed, val_seqs 64): PASS, tolerance 0.002
| run | general | simplewiki | facts | max abs diff vs receipt final_val |
|---|---|---|---|---|
| X0_s1996 | 3.3413 | 3.0145 | 0.687 | 0.0 |
| COMBOnoC4 | 3.2123 | 2.8892 | 0.6582 | 0.0 |

## Fixed G2 val (seed 1996, n 1024 per family), NLL nats
| arm | general | simplewiki | facts |
|---|---|---|---|
| X0_s1996 | 3.2981 | 2.9957 | 0.6855 |
| X0_s1997 | 3.2925 | 2.9907 | 0.6845 |
| C3p_3x2x2 | 3.2086 | 2.9160 | 0.6620 |
| COMBOnoC4 | 3.1752 | 2.8660 | 0.6566 |
| COMBO_C4 | 3.1596 | 2.8513 | 0.6514 |

X0 pair spread on the fixed set: general 0.0056, simplewiki 0.0050, facts 0.0010 (vs 0.062 general in the receipts' 64-seq training-seed sets).
Note: an earlier non-G2 rescore (old-view sampler, `rescore_g2w1\*.json` from 22:33) gave simplewiki/facts identical to these but different general; those files were overwritten by this run's per-arm outputs only for `g2val_*`; the old ones remain as `<arm>.json`.

Raw: `T:\z-scratch\t64q1\rescore_g2w1\g2val_<arm>.json`, copies `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r40/w1/<arm>/g2val_rescore.json`. Checkpoint sha256s match receipts (enforced by the script).
