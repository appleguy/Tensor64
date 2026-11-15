Incomplete: training running on WRX80 GPU2 since 2026-11-15T18:35:59Z, 45.5k tok/s, step 200 loss 3.30; no 250M checkpoint or 1B review yet
Commit: cbb1f7ea
- Run: experiments/g2b_sft_design/retro_run/run_retro.sh (nohup, log T:/Tensor64/b-913l8-retro/run_retro.log, save E:/Tensor64/b-913l8-retro-run). Resume = rerun same script. 250M tok ~1.5 h, 1B ~6 h.
- Mix: retro 128.0M + acquisition 1133.3M + P2 852.3M (17/53/30). Trainer copy train_t64cs_retro.py has --init-from + guard bypasses (patch_trainer.py).
- Next: monitor; 1B-token review (cooldown branch, export like exp-chat1m1996, cg_run_b.sh NLL, 20-prompt answer pack to /Volumes/NVM/Tensor64-Private/results/b-913l8-retro/review-1B/); downloads in /Volumes/Vault/Tensor64/acquisition_20261115 then admit/tokenize on M5 Max and add at next checkpoint.
- W680 not used; t64-tok-sonnet not told.
Next-difficulty: 3.5 review branch/export/sampler pipeline is unproven; data add mid-run
