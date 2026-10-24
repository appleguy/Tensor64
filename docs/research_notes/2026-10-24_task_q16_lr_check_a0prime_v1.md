# Task for wrx-lead: Q16 stage 0.5 LR check, A0' arm (frozen 8K, CE only; same slot, AFTER the three A2 runs; no preemption, no opt flags)
Pre-registration: ledger 2026-10-24 15:2x (A0' run set) + 14:1x (A2 run set, pick rule). Same recipe as docs/research_notes/2026-10-24_task_q16_lr_check_a2_v1.md except data/arch/batch/steps.
## Data (Mac -> WRX; I cannot write to WRX)
Copy `/Volumes/NVM/Tensor64-Data/q16_root_20261024/export_8k_twin` (10 train shards + manifest + receipt, 492 MB) and `/Volumes/NVM/Tensor64-Data/q16_root_20261024/tuning_8k` to F:, then on WRX: `python3 experiments/t64_quality/stage_q16_train_dir_v1.py --train-export <export_8k_twin> --tuning-dir <tuning_8k> --output F:\Tensor64\q16\data8k --copy` (verifies SHAs; expect export manifest sha 2f0eb0a0..., val.bin sha 9c40f898...).
## Runs (3, sequential, seed 1996)
Same command as the A2 task with `--data-dir F:\Tensor64\q16\data8k`, `--tokenizer` = frozen 8K tokenizer (sha 1e2fcb26...), `--save-dir F:\Tensor64\q16\lr_a0p_<LR>`, arch `{"vocab_size":8192,"d_model":512,"n_heads":8,"n_kv_heads":2,"head_dim":64,"max_seq_len":256,"n_physical_layers":5,"loops":1,"shared_ffn_hidden":1536,"use_moe":false,"use_engram":false}`, `--batch-size 134 --steps 1524 --warmup 100`, LR in 3e-4, 1e-3, 2e-3. 1524 x 34,304 tok x 3.8257 B/token = 200.0 M bytes.
## Report (mail, paths + numbers only)
Per run: final tuning NLL (nats/token; I convert with 3.7966026817540612 B/token), marginal tok/s, peak GB, nonfinite_total, progress.json path. NaN/abort = INVALID for that LR, no retry loop.
## Never
A3/A9, KD, GPU0, heldout scoring.
