# Rerun checkpoint evals (b-913l.9.2)

One line, from the Tensor64 repo root. `CKPT` = any D640 checkpoint copy (e.g. the synced WRX80 `latest.pt`); step is read from the file.

```
cd /Volumes/NVM/AI_Coding_Projects/Tensor64 && /Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python experiments/g2b_sft_design/retro_run/d640/checkpoint_evals.py --ckpt "$CKPT" --step 50000
```

- Writes `CHECKPOINT_EVALS_<step>.md` and `.json` next to the script; the md has a delta-vs-baseline column (baseline = `checkpoint_evals.json`, step 9540; override with `--baseline`).
- `--step` aborts if the file's step differs (omit it to accept any); `--out STEM` renames output; `--threads N` (default 8).
- CPU only, about 15 min, about 4 GB RAM. Part (d) splits 512-token windows into positions 0-255 vs 256-511.
- Newest checkpoint run so far: step 38160 (`Tensor64-Private/results/b-913l8-retro/d640-ckpts/ckpt_step_38160.pt`, pre-seq-512 training).
