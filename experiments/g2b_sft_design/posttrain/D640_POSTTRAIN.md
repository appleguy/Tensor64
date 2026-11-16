# D640 post-training

`D640_MODE=1` selects the D640 8K contract in `posttrain.sh`; CPU smoke verification used the same trainer/model code and entrypoint as the GPU command below. The mode checks the frozen tokenizer SHA before training and `sft_open.py --d640` rejects incompatible checkpoints.

## Inputs and defaults

- Base: a coherent D640 checkpoint from `experiments/t64_quality/train_t64cs_d640.py`, locally readable by the launcher. Remote mode stages this checkpoint along with the architecture and tokenizers.
- Student tokenizer: `/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json`, SHA-256 `27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`; architecture JSON SHA-256 `315ec5b67d99d98d2f25f4c19b49f1ddad15d64aab5cedce488774a0ce3b20bf`.
- Teacher tokenizer: `/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json`, SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`.
- Teacher `items.jsonl` (and optional `chat1m_records.jsonl`) must already be readable on the selected remote host at `PT_IN`; remote mode stages the model/tokenizers, not the teacher corpus. Omit `SUPPLY` when unavailable.
- Defaults: sequence length 512, top-32 token KD, max think span 256, include truncated teacher completions with invented final EOS masked, 2 epochs, LR `1e-4`, KD weight `0.5`, batch/micro `4/1`, warmup 8, pair holdout `0.05`, seed 1996. INT4 QAT/q15 is enabled from the first update; MoE experts and EngramV2 parameters are trainable. CUDA uses compile and profiling by default.
- Packed windows are formed after pair-aware train/validation split, with two-token Engram history; record labels and KD positions stay aligned. Existing `wrx80-d640`/`m5max-d640` review profiles use the D640-aware exporter/scorer.

## GPU launch after checkpoint coherence

Do not run against the active WRX80 training job. After it is idle and the teacher output is complete, set `D640_CKPT` to the local coherent checkpoint and `D640_INPUT` to a directory already visible on WRX80 containing `items.jsonl` and, optionally, `chat1m_records.jsonl`:

```bash
W=/Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-d640-posttrain
D640_CKPT=/Volumes/NVM/Tensor64-Private/working/d640-coherent/ckpt_step_N.pt
D640_INPUT=/srv/wNVM/AI_Agent_Runtime/t64-d640-input
D640_LABEL=d640-posttrain-coherent
D640_OUT=/srv/wNVM/AI_Agent_Runtime/t64-review-work-d640/posttrain-$D640_LABEL
cd "$W"
D640_MODE=1 POSTTRAIN_HOST=wrx80 HOST_PROFILE=wrx80-d640 \
  PT_IN="$D640_INPUT" TEACHER="$D640_INPUT/items.jsonl" \
  SUPPLY="$D640_INPUT/chat1m_records.jsonl" LABEL="$D640_LABEL" \
  EPOCHS=2 LR=1e-4 KD_WEIGHT=0.5 BATCH=4 MICRO=1 WARMUP=8 HOLDOUT_FRAC=0.05 \
  COMPILE=1 PROFILE=1 bash experiments/g2b_sft_design/posttrain/posttrain.sh \
  "$D640_CKPT" "$D640_OUT"
```

The selected profile uses GPU 2 (`CUDA_DEV=2`) and scores the resulting checkpoint with the existing D640 review-pack path. Increase `BATCH`/`MICRO` only for the approved GPU's memory budget. This command was not launched on WRX80 during this task.

## Mac CPU smoke verification

Ran `D640_MODE=1 HOST_PROFILE=m5max-d640`, `POSTTRAIN_DEVICE=cpu`, the `t64-training-cpu-20261027` Python environment, 1 epoch, batch/micro `2/1`, `WARMUP=1`, and `HOLDOUT_FRAC=0.20`, via `posttrain.sh` with `NO_SCORE=1`. Inputs were the read-only W680 smoke copy (`items.jsonl`, SHA-256 `2cea9a91cba204142f5d1976c8c76e37d356b2770fbba481466682a8427816a7`) and D640 `ckpt_step_17172.pt` (SHA-256 `92465a5b04e63a364a769e9ead9b3d6e161bcb71c884da6f71eb3b9d73a4a83d`).

- 19 teacher rows read; 11 retained (all with thinking spans), 8 invalid UTF-8 rows dropped; think token lengths: `37,37,39,40,41,42,43,43,43,46,48`.
- 3,254 aligned KD rows, at most 32 candidates/row; tokenizer SHA matched the pinned D640 8K file.
- 4 CPU updates; validation CE `3.9690 -> 3.4978`, finite; median throughput 308.8 tokens/s. Final checkpoint reloaded strictly at step 17,176 and returned finite `[1,8,8192]` logits with QAT/q15, trainable expert and EngramV2 parameters.
- `export_g3_checkpoint.py` completed on the result; manifest binds the post-train SHA to D640 architecture/tokenizer hashes and context 256. Export validation is structural; numerical equivalence is not established.
- Narrow check: `test_sft_open_execution.py` — 6 passed. Shell syntax, Python compilation, and `git diff --check` passed. Review scoring was not run in the CPU smoke.
