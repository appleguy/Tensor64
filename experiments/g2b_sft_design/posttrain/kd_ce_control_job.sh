#!/usr/bin/env bash
# t-train.10.6 step 1: KD-off student-token CE control. D640 SFT checkpoint -> 1 epoch CE on LFM3 kd_lfm3_d1 doc text
# (teacher ids decoded to text, re-tokenized with the frozen D640 8K tokenizer, 512 packed windows). Queue job for WRX80 GPU2.
# records: build_kd_ce_records.py (8 shards x 2500 docs, 14.2M teacher tokens). Output: $OUT/final.pt, sft_log.jsonl (val_ce per epoch).
set -euo pipefail
R=/srv/wNVM/AI_Agent_Runtime
OUT=$R/t64-kd-ce/run1
mkdir -p "$OUT"
S=$R/t64-kd-ce/shards
# records are rebuilt from the kd_lfm3_d1 .bin shards (teacher ids -> text), same 8 shards x 2500 docs
KD_TEACHER_TOK=$R/t64-kd-ce/tools/lfm3-tokenizer.json /home/tech/t64-venv/bin/python $R/t64-kd-ce/tools/build_kd_ce_records.py $R/t64-kd-ce/kdce_records.jsonl \
  $S/fineweb_0002.top32.bin $S/dclm_0002.top32.bin $S/cosmopedia_0001.top32.bin $S/p2_0001.top32.bin \
  $S/fineweb_0003.top32.bin $S/dclm_0003.top32.bin $S/cosmopedia_0002.top32.bin $S/p2_0002.top32.bin --per-shard 2500
export PYTHONPATH=$R/t64-d640-eval-code PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /home/tech/t64-venv/bin/python $R/t64-d640-eval-code/experiments/g2b_sft_design/sft_open.py \
  --d640 --seq-len 512 --sequence-pack --threads 8 --device cuda:0 --compile \
  --base $R/t64-d640-posttrain-run/sft/final.pt --base-sha a06bc844b27cb6dcc3fb5ab2f26747457699ff93d19cc52d4aeb2f30bf1829b1 \
  --tokenizer /home/tech/t64-d640-posttrain/data/d640-tokenizer.json --records $R/t64-kd-ce/kdce_records.jsonl \
  --epochs 1 --batch 4 --micro 1 --lr 3e-5 --warmup 8 --holdout-frac 0.02 --seed 1996 --out "$OUT/sft"
