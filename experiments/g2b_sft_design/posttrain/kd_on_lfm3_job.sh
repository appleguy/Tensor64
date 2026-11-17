#!/usr/bin/env bash
# t-train.10.6 KD-on: same records/hyperparams as the KD-off CE control, plus LFM3 top-32 sparse KD cache on aligned
# student positions (build_kd_on_lfm3.py). Builder runs in the background now; this job waits for BUILD_OK then trains.
set -euo pipefail
R=/srv/wNVM/AI_Agent_Runtime
OUT=$R/t64-kd-on/run1
for i in $(seq 1 720); do [ -f "$OUT/BUILD_OK" ] && break; sleep 5; done
[ -f "$OUT/BUILD_OK" ] || { echo "KD build marker missing"; exit 1; }
export PYTHONPATH=$R/t64-d640-eval-code PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /home/tech/t64-venv/bin/python $R/t64-d640-eval-code/experiments/g2b_sft_design/sft_open.py \
  --d640 --seq-len 512 --sequence-pack --threads 8 --device cuda:0 --compile \
  --base $R/t64-d640-posttrain-run/sft/final.pt --base-sha a06bc844b27cb6dcc3fb5ab2f26747457699ff93d19cc52d4aeb2f30bf1829b1 \
  --tokenizer /home/tech/t64-d640-posttrain/data/d640-tokenizer.json --records $R/t64-kd-ce/kdce_records.jsonl \
  --kd-cache $OUT/kd.jsonl.gz --kd-weight 0.5 \
  --epochs 1 --batch 4 --micro 1 --lr 3e-5 --warmup 8 --holdout-frac 0.02 --seed 1996 --out "$OUT/sft"
