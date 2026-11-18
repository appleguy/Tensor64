#!/usr/bin/env bash
set -euo pipefail
umask 077
R=/srv/wNVM/AI_Agent_Runtime
S=$R/t64-d640-tinystories-pilot-20261118
Q=$R/t64-gpu2-queue
CK=$R/t64-d640-posttrain-run-s1997-ce/sft/final.pt
TOK=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
BASE=38e4c26963dd0e4c3d0a7178edfad1e6d66f423c399646028ada84b2c3ae78e3
GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
# Numbered queue admission occurs only after local supervisor lease verification.
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
test ! -e "$S/out"
test "$(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader)" = 2
test -z "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
sha256sum --check --strict <<PINS
27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611  $TOK
930339337008413e2a9ce6a19b05bf437c57bdcdf67d55ffce4373cd25affe74  $S/records/train.jsonl
5804a16117639cb093fe01b8b860a5172829d91537cdd29bf0aed31569736f99  $S/records/validation.jsonl
556d7f47b802c60c91ddf1c57df0b59fc778315b92e321b6a5ed438f1ed94b36  $S/code/experiments/g2b_sft_design/sft_open.py
4dc2066e0782bcd56235b1beb5f9b4f8799e8814975b2d2aa906c73d553f9392  $S/code/experiments/g2b_sft_design/sft_exec_record.py
PINS
cd "$S/code"
export CUDA_VISIBLE_DEVICES="$GPU" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /home/tech/t64-venv/bin/python experiments/g2b_sft_design/sft_open.py   --d640 --seq-len 512 --threads 8 --device cuda:0 --compile   --base "$CK" --base-sha "$BASE" --tokenizer "$TOK" --records "$S/records/train.jsonl"   --story-validation "$S/records/validation.jsonl" --record-objective raw-story   --execution-record --run-id d640-tinystories-pilot-20261118   --epochs 1 --batch 4 --micro 1 --lr 3e-5 --warmup 8 --seed 1997   --out "$S/out"
