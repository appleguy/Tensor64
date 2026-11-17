#!/bin/bash
# Paired BPB scoring of SFT recipe A seed 1997 (item06) on heldout200/fixed95/panel391; same sampler bytes as seed 1996 eval_gpu2/sets.
set -euo pipefail
PY=/home/tech/t64-venv/bin/python
CODE_SFT=/srv/wrx-windows/E/z-src/tensor64-review-main
SQ=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume
BIN=/srv/wNVM/AI_Agent_Runtime/t64-d640-eval-bin
R=/srv/wNVM/AI_Agent_Runtime
SETS=$R/t64-d640-posttrain-run/eval_gpu2/sets
OUT=$R/t64-d640-posttrain-run-s1997/eval_gpu2
CKPT=$R/t64-d640-posttrain-run-s1997/sft/final.pt
TOK=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
TOK_SHA=27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611
ARCH=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/architecture.json
ARCH_SHA=315ec5b67d99d98d2f25f4c19b49f1ddad15d64aab5cedce488774a0ce3b20bf
test -s "$CKPT"
mkdir -p "$OUT"
SHA=$(sha256sum "$CKPT" | cut -d" " -f1)
echo "[$(date -u +%FT%TZ)] export $SHA"
( cd $CODE_SFT; CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE_SFT PYTHONDONTWRITEBYTECODE=1 $PY $BIN/export_ckpt.py --checkpoint $CKPT --checkpoint-sha $SHA --architecture $ARCH --architecture-sha $ARCH_SHA --tokenizer $TOK --tokenizer-sha $TOK_SHA --out $OUT/export )
for H in panel391 heldout200; do
  echo "[$(date -u +%FT%TZ)] cond_gap_nll_b $H on GPU2"
  ( cd $SQ; CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$CODE_SFT PYTHONDONTWRITEBYTECODE=1 $PY cond_gap_nll_b.py --ckpt $CKPT --export $OUT/export --tokenizer $TOK --heldout $SETS/${H}_ids.jsonl --train $SETS/fixed95.jsonl --out $OUT/score_$H --device cuda --batch 24 )
done
echo "[$(date -u +%FT%TZ)] DONE ckpt_sha=$SHA"
