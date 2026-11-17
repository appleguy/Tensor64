#!/bin/bash
# usage: runloop2.sh GPU "arm:seed ..."  Resumable: reuses saved final.pt / exp- / panels. Loop eval uses chunk 4 (chunk 16 OOMs in fp64 QAT).
# arms: sqce (reviewed), sqmix (rotating, 1593), sqmixall (rotating, all 1676). Panels for sqmix*; loop eval for all.
E=/srv/wrx-windows/E/Tensor64/b-vi34-sft; TOK=/srv/wrx-windows/E/Tensor64/g2b-prod-frozen
cd /srv/wrx-windows/T/Tensor64/b-vi34-sqresume
gpu=$1; shift
export CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$E/code PYTHONDONTWRITEBYTECODE=1
PY=/home/tech/t64-venv/bin/python; s1=$(cat $E/out-C1/final.sha)
for item in $1; do arm=${item%:*}; s=${item#*:}; v=out-$arm$s
  [ -f seeds/$arm$s.loopdone ] && continue
  case $arm in sqce) rec=$E/sq-ce.jsonl;; sqmix) rec=sq-mix.jsonl;; sqmixall) rec=sq-mixall.jsonl;; esac
  if [ ! -f $v/final.pt ]; then
    $PY $E/code/experiments/g2b_sft_design/sft_open.py --base $E/out-C1/final.pt --base-sha $s1 --tokenizer $TOK/tokenizer.json --batch 32 --micro 16 --device cuda:0 --compile --records $rec --extra-records $E/s4_replay3k.jsonl --seed $s --out $v --epochs 1 --lr 5e-5 --warmup 8 > $v.log 2>&1 < /dev/null
  fi
  [ -f $v/final.pt ] || { echo "FAIL $arm$s: no final.pt" >> seeds/FAILED.txt; continue; }
  sha=$(sha256sum $v/final.pt | cut -d" " -f1); echo $sha > $v/final.sha
  if [ ! -d exp-$arm$s ]; then
    CUDA_VISIBLE_DEVICES= $PY -m experiments.g2b_sft_design.export_g3_checkpoint --checkpoint $v/final.pt --checkpoint-sha $sha --architecture $TOK/architecture.json --tokenizer $TOK/tokenizer.json --tokenizer-sha 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c --out exp-$arm$s > exp-$arm$s.log 2>&1
  fi
  P="$PY sft_panel_x.py --tokenizer $TOK/tokenizer.json --records $E/admitted.jsonl --chunk 6 --ckpt $v/final.pt --export exp-$arm$s"
  case $arm in sqmix*)
    [ -f seeds/panel-$arm${s}t75/summary.json ] || $P --sampler t75 --out seeds/panel-$arm${s}t75 > seeds/$arm${s}t75.log 2>&1
    [ -f seeds/panel-$arm${s}g/summary.json ] || $P --sampler greedy --out seeds/panel-$arm${s}g > seeds/$arm${s}g.log 2>&1;; esac
  $P --sampler greedy --only-extra --extra-questions loop_eval_questions.jsonl --chunk 4 --out seeds/loop-$arm$s > seeds/loop-$arm$s.log 2>&1
  [ -f seeds/loop-$arm$s/summary.json ] || { echo "FAIL $arm$s: no loop summary" >> seeds/FAILED.txt; continue; }
  rm -rf $v/final.pt exp-$arm$s; touch seeds/$arm$s.loopdone
done; touch seeds/allLoop2_$gpu.done
