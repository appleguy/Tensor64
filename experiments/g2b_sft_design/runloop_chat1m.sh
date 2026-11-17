#!/bin/bash
# b-913l.3 SFT pilot on the 23,074-record chat store (1.19M labels), 2 epochs, from shipped 81bf07a6.
# labels, 1676 records) + s4 replay, four passes (four-use cap), assistant-only loss with EOS (templates.chat), compiled + profiled.
# usage: runloop_pilot81.sh GPU SEED [LR]. Resumable. Then export + greedy loop eval like runloop2 so stops/loops compare with the forks.
E=/srv/wrx-windows/E/Tensor64/b-vi34-sft; TOK=/srv/wrx-windows/E/Tensor64/g2b-prod-frozen
BASE=/srv/wrx-windows/E/Tensor64/g2b-runs-compiled/seed-1996-main/final.pt
B81=81bf07a6c02f0086c2978d7c758e6ee64e724da0b8bacd165f2ede053d15d221
cd /srv/wrx-windows/T/Tensor64/b-vi34-sqresume
gpu=$1; s=$2; lr=${3:-1e-4}; arm=chat1m; v=out-$arm$s
export CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$E/code PYTHONDONTWRITEBYTECODE=1
PY=/home/tech/t64-venv/bin/python
[ "$(sha256sum $BASE | cut -d' ' -f1)" = "$B81" ] || { echo "FAIL $arm: base sha" >> seeds/FAILED.txt; exit 1; }
if [ ! -f $v/final.pt ]; then
  $PY $E/code/experiments/g2b_sft_design/sft_open.py --base $BASE --base-sha $B81 --tokenizer $TOK/tokenizer.json --batch 32 --micro 16 --device cuda:0 --compile --profile --records /srv/wrx-windows/T/Tensor64/b-vi34-sqresume/chat1m_records.jsonl --seed $s --out $v --epochs 2 --lr $lr --warmup 8 > $v.log 2>&1 < /dev/null
fi
[ -f $v/final.pt ] || { echo "FAIL $arm$s: no final.pt" >> seeds/FAILED.txt; exit 1; }
sha=$(sha256sum $v/final.pt | cut -d" " -f1); echo $sha > $v/final.sha
[ -d exp-$arm$s ] || CUDA_VISIBLE_DEVICES= $PY -m experiments.g2b_sft_design.export_g3_checkpoint --checkpoint $v/final.pt --checkpoint-sha $sha --architecture $TOK/architecture.json --tokenizer $TOK/tokenizer.json --tokenizer-sha 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c --out exp-$arm$s > exp-$arm$s.log 2>&1
P="$PY sft_panel_x.py --tokenizer $TOK/tokenizer.json --records /srv/wrx-windows/T/Tensor64/b-vi34-sqresume/chat1m_records.jsonl --chunk 6 --ckpt $v/final.pt --export exp-$arm$s"
$P --sampler greedy --only-extra --extra-questions loop_eval_questions.jsonl --chunk 4 --out seeds/loop-$arm$s > seeds/loop-$arm$s.log 2>&1
[ -f seeds/loop-$arm$s/summary.json ] || { echo "FAIL $arm$s: no loop summary" >> seeds/FAILED.txt; exit 1; }
touch seeds/$arm$s.loopdone
