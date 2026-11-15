#!/bin/bash
# b-913l.4.1 capacity screen, one (arm, seed) cell on the Mac Pro: 50M-token pretrain -> chat1m SFT (b-913l.3 recipe) -> held-out BPB -> scorecard.
# usage: cap41_cell.sh DEV ARM SEED    DEV mps|cpu ; ARM P8 (primary D640/E10, mix-8K) | F8 (fallback D640/E12, mix-8K) | P16 (primary, 16K p1 control)
# Every stage is resumable (rerun the same command; the pretrain resumes from latest.pt and retries after a GPU error). Same documents, SFT records and seed per pair.
set -u
W=/Volumes/NVM/AI_Agent_Runtime/trials/ao-codex-lane/data/worktrees/tensor64/tensor64-4
D=/Volumes/NVM/Tensor64-Private/working; O=$D/cap41-out; X=$W/experiments/capacity_screen_41
PY=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python
dev=$1; arm=$2; s=$3; run=$arm-s$s
case $arm in
  P8)  tag=8k;  arch=arch_primary_8k.json;  tok=/Volumes/NVM/AI_Agent_Runtime/tmp/t913l2/tokt/mix-8192.json ;;
  F8)  tag=8k;  arch=arch_fallback_8k.json; tok=/Volumes/NVM/AI_Agent_Runtime/tmp/t913l2/tokt/mix-8192.json ;;
  P16) tag=16k; arch=arch_primary_16k.json; tok=/Volumes/NVM/Tensor64-Private/working/teacher19-wsl-canonical/original/tokenizer/tokenizer.json ;;
  *) echo "bad arm $arm"; exit 2 ;;
esac
export PYTHONPATH=$W PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
cd $W; mkdir -p $O/logs
STEPS=${STEPS:-3052}   # 3052 x 64 seq x 256 = 50.0M tokens
log() { echo "$(date -u +%FT%TZ) $run $*" >> $O/logs/cells.log; }
if [ ! -f $O/$run/final.pt ]; then
  for try in 1 2 3 4 5 6; do
    pdev=$dev; [ $try -gt 2 ] && pdev=cpu   # QAT-phase training faults on MPS (Metal scatter error seen in SFT): fall back to CPU after two failures
    log "pretrain try $try on $pdev"
    $PY -m experiments.t64_quality.train_t64cs --data-dir $D/cap41-shards/$tag --tokenizer $tok --arch-file $X/$arch --save-dir $O/$run --seed $s --device $pdev \
      --no-persona-eval --mix fineweb=1 --batch-size 16 --grad-accum 4 --seq-len 256 --steps $STEPS --warmup 100 --lr 1e-3 --lr-schedule wsd \
      --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --qat-bits 4 --qat-scale q15 --finite-guard abort --ckpt-every 250 --latest-generations 2 \
      --val-every 500 --val-seqs 256 --log-every 20 --g2b-diagnostic-screen >> $O/logs/$run.pre.log 2>&1 < /dev/null
    [ -f $O/$run/final.pt ] && break
    sleep 60
  done
fi
[ -f $O/$run/final.pt ] || { log "FAIL pretrain"; exit 1; }
pre=$(shasum -a 256 $O/$run/final.pt | cut -d' ' -f1)
if [ ! -f $O/$run-sft/final.pt ]; then
  $PY experiments/g2b_sft_design/sft_open.py --base $O/$run/final.pt --base-sha $pre --tokenizer $tok --batch 32 --micro 16 --device cpu \
    --records $D/chat-supply-20261114/records_fit8k16k.jsonl --seed $s --out $O/$run-sft --epochs 2 --lr 1e-4 --warmup 8 >> $O/logs/$run.sft.log 2>&1 < /dev/null
fi
[ -f $O/$run-sft/final.pt ] || { log "FAIL sft"; exit 1; }
for c in $run $run-sft; do
  [ -f $O/$c.bpb.json ] || $PY $X/heldout_bpb.py --checkpoint $O/$c/final.pt --shards $D/cap41-shards/$tag --device cpu > $O/$c.bpb.json 2>> $O/logs/$run.bpb.err
done
SC=$W/experiments/teacher_transfer_v1/scorecard_v1; B=$D/b-913l1-20261114
sha=$(shasum -a 256 $tok | cut -d' ' -f1)
$PY $SC/gen_baseline.py --checkpoint $O/$run-sft/final.pt --tokenizer $tok --tokenizer-sha $sha --single $B/single20.jsonl --multi $SC/multiturn_panel10.jsonl --out $O/$run.gen.jsonl --threads 8 >> $O/logs/$run.gen.log 2>&1
for j in sabi deepseek; do $PY $SC/judge.py --gen $O/$run.gen.jsonl --out $O/$run.judge_$j.jsonl --judge $j >> $O/logs/$run.judge.log 2>&1; done
$PY $SC/aggregate.py --gen $O/$run.gen.jsonl --judge sabi=$O/$run.judge_sabi.jsonl --judge deepseek=$O/$run.judge_deepseek.jsonl --out $O/$run.scorecard.json >> $O/logs/$run.judge.log 2>&1
touch $O/$run.done; log "DONE"
