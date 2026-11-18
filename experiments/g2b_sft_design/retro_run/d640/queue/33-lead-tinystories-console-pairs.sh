#!/usr/bin/env bash
# Matched rerun of both checkpoints, not a comparison to a historical cache.
set -euo pipefail
umask 077
R=/srv/wNVM/AI_Agent_Runtime
Q=$R/t64-gpu2-queue
S=$R/t64-d640-tinystories-pilot-20261118
P=$R/t64-d640-posttrain-run-s1997-ce
E=$R/t64-d640-posttrain-run/eval_gpu2
export GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
TOK=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
GATE=$R/t64-d640-eval-code/experiments/g2b_evaluation_v1/gate_panel.jsonl
FIXED=$E/sets/fixed95.jsonl
EXPORT=$P/eval_gpu2/export
SCRIPT=$E/review_pack_cuda2.py
POST=$Q/static/postprocess_fixed95.py
OUT=$S/console_pairs
PY=/home/tech/t64-venv/bin/python
PARENT=38e4c26963dd0e4c3d0a7178edfad1e6d66f423c399646028ada84b2c3ae78e3
CANDIDATE=772042804308ba2c857ecebb4fff7904315d75bd009d13ac74377212c75e2a55
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
grep -Eq ' 31-lead-tinystories-ce-pilot\.sh rc=0$' "$Q/done/status.log"
[[ $(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader) == 2 ]]
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e "$OUT" ]]
sha256sum --check --strict <<PINS
$PARENT  $P/sft/final.pt
$CANDIDATE  $S/out/final.pt
c95c420e18cfbc529a866c25e7f482b90c5f85ff836ba33ec2c25aa12f741b36  $S/story-eval-a7e651b6.tar.gz
27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611  $TOK
3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53  $GATE
1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13  $FIXED
d4146955cae35ca91e8c85b5fd09cad5c265ffd6307fcd4324f88b26dc501150  $EXPORT/x5_resident.bin
67ad9ff2b41af63c80b1bacec814574f2d0fa63e955e3458c761a3f3a1fb73f2  $SCRIPT
80dee8c7fa36fa61a0c2bf0b3e31290c0840433c7a4d5e813ea79695b44d7de6  $POST
PINS
runtime=$(mktemp -d "$S/console-runtime.XXXXXX")
trap 'rm -rf -- "$runtime"' EXIT
tar -xf "$S/story-eval-a7e651b6.tar.gz" -C "$runtime"
export CUDA_VISIBLE_DEVICES="$GPU" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$S/code:$runtime"
"$PY" -c 'import torch; assert torch.cuda.device_count() == 1 and "3090" in torch.cuda.get_device_name(0)'
mkdir "$OUT"
for arm in parent continued; do
    case "$arm" in
        parent) ckpt=$P/sft/final.pt ;;
        continued) ckpt=$S/out/final.pt ;;
    esac
    echo "begin console $arm"
    timeout --kill-after=30s 35m "$PY" "$SCRIPT" answers --ckpt "$ckpt" \
        --export "$EXPORT" --tokenizer "$TOK" --gate "$GATE" --fixed95 "$FIXED" \
        --out "$OUT/$arm" --device cuda --batch 95
    "$PY" "$POST" "$OUT/$arm" "$GATE" "$FIXED" --write-readable
done
sha256sum "$OUT/parent/answers.jsonl" "$OUT/continued/answers.jsonl" >"$OUT/answers.sha256"
