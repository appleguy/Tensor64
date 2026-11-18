#!/usr/bin/env bash
set -euo pipefail
umask 077
R=/srv/wNVM/AI_Agent_Runtime
Q=$R/t64-gpu2-queue
S=$R/t64-d640-tinystories-pilot-20261118
P=$R/t64-d640-posttrain-run-s1997-ce
TOK=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
MODEL=772042804308ba2c857ecebb4fff7904315d75bd009d13ac74377212c75e2a55
EVAL=$S/code/experiments/g2b_sft_design/retro_run/d640/eval_tinystories_continuation.py
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
grep -Eq ' 31-lead-tinystories-ce-pilot\.sh rc=0$' "$Q/done/status.log"
[[ $(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader) == 2 ]]
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e "$S/story_pairs" ]]
sha256sum --check --strict <<PINS
854f8a5a15d95ed36d3ea9d9682e8d25b8d6aed9ac7b5598ea3ed2f5c67429bc  $EVAL
c95c420e18cfbc529a866c25e7f482b90c5f85ff836ba33ec2c25aa12f741b36  $S/story-eval-a7e651b6.tar.gz
1678ead21910d84a941621db0f4ef239b434b70bdb5e8b8189015d00b3404612  $S/out/execution_start.json
f1eba2fc6b9567c6111af88f0f0cbcda85d9a16f9d7e5565a030ce7a911c6f15  $S/out/execution_batches.jsonl
PINS
PY=/home/tech/t64-venv/bin/python
"$PY" - "$MODEL" "$S/out/execution_record.json" <<'PYTHON'
import json, pathlib, sys
expected, file = sys.argv[1:]
r = json.loads(pathlib.Path(file).read_text())
assert r["schema"] == "sft_execution_record_v1"
assert r["run_id"] == "d640-tinystories-pilot-20261118" and r["success"] is True
assert r["attempted_updates"] == r["completed_updates"] == r["nominal_updates"] == 258
assert r["main"]["labels"] == 525904 and r["extra"]["labels"] == 0
assert r["final_pt_sha256"] == expected
assert r["start_sha256"] == "1678ead21910d84a941621db0f4ef239b434b70bdb5e8b8189015d00b3404612"
assert r["batches_sha256"] == "f1eba2fc6b9567c6111af88f0f0cbcda85d9a16f9d7e5565a030ce7a911c6f15"
PYTHON
runtime=$(mktemp -d "$S/eval-runtime.XXXXXX")
trap 'rm -rf -- "$runtime"' EXIT
tar -xf "$S/story-eval-a7e651b6.tar.gz" -C "$runtime"
cd "$S/code"
export CUDA_VISIBLE_DEVICES="$GPU" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$S/code:$runtime" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
"$PY" -m experiments.g2b_sft_design.retro_run.d640.eval_tinystories_continuation \
    --panel "$S/records/story_generation_prompts.jsonl" --validation "$S/records/validation.jsonl" \
    --tokenizer "$TOK" --base "$P/sft/final.pt" --candidate "$S/out/final.pt" \
    --candidate-sha "$MODEL" --rope-export "$P/eval_gpu2/export" --out "$S/story_pairs"
