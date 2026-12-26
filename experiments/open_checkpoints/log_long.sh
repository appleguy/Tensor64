#!/bin/bash
# Log eval_hf_q98 --long arms (unscored replies) with the packaged training.score_log.
# Args: set-name slurm-job arms-file (the file show.sh ran; lines: outdir model revision args...). Run from the arms' directory.
# Needs LOGPKG (directory holding training/score_log.py) and PY (python with mlflow).
# Off wrx80 the files stay on local disk unless published (no-op on wrx80).
export T64_MLFLOW_ARTIFACT_HOST=wrx80 T64_MLFLOW_ARTIFACT_ROOT=/srv/wNVM/t64/mlflow/artifacts
set -uo pipefail
set_name=$1 job=$2 arms=$3
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://wrx80:5050}
while read -r name model rev args; do
  precision=float32; [[ $args == *--w4-body* ]] && precision="proxy: calibrated W4 body, W8 tied, weights only, FP32 activations"
  framing=$(sed -E 's/.*--long-modes ([^ ]+).*/\1/' <<< "$args")
  sha=$(head -1 $name/weights.zhash | cut -d' ' -f1)
  m=(); while read -r kv; do m+=(--metric $kv); done < <(python3 -I -c '
import json,sys
r=json.load(open(sys.argv[1]))
print("replies=%d"%len(r)); print("truncated=%d"%sum(x["end"]=="truncated" for x in r))
for x in r: print("%s.new_tokens=%d"%(x["id"],len(x["ids"]))); print("%s.cut=%d"%(x["id"],x["end"]=="truncated"))
' $name/long.json)
  PYTHONPATH=$LOGPKG $PY -B -m training.score_log --set $set_name --export-sha $sha --tag model=$model@$rev --tag "precision=$precision" \
    --tag "scored=no, reading samples" --tag framing=$framing --tag "decoding=greedy, EOS only, no newline stop" --tag slurm_job=$job \
    "${m[@]}" --artifact $name/long.json --artifact $name/info.json < /dev/null 2>&1 | tail -1 | cut -c1-250
done < $arms
