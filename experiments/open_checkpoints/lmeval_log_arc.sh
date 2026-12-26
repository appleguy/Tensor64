# Log lm-eval ARC arms with the packaged training.score_log. Args: job arm model revision batch [arm model revision batch ...]
# An arm holding w4.json (lmeval_w4.py) is logged to the separate set slm_lmeval_arc_w4proxy, never with FP32 runs.
# Off wrx80 the files stay on local disk unless published (no-op on wrx80).
export T64_MLFLOW_ARTIFACT_HOST=wrx80 T64_MLFLOW_ARTIFACT_ROOT=/srv/wNVM/t64/mlflow/artifacts
cd /mnt/d/t64/lmeval-20261226
job=$1; shift
export MLFLOW_TRACKING_URI=http://wrx80:5050
while [ $# -ge 4 ]; do arm=$1; model=$2; rev=$3; b=$4; shift 4
  r=$(ls out/$arm/*/results_*.json)
  d=models--${model/\//--}; snap=$HOME/.cache/huggingface/hub/$d/snapshots/$rev; [ -d $snap ] || snap=/mnt/d/t64/hf/hub/$d/snapshots/$rev
  w=$(ls $snap/*.safetensors $snap/pytorch_model.bin 2>/dev/null | head -1); sha=$(zhash $w | cut -d' ' -f1)
  name=slm_lmeval_arc; precision=float32; proxy=()
  if [ -f out/$arm/w4.json ]; then name=slm_lmeval_arc_w4proxy; precision="proxy: W4 body, W8 tied, weights only, FP32 activations"
    proxy=(--tag weight_quant=calibrated-gptq-w4w8 --tag proxy=true --tag trial=trial-te4.5 --artifact out/$arm/w4.json); fi
  args=("${proxy[@]}" --set $name --export-sha $sha --tag model=$model@$rev --tag lm_eval=0.4.12 --tag "precision=$precision" --tag batch_size=$b --tag "mode=plain completion, no chat template" --tag slurm_job=$job)
  while read -r kv; do args+=(--metric $kv); done < <(python3 -I -c "
import json,sys
d=json.load(open(sys.argv[1]))
for t,v in d['results'].items():
    for m in ('acc','acc_norm'): print('%s.%s=%s'%(t,m,v[m+',none']))
    print('%s.n=%s'%(t,d['n-samples'][t]['effective']))
" $r)
  for f in $r out/$arm/*/samples_*.jsonl; do args+=(--artifact $f); done
  PYTHONPATH=$PWD/logpkg venv/bin/python -B -m training.score_log "${args[@]}"
done
