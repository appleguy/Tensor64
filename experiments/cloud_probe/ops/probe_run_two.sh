cd /workspace/probe/repo
export TORCHINDUCTOR_CACHE_DIR=/workspace/probe/inductor-cache
for i in 1 2; do
  echo "run$i start $(date -u +%FT%TZ)"
  timeout 900 /workspace/probe/venv/bin/python -m experiments.cloud_probe.run_probe --data-dir /workspace/probe/tokens --tokenizer /workspace/probe/tokenizer --output-json /workspace/probe/results/run$i.json > /workspace/probe/logs/run$i.log 2>&1
  echo "run$i rc=$? end $(date -u +%FT%TZ)"
done
echo ALL_DONE
