#!/bin/bash
# Run on WRX80 (Linux) with GPU0 leased: serve each teacher on GPU0, generate 128-screen answers, stop.
# usage: run_screen_gen.sh OUTDIR PROMPTS GEN_PY teacher=gguf ...
set -u
out=$1; prompts=$2; gen=$3; shift 3
mkdir -p "$out"
export LD_LIBRARY_PATH=/srv/wrx-linux/llama/bin CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
for spec in "$@"; do
  t=${spec%%=*}; m=${spec#*=}; port=19800
  /srv/wrx-linux/llama/bin/llama-server -m "$m" -ngl 99 -c 8192 --port $port --host 127.0.0.1 -fa on --jinja > "$out/server-$t.log" 2>&1 &
  pid=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:$port/health >/dev/null && break; sleep 5; done
  python3 "$gen" --prompts "$prompts" --teacher "$t" --port $port --out "$out/answers-$t.jsonl" > "$out/gen-$t.log" 2>&1
  kill $pid; wait $pid 2>/dev/null
done
touch "$out/DONE"
