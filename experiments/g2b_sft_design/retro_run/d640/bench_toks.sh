#!/bin/bash
# Same-device compiled tok/s: D512 16K (run_retro.sh geometry) vs D640 8K (fe2f7fd4 primary), retro-run step flags, random init.
# COMPILE=off on MPS: torch 2.14.1 Inductor Metal codegen fails (SyntaxError in generated kernel), so the Mac ratio is eager vs eager.
# usage: bench_toks.sh OUT_DIR [device=mps] [steps=40]   (Mac Pro M2 Ultra; repo = this worktree; data = cap41 16k/8k shards)
set -euo pipefail
OUT=$1; DEV=${2:-mps}; STEPS=${3:-40}
REPO=${REPO:-$(cd "$(dirname "$0")/../../../.." && pwd)}   # needs --g2b-diagnostic-screen (b-913l.4.1 trainer)
PY=${PY:-/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python}
SH=/Volumes/NVM/Tensor64-Private/working/cap41-shards
D512_ARCH=${D512_ARCH:?g2b-prod-frozen/architecture.json}; D512_TOK=${D512_TOK:?g2b-prod-frozen/tokenizer.json}
D640_DIR=/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen
export PYTHONPATH=$REPO PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
cd "$REPO"; mkdir -p "$OUT"
run() { # name data tok arch
  rm -rf "$OUT/$1"
  "$PY" -m experiments.t64_quality.train_t64cs --data-dir "$2" --tokenizer "$3" --arch-file "$4" --save-dir "$OUT/$1" \
    --no-resume --seed 1996 --steps "$STEPS" --batch-size 16 --seq-len 256 --grad-accum 8 --mix fineweb=1 --no-persona-eval --device "$DEV" \
    --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 10 --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 \
    --qat-start-frac 0 --qat-bits 4 --qat-scale q15 --log-every 5 --val-every 1000000 --ckpt-every 1000000 --finite-guard abort --step-timing \
    --compile ${COMPILE:-model} --moe-fast compact --engram-vector-hash --defer-stats --moe-telemetry-log-only --moe-dispatch static --g2b-diagnostic-screen \
    > "$OUT/$1.log" 2>&1
}
run d512_16k "$SH/16k" "$D512_TOK" "$D512_ARCH"
run d640_8k "$SH/8k" "$D640_DIR/tokenizer.json" "$D640_DIR/architecture.json"            # console layout: 8 q heads (attn 512)
run d640_8k_h10 "$SH/8k" "$D640_DIR/tokenizer.json" "$D640_DIR/arch_cap41_p8_h10.json"   # cap41 P8: 10 q heads
"$PY" - "$OUT" <<'E'
import json, sys, statistics
out = sys.argv[1]; r = {}
for n in ("d512_16k", "d640_8k", "d640_8k_h10"):
    rows = [json.loads(l) for l in open(f"{out}/{n}/progress.jsonl") if l.startswith("{")]
    t = [x["tok_s"] for x in rows if "tok_s" in x][2:]   # drop compile/warmup windows
    r[n] = statistics.median(t)
for n in ("d640_8k", "d640_8k_h10"):
    ratio = r[n] / r["d512_16k"]; tps = 45500 * ratio
    r[n + "_proj"] = {"ratio": ratio, "proj_3090_tok_s": tps, "hours": {f"{b}B": b * 1e9 / tps / 3600 for b in (2, 4, 6.5)}}
json.dump(r, open(f"{out}/bench.json", "w"), indent=1); print(json.dumps(r, indent=1))
E
