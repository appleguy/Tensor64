#!/bin/bash
# Cooldown branch of a retro-run checkpoint; shared by review_checkpoint.sh (local fallback) and the RunPod pod (pod_cooldown.sh).
# usage: cooldown.sh CKPT SAVE C CODE MIX TOK ARCH DEVICE [OUT] [TRAINER] [MIX_WEIGHTS]    env: PY (python), CUDA_DEV (GPU index, local only)
#   TRAINER: experiments/t64_quality/train_t64cs_retro.py (D512/16K, default) or train_t64cs_d640.py (D640/8K)
#   resumable latest.pt: continue its data stream and AdamW state, WSD 4e-4 -> 4e-5 over C updates from its own step S;
#   model-only ckpt_step_*.pt: --init-from (fresh AdamW, warmup 1, sampler from the seed). Same mix, trainer and args as
#   run_retro.sh; DEVICE cuda keeps its speed flags, mps drops the CUDA-only ones. Rerunning resumes SAVE.
#   MIX/overlay/ (pod: the live run's uncommitted trainer files over the 6748f8c8 archive) is copied over CODE first;
#   OUT, if given, receives final.pt, cooldown.env, progress.jsonl and train.log.
#   MIX_WEIGHTS (env) overrides the run mix weights, e.g. the instruction-anneal branch over an anneal MIX dir.
set -euo pipefail
CKPT=$1 SAVE=$2 C=$3 CODE=$4 MIX=$5 TOK=$6 ARCH=$7 DEVICE=$8 OUT=${9:-} TRAINER=${10:-experiments/t64_quality/train_t64cs_retro.py}
MIX_WEIGHTS=${11:-}; MIX_WEIGHTS=${MIX_WEIGHTS:-fineweb=0.17,tinystories=0.53,instruct=0.30}
PY=${PY:-python}
mkdir -p "$SAVE"
[ ! -d "$MIX/overlay" ] || cp -R "$MIX/overlay/." "$CODE/"
if [ ! -f "$SAVE/cooldown.env" ]; then
  "$PY" - "$CKPT" "$SAVE" "$C" > "$SAVE/cooldown.env.tmp" <<'PYEOF'
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); out, C = sys.argv[2], int(sys.argv[3])
if 'optimizer' in ck:  # the trainer refuses a resumed schedule change, so pin the new fraction in the branch copy
    S = int(ck['step']); frac = (C - 0.5) / (S + C)  # ceil((S + C) * frac) == C: decay starts exactly at S
    ck['wsd_cooldown_frac'] = frac
    torch.save(ck, out + '/latest.pt')
    print(f'MODE=resume S={S} C={C} STEPS={S + C} FRAC={frac!r} WARMUP=100')
else:
    print(f'MODE=init S=0 C={C} STEPS={C} FRAC=1.0 WARMUP=1')
PYEOF
  mv "$SAVE/cooldown.env.tmp" "$SAVE/cooldown.env"
fi
source "$SAVE/cooldown.env"
INIT_FROM=$CKPT  # init mode loads it; resume loads SAVE/latest.pt first but still needs --init-from set (retro guard)
if [ "$DEVICE" = cuda ]; then
  FLAGS=(--compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact --engram-vector-hash
    --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --step-timing --ckpt-every-minutes 20 --latest-generations 2)
  [ -z "${CUDA_DEV:-}" ] || export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CUDA_DEV
else
  FLAGS=(--moe-fast compact --engram-vector-hash --defer-stats --moe-telemetry-log-only --step-timing)
  export PYTORCH_ENABLE_MPS_FALLBACK=1
fi
if [ ! -f "$SAVE/final.pt" ]; then
  echo "[$(date -u +%FT%TZ)] cooldown mode=$MODE S=$S C=$C steps=$STEPS frac=$FRAC device=$DEVICE" | tee -a "$SAVE/train.log"
  cd "$CODE"
  PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 "$PY" "$TRAINER" \
    --data-dir "$MIX" --save-dir "$SAVE" --tokenizer "$TOK" --arch-file "$ARCH" --init-from "$INIT_FROM" \
    --seed 1996 --steps "$STEPS" --batch-size 16 --seq-len 256 --grad-accum 32 \
    --mix "$MIX_WEIGHTS" --no-persona-eval --device "$DEVICE" \
    --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac "$FRAC" --min-lr-frac 0.1 --warmup "$WARMUP" \
    --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 --qat-start-frac 0 --qat-bits 4 --qat-scale q15 \
    --log-every $(( C < 100 ? 1 : 50 )) --val-every 1000000 --val-seqs 128 --ckpt-every 1000000 \
    --finite-guard abort --moe-dispatch static "${FLAGS[@]}" 2>&1 | tee -a "$SAVE/train.log"
fi
[ -f "$SAVE/final.pt" ] || { echo "cooldown: no final.pt"; exit 1; }
[ -z "$OUT" ] || { mkdir -p "$OUT"; cp "$SAVE/final.pt" "$SAVE/cooldown.env" "$SAVE/progress.jsonl" "$SAVE/train.log" "$OUT/"; }
