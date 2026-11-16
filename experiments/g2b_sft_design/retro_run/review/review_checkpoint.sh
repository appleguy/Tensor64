#!/bin/bash
# Review one checkpoint of the b-913l.8 retro run: cooldown branch -> G3 export -> cg_run_b.sh NLL -> t75 answers -> owner pack
# [-> posttrain.sh -> second pack]. usage: review_checkpoint.sh <ckpt> <tokens>     <tokens>: 250M, 1B, 2B ... (review-<tokens>/)
#   From the Mac Pro (normal use): REVIEW_HOST=m5max|wrx80 review_checkpoint.sh <ckpt> <tokens>. The cooldown runs on a RunPod
#   4090 (pod_cooldown.sh; <ckpt> local or wrx80:/path) unless COOLDOWN_ON=host (the review host's own GPU/MPS; <ckpt> on that
#   host). Export, scoring and answers run on REVIEW_HOST's CPU; the pack lands in $PACK_ROOT/review-<tokens>/.
# env: LAST_REVIEW_TOKENS (0)  cooldown = ceil(15% x (tokens - last) / 131072) updates; COOLDOWN_STEPS overrides (dry run)
#      POD_EXECUTE=1, WATCH_CMD  see pod_cooldown.sh;  NO_COOLDOWN=1  score <ckpt> as-is (81bf07a6 baseline)
#      ONLY_COOLDOWN=1  stop after the cooldown;  AFTER_COOLDOWN  command run once the host cooldown's final.pt exists
#      POSTTRAIN  post-training script (default: experiments/g2b_sft_design/posttrain/posttrain.sh when it exists), called as
#      posttrain.sh <cooled final.pt> <out dir> and expected to leave <out dir>/final.pt; its pack is review-<tokens>-post/.
#      BRANCH=anneal  instruction-anneal cooldown (same length, ANNEAL_MIX dir + ANNEAL_WEIGHTS from the profile: half
#      instruction data, half run mix) into review-<tokens>-anneal (pack: review-<tokens>[/d640]/anneal/).
#      NO_POSTTRAIN=1 skips it;  HOST_PROFILE wrx80|m5max (D512/16K) or wrx80-d640|m5max-d640 (D640/8K); default from hostname.
#      The profile sets TOK/ARCH and their pins TOK_SHA/ARCH_SHA, TRAINER, MIX, code trees and POD_INPUTS.
#      REVIEW_CPU_LOCK  per-host lock serializing the CPU score+answers stage (default ~/.cache/t64-review-cpu.lock; none = off)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=$1 LABEL=$2
PACK_ROOT=${PACK_ROOT:-/Volumes/NVM/Tensor64-Private/results/b-913l8-retro}
cooldown_updates() {
  [ -z "${COOLDOWN_STEPS:-}" ] && python3 -c 'import math,sys; s=sys.argv[1].upper(); m={"K":1e3,"M":1e6,"B":1e9}
now=int(float(s[:-1])*m[s[-1]]) if s[-1] in m else int(s); print(math.ceil(0.15*(now-int(sys.argv[2]))/131072))' "$LABEL" "${LAST_REVIEW_TOKENS:-0}" \
  || echo "$COOLDOWN_STEPS"
}

if [ -n "${REVIEW_HOST:-}" ]; then
  H=${REVIEW_HOST}; P=${HOST_PROFILE:-$([ "$H" = wrx80 ] && echo wrx80 || echo m5max)}; RB=b913l8-review-bin/$LABEL
  REPO=$(cd "$HERE/../../../.." && pwd); PT=${POSTTRAIN:-$REPO/experiments/g2b_sft_design/posttrain/posttrain.sh}
  ssh -o BatchMode=yes "$H" "mkdir -p $RB/hosts $RB/data"
  scp -q "$HERE"/review_checkpoint.sh "$HERE"/cooldown.sh "$HERE"/cg_run_b.sh "$HERE"/review_pack.py "$HERE"/export_ckpt.py "$HERE"/resume_live.sh "$H:$RB/"
  [ ! -f "$HERE/baseline_81bf07a6_nll.json" ] || scp -q "$HERE/baseline_81bf07a6_nll.json" "$H:$RB/"
  [ -z "${NO_POSTTRAIN:-}" ] && [ -f "$PT" ] && scp -q "$PT" "$H:$RB/posttrain.sh"
  scp -q "$HERE"/hosts/*.env "$H:$RB/hosts/"
  rsync -q --chmod=F644 "$REPO/experiments/g2b_evaluation_v1/gate_panel.jsonl" /Volumes/NVM/Tensor64-Private/results/b-913l3-cond-gap/heldout200.jsonl \
    /Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1/panel391.jsonl "$H:$RB/data/"
  W=$(ssh -o BatchMode=yes "$H" "source $RB/hosts/$P.env; echo \$WORK")
  SUB=$(source "$HERE/hosts/$P.env"; echo "${PACK_SUB:-}")  # D640 packs go to review-<tokens>/d640/, next to D512
  SRC_SHA=
  if [ -z "${NO_COOLDOWN:-}" ] && [ "${COOLDOWN_ON:-pod}" = pod ]; then
    PI=$(source "$HERE/hosts/$P.env"; echo "${POD_INPUTS:-}")
    read -r R SRC < <(POD_INPUTS=$PI BRANCH=${BRANCH:-} bash "$HERE/pod_cooldown.sh" "$CKPT" "$LABEL" "$(cooldown_updates)")
    SRC_SHA=$(shasum -a 256 "$SRC" | cut -d' ' -f1)
    RD=$W/review-$LABEL${BRANCH:+-$BRANCH}/cooldown; ssh -o BatchMode=yes "$H" "mkdir -p $RD"
    scp -q "$R/final.pt" "$R/cooldown.env" "$R/progress.jsonl" "$R/train.log" "$H:$RD/"
  fi
  ssh -o BatchMode=yes "$H" "HOST_PROFILE=$P SRC_SHA=$SRC_SHA LAST_REVIEW_TOKENS=${LAST_REVIEW_TOKENS:-0} COOLDOWN_STEPS=${COOLDOWN_STEPS:-} NO_COOLDOWN=${NO_COOLDOWN:-} ONLY_COOLDOWN=${ONLY_COOLDOWN:-} NO_POSTTRAIN=${NO_POSTTRAIN:-} BRANCH=${BRANCH:-} AFTER_COOLDOWN=$(printf %q "${AFTER_COOLDOWN:-}") bash $RB/review_checkpoint.sh '$CKPT' '$LABEL'"
  [ -z "${ONLY_COOLDOWN:-}" ] || exit 0
  for L in "$LABEL${BRANCH:+-$BRANCH}" "$LABEL${BRANCH:+-$BRANCH}-post"; do
    ssh -o BatchMode=yes "$H" "test -f $W/review-$L/answers.md" || continue
    PD=$PACK_ROOT/review-$LABEL${SUB:+/$SUB}${BRANCH:+/$BRANCH}; [ "$L" = "${L%-post}" ] || PD=$PD/post; mkdir -p "$PD"
    rsync -a --exclude cooldown/ --exclude export/ --exclude posttrain/ --exclude d640/ --exclude anneal/ --exclude post/ "$H:$W/review-$L/" "$PD/"
    echo "pack: $PD/answers.md"
  done
  exit 0
fi

P=${HOST_PROFILE:-$(case $(hostname -s) in *wrx80*|*WRX80*) echo wrx80;; *) echo m5max;; esac)}
source "$HERE/hosts/$P.env"
DATA=${DATA:-$HERE/data} CODE_EXPORT=${CODE_EXPORT:-$CODE_SFT} TRAINER=${TRAINER:-experiments/t64_quality/train_t64cs_retro.py}
D=$WORK/review-$LABEL${BRANCH:+-$BRANCH}; mkdir -p "$D"
if [ "${BRANCH:-}" = anneal ]; then [ -n "${ANNEAL_MIX:-}" ] || { echo "profile $P has no ANNEAL_MIX"; exit 1; }; MIX=$ANNEAL_MIX; export MIX_WEIGHTS=$ANNEAL_WEIGHTS; fi
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$D/review.log"; }
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
log "start $P ckpt=$CKPT label=$LABEL"

[ -f "$D/sets/fixed95.jsonl" ] || "$PY" "$HERE/review_pack.py" sets --heldout200 "$DATA/heldout200.jsonl" --panel391 "$DATA/panel391.jsonl" --out "$D/sets"

if [ -n "${NO_COOLDOWN:-}" ]; then
  MODEL=$CKPT CD_DESC="none; the checkpoint is scored as-is"
else
  CDS=$D/cooldown
  if [ ! -f "$CDS/final.pt" ]; then  # pod results are copied here by the driver; otherwise cool down on this host
    C=$(cooldown_updates); log "cooldown on $P ($TRAIN_DEVICE): $C updates"
    PY=$PY CUDA_DEV=${CUDA_DEV:-} bash "$HERE/cooldown.sh" "$CKPT" "$CDS" "$C" "$CODE_TRAIN" "$MIX" "$TOK" "$ARCH" "$TRAIN_DEVICE" "" "$TRAINER" "${MIX_WEIGHTS:-}" > "$CDS.log" 2>&1 \
      || { log "FAIL cooldown (see $CDS.log)"; exit 1; }
  fi
  source "$CDS/cooldown.env"
  MODEL=$CDS/final.pt CD_DESC="$C updates ($((C * 131072)) tokens), WSD 4e-4 to 4e-5, mode $MODE from step $S, same mix and trainer"
  if [ -n "${AFTER_COOLDOWN:-}" ] && [ ! -f "$CDS/after_cooldown.done" ]; then  # e.g. relaunch a paused live run
    log "after-cooldown: $AFTER_COOLDOWN"; bash -c "$AFTER_COOLDOWN"; touch "$CDS/after_cooldown.done"
  fi
fi
[ -z "${ONLY_COOLDOWN:-}" ] || { log "ONLY_COOLDOWN: stop after $MODEL"; exit 0; }
SRC_SHA=${SRC_SHA:-$(sha "$CKPT")}
SHA=$(sha "$MODEL")
printf '{"source": "%s", "source_sha": "%s", "model": "%s", "model_sha": "%s", "cooldown": "%s", "host": "%s"}\n' \
  "$CKPT" "$SRC_SHA" "$MODEL" "$SHA" "$CD_DESC" "$P" > "$D/meta.json"

EXP=$D/export
if [ ! -f "$EXP/manifest.json" ]; then
  log "export $SHA"
  ( cd "$CODE_EXPORT"; CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE_EXPORT PYTHONDONTWRITEBYTECODE=1 "$PY" "$HERE/export_ckpt.py" \
      --checkpoint "$MODEL" --checkpoint-sha "$SHA" --architecture "$ARCH" --architecture-sha "$ARCH_SHA" \
      --tokenizer "$TOK" --tokenizer-sha "$TOK_SHA" --out "$EXP" ) > "$D/export.log" 2>&1
fi

HALF=$(( THREADS / 2 ))
# One checkpoint's CPU score+answers stage at a time per host (b-mttxj; M5 thermal target). The lock is held on fd 9 until
# both stages exit; the child processes inherit it, so a killed parent cannot let a second pack overlap its orphans.
CPU_LOCK=${REVIEW_CPU_LOCK:-$HOME/.cache/t64-review-cpu.lock}
if [ "$CPU_LOCK" != none ]; then
  mkdir -p "$(dirname "$CPU_LOCK")"; exec 9<>"$CPU_LOCK"
  log "waiting for CPU stage lock $CPU_LOCK"; lockf -k /dev/fd/9; log "CPU stage lock held"
fi
if ! grep -q '"train"' "$D/score/summary.json" 2>/dev/null; then
  log "score (cg_run_b.sh: panel391 + fixed95; heldout200 is their subset)"
  PY=$PY CODE_SFT=$CODE_SFT SQ=$SQ TOK=$TOK THREADS=$HALF bash "$HERE/cg_run_b.sh" "$D/score" "$MODEL" "$EXP" "$D/sets/panel391_ids.jsonl" "$D/sets/fixed95.jsonl" > "$D/score.log" 2>&1 &
fi
if [ ! -f "$D/answers/answers.jsonl" ]; then
  log "answers (t75, 20 G2-B review prompts + fixed95)"
  ( cd "$CODE_SFT"; CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE_SFT PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$HALF "$PY" "$HERE/review_pack.py" answers \
      --ckpt "$MODEL" --export "$EXP" --tokenizer "$TOK" --gate "$DATA/gate_panel.jsonl" --fixed95 "$D/sets/fixed95.jsonl" \
      --out "$D/answers" --threads $HALF ) > "$D/answers.log" 2>&1 &
fi
wait
[ "$CPU_LOCK" = none ] || exec 9>&-
grep -q '"train"' "$D/score/summary.json" && [ -f "$D/answers/answers.jsonl" ] || { log "FAIL score/answers (see score.log, answers.log)"; exit 1; }

"$PY" "$HERE/review_pack.py" pack --label "$LABEL" --ckpt-sha "$SHA" --score "$D/score" --answers "$D/answers" \
  --baseline "$HERE/baseline_81bf07a6_nll.json" --meta "$D/meta.json" --out "$D/answers.md" --nll-out "$D/nll.json"
log "done $D/answers.md"

PT=${POSTTRAIN:-$HERE/posttrain.sh}
if [ -z "${NO_COOLDOWN:-}${NO_POSTTRAIN:-}" ] && [ -f "$PT" ]; then
  [ -f "$D/posttrain/final.pt" ] || { log "posttrain $PT"; bash "$PT" "$MODEL" "$D/posttrain" > "$D/posttrain.log" 2>&1 || true; }
  [ -f "$D/posttrain/final.pt" ] || { log "FAIL posttrain: no $D/posttrain/final.pt (see posttrain.log)"; exit 1; }
  NO_COOLDOWN=1 NO_POSTTRAIN=1 BRANCH= SRC_SHA=$SHA HOST_PROFILE=$P bash "$0" "$D/posttrain/final.pt" "$LABEL${BRANCH:+-$BRANCH}-post"
fi
