#!/bin/bash
# One durable, separately locked shard partition; no retry on unknown effects.
set -u
if [ "$#" -ne 1 ] || [[ ! "$1" =~ ^[1-4]$ ]]; then echo 'usage: qa-worker.sh 1..4' >&2; exit 2; fi
N="$1"; Q=/Volumes/NVM/Tensor64-Private/working/qa-pilot
REPO=/Volumes/NVM/AI_Coding_Projects/Tensor64
BIN=/Volumes/NVM/Tensor64-Private/working/convention_curriculum_factory_v1
PLAN="$Q/shard1-partitions-v1/plan-w$N.json"; ROOT="$Q/shard1-w$N"; STOP="$Q/shard1-STOP"
PY="$Q/receipt-venv-313/bin/python"; TOKEN="$REPO/experiments/g2b_tokenizer/p1_v1/tokenizer.json"
INVOKER="${T64_QA_INVOKER:-nar}"
if [ "$INVOKER" = local ]; then
  ROUTE_PLAN=$(cat "$Q/shard1-local-route") || exit 1
  case "$ROUTE_PLAN" in
    local-deepseek-author/glm-critic|local-sabi-author/glm-critic) ;;
    *) echo "unsupported local route marker: $ROUTE_PLAN" >&2; exit 1 ;;
  esac
  INV_ARGS=(--invoker local --route-plan "$ROUTE_PLAN" --local-pool "$Q/local-slots")
  # Sabi author deployment. qa-pilot/shard1-sabi-profile (lines: base, model, slots) picks the
  # live server when present; otherwise WRX tp2 (8 slots, Tensor64 may use 6).
  if [ -s "$Q/shard1-sabi-profile" ]; then
    { read -r PB; read -r PM; read -r PS; } < "$Q/shard1-sabi-profile"
    export T64_SABI_BASE="$PB" T64_SABI_MODEL="$PM" T64_SABI_SLOTS="$PS"
  fi
  export T64_SABI_BASE="${T64_SABI_BASE:-http://127.0.0.1:19360/v1}"
  export T64_SABI_MODEL="${T64_SABI_MODEL:-wrx80/sabi-llama-tp2}"
  export T64_SABI_SLOTS="${T64_SABI_SLOTS:-6}"
  # Critic mode: qa-pilot/shard1-critic-mode holding "deferred" keeps author drafts and
  # prompt hashes for a later critic pass instead of waiting on the shared GLM slot.
  if [ -s "$Q/shard1-critic-mode" ]; then export T64_QA_CRITIC=$(head -1 "$Q/shard1-critic-mode"); fi
  # Lead source audit: units listed in ops/shard1-lead-skip.tsv are held before any call.
  export T64_QA_SKIP_FILE="$(cd "$(dirname "$0")" && pwd)/shard1-lead-skip.tsv"
  export T64_QA_NOTE_FILE="$(cd "$(dirname "$0")" && pwd)/shard1-lead-notes.tsv"
  # Units redone elsewhere (unit_id<TAB>replacement run root) are left out of this root's export.
  export T64_QA_SUPERSEDED_FILE="$(cd "$(dirname "$0")" && pwd)/shard1-superseded.tsv"
elif [ "$INVOKER" = nar ]; then
  INV_ARGS=(--invoker nar)
else
  echo "invalid factory invoker $INVOKER" >&2; exit 1
fi
mkdir -p "$ROOT" || exit 1
if ! mkdir "$ROOT/worker.lock" 2>/dev/null; then echo 'worker lock exists: inspect before removing' >&2; exit 1; fi
trap 'rmdir "$ROOT/worker.lock"' EXIT
cd "$REPO" || exit 1
# A rejected completed output may be re-entered once to let the current binary
# record its hold. Never loop on an unrecognized/infrastructure Forge failure.
LAST_FORGE_UNIT=""
REMOTE_REFUSAL_START=0
check_unknowns() {
  "$PY" - "$ROOT/run" <<'PYCODE'
import json, sys, subprocess
from pathlib import Path
root = Path(sys.argv[1])
completed = set()
for path in (root/'cursors').glob('*.json'):
    completed.update(json.loads(path.read_bytes()).get('completed_units', []))
report = json.loads((root/'run-report.json').read_bytes())
held = {u['unit_id'] for u in report.get('unit_results', []) if u.get('outcome') == 'held_unknown_effect'} & completed
unknown = [p for p in root.glob('units/*/*/calls/*/intent.json') if not (p.parent/'receipt.json').is_file()]
unsafe = []
for path in unknown:
    command = ['/Volumes/NVM/Tensor64-Private/working/convention_curriculum_factory_v1/factory-nar-v22', 'classify-call', '--call-dir', str(path.parent)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    classification = result.stdout.strip() if result.returncode == 0 else 'unknown_effect'
    print(f'incomplete effect: {path.relative_to(root)} ({classification})')
    if classification not in ('refused_before_start', 'local_retry_held') and path.relative_to(root).parts[1] not in held:
        unsafe.append(path)
if unsafe: raise SystemExit('unheld unknown effects; do not retry')
PYCODE
}
while :; do
  if [ -e "$STOP" ]; then echo 'shared stop set'; exit 0; fi
  BATCH=$(mktemp -d "$ROOT/batch.XXXXXXXX") || exit 1
  echo "factory invocation in $BATCH"
  "$BIN/factory-nar-v22" run --plan-file "$PLAN" --out-root "$ROOT/run" --tokenizer "$TOKEN" --tokenizer-sha256 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c --max-calls 400 --renewable-budget --global-stop "$STOP" "${INV_ARGS[@]}" >"$BATCH/factory.log" 2>&1
  RC=$?
  if [ -e "$STOP" ]; then echo 'shared stop set'; exit 0; fi
  if [ "$RC" -ne 0 ] && ! grep -q 'NAR invocation call budget exhausted (400/400); cursor saved' "$BATCH/factory.log"; then
    if grep -Fq 'refused_before_start: Codex pacing linear allowance exceeded' "$BATCH/factory.log"; then
      check_unknowns || exit 1
      echo 'Codex linear quota pacing: wait at least 15 minutes before new admission'
      for unused in {1..90}; do [ -e "$STOP" ] && { echo 'shared stop set'; exit 0; }; sleep 10; done
      continue
    fi
    if grep -Fq 'refused_before_start: Remote Control not connected' "$BATCH/factory.log"; then
      check_unknowns || exit 1
      if [ "$REMOTE_REFUSAL_START" -eq 0 ]; then REMOTE_REFUSAL_START=$SECONDS; fi
      if [ "$((SECONDS - REMOTE_REFUSAL_START))" -ge 1800 ]; then echo 'Remote Control unavailable for 30 minutes; stopping'; exit 1; fi
      echo 'Remote Control pre-start refusal: wait up to 2 minutes before safe new attempt'
      for unused in {1..12}; do [ -e "$STOP" ] && { echo 'shared stop set'; exit 0; }; sleep 10; done
      continue
    fi
    if grep -Fq 'existing forge.py command failed: exit status 2; stderr="ERROR: ' "$BATCH/factory.log"; then
      check_unknowns || exit 1
      UNIT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("current_unit", ""))' "$ROOT/run/cursors/luna-terra.json") || exit 1
      if [ -n "$UNIT" ] && [ "$UNIT" != "$LAST_FORGE_UNIT" ]; then
        echo "completed Forge rejection on $UNIT; re-enter once to persist hold"
        LAST_FORGE_UNIT="$UNIT"
        continue
      fi
    fi
    echo "factory stopped rc=$RC; inspect $BATCH/factory.log"; exit 1
  fi
  check_unknowns || exit 1
  REMOTE_REFUSAL_START=0
  if [ "$INVOKER" = local ]; then
    "$PY" -m experiments.convention_curriculum_v1.factory_v1.ops.qa_local_native compile --plan "$PLAN" --run-root "$ROOT/run" --out-dir "$BATCH/native" >"$BATCH/compile.log" 2>&1 || { echo "local compile failed; inspect $BATCH/compile.log"; exit 1; }
  else
    "$PY" -m experiments.convention_curriculum_v1.compile_p2_qa_v1 --plan "$PLAN" --run-root "$ROOT/run" --out-dir "$BATCH/native" >"$BATCH/compile.log" 2>&1 || { echo "compile failed; inspect $BATCH/compile.log"; exit 1; }
  fi
  M="$BATCH/native/pilot-manifest.json"; H=$(shasum -a 256 "$M" | awk '{print $1}')
  if [ "$INVOKER" = local ]; then
    "$PY" -m experiments.convention_curriculum_v1.factory_v1.ops.qa_local_native qualify --plan "$PLAN" --run-root "$ROOT/run" --manifest "$M" --manifest-sha256 "$H" --out-dir "$BATCH/qualified" >"$BATCH/qualify.log" 2>&1 || { echo "local qualification failed; inspect $BATCH/qualify.log"; exit 1; }
  else
    "$PY" -m experiments.convention_curriculum_v1.qualify_p2_qa_v1 --plan "$PLAN" --run-root "$ROOT/run" --manifest "$M" --manifest-sha256 "$H" --out-dir "$BATCH/qualified" >"$BATCH/qualify.log" 2>&1 || { echo "qualification failed; inspect $BATCH/qualify.log"; exit 1; }
  fi
  "$BIN/qa-count" "$BATCH/qualified" > "$BATCH/count.json" || exit 1
  LABELS=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["unique_assistant_eos_labels"])' "$BATCH/count.json") || exit 1
  echo "worker $N unique labels=$LABELS target=62500"
  if [ "$LABELS" -ge 62500 ]; then echo 'target reached'; exit 0; fi
  if [ "$RC" -eq 0 ]; then echo 'plan exhausted'; exit 0; fi
done
