#!/bin/bash
# Restart only after the prior session has ended and all unknown effects are held.
set -eu
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [[ ! "$1" =~ ^[1-4]$ ]] || { [ "$#" -eq 2 ] && [ "$2" != "--hold-unknown" ]; }; then echo 'usage: shard1-restart.sh 1..4 [--hold-unknown]' >&2; exit 2; fi
HOLD=${2:-}
N="$1"; Q=/Volumes/NVM/Tensor64-Private/working/qa-pilot
ROOT="$Q/shard1-w$N"; RUN="$ROOT/run"; STOP="$Q/shard1-STOP"
PY="$Q/receipt-venv-313/bin/python"; SESSION="qa-shard1-w$N"
WORKER=/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/convention_curriculum_v1/factory_v1/ops/qa-worker.sh
if [ -e "$STOP" ]; then echo 'shared stop set; do not restart' >&2; exit 1; fi
if ! mkdir "$ROOT/restart.lock" 2>/dev/null; then echo 'restart lock exists or worker root missing' >&2; exit 1; fi
trap 'rmdir "$ROOT/restart.lock"' EXIT
if tmux has-session -t "$SESSION" 2>/dev/null; then echo 'worker session already exists' >&2; exit 1; fi
if [ -e "$ROOT/worker.lock" ]; then echo 'worker lock exists; verify no process before manual intervention' >&2; exit 1; fi
"$PY" - "$RUN" "$HOLD" "$Q" "$N" <<'PY'
import json, sys, subprocess
from pathlib import Path
root = Path(sys.argv[1])
if not root.is_dir():
    raise SystemExit('run root missing')
unknown = sorted(p for p in root.glob('units/*/*/calls/*/intent.json') if not (p.parent/'receipt.json').is_file())
completed = set()
for path in (root/'cursors').glob('*.json'):
    completed.update(json.loads(path.read_bytes()).get('completed_units', []))
report_path = root/'run-report.json'
report = json.loads(report_path.read_bytes()) if report_path.is_file() else {}
held = {row['unit_id'] for row in report.get('unit_results', []) if row.get('outcome') == 'held_unknown_effect'} & completed
unsafe = []
for path in unknown:
    rel = path.relative_to(root)
    unit = rel.parts[1]
    binary = '/Volumes/NVM/Tensor64-Private/working/convention_curriculum_factory_v1/factory-nar-v20'
    classed = subprocess.run([binary, 'classify-call', '--call-dir', str(path.parent)], capture_output=True, text=True, check=False)
    classification = classed.stdout.strip() if classed.returncode == 0 else 'unknown_effect'
    allowed = unit in held or classification in ('refused_before_start', 'local_retry_held')
    print(f'incomplete intent: {rel} ({classification}; {"explicitly held" if unit in held else "unheld"})')
    if not allowed:
        unsafe.append(rel)
if unsafe:
    if sys.argv[2] != '--hold-unknown':
        raise SystemExit('unheld unknown effects: refusing restart; do not replay')
    units = {p.parts[1] for p in unsafe}
    cursors = [json.loads(p.read_bytes()) for p in (root/'cursors').glob('*.json')]
    current = {c.get('current_unit') for c in cursors if c.get('current_unit')}
    if units != current or len(units) != 1:
        raise SystemExit('unknown effects do not match the sole active cursor; refusing unsafe partial hold')
    unit = next(iter(units))
    q, n = Path(sys.argv[3]), sys.argv[4]
    result = subprocess.run([binary, 'run', '--plan-file', str(q/'shard1-partitions-v1'/f'plan-w{n}.json'),
        '--out-root', str(root), '--renewable-budget', '--max-calls', '400',
        '--hold-unknown-unit', unit, '--hold-only'], stdout=subprocess.DEVNULL, check=False)
    if result.returncode:
        raise SystemExit('hold failed; refusing restart')
    report = json.loads(report_path.read_bytes())
    records = [r for r in report.get('unit_results', []) if r.get('unit_id') == unit and r.get('outcome') == 'held_unknown_effect']
    recorded = {e.get('intent_path') for r in records for e in r.get('unknown_effects', [])}
    completed = {u for p in (root/'cursors').glob('*.json') for u in json.loads(p.read_bytes()).get('completed_units', [])}
    if not {str(p) for p in unsafe}.issubset(recorded) or unit not in completed:
        raise SystemExit('hold verification failed; refusing restart')
    print(f'explicitly held {unit}, preserving {len(unsafe)} unknown intents; no replay')
print(f'checked incomplete effects: {len(unknown)}; all held or refused before start')
PY
# Recheck immediately before launch; the worker itself acquires its durable lock.
if [ -e "$STOP" ] || tmux has-session -t "$SESSION" 2>/dev/null || [ -e "$ROOT/worker.lock" ]; then echo 'stop or concurrent worker appeared' >&2; exit 1; fi
if [ -f "$Q/shard1-local-route" ]; then
  tmux new-session -d -s "$SESSION" "exec env T64_QA_INVOKER=local $WORKER $N >> $Q/shard1-logs/w$N.log 2>&1"
else
  tmux new-session -d -s "$SESSION" "exec $WORKER $N >> $Q/shard1-logs/w$N.log 2>&1"
fi
echo "started $SESSION"
