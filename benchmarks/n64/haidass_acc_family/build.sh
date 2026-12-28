#!/usr/bin/env bash
# Compile in place on the Mac Pro. Source and rules only cross through stdin/argv.
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-acc-family-20261228
compile_haf() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' haf "$rules" "$1"
}
emit_haf() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps \
      /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
rules=$(emit_haf rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local 'test ! -e haidass_acc_family.z64'
for part in host wa wb ma mb la lb embed guest; do
    emit_haf "$part" | compile_haf "$part"
done
emit_haf sdk/sc64aux.c | compile_haf sc64aux
emit_haf sdk/crash_recovery.c | compile_haf crash_recovery
emit_haf sdk/common/t64_status.c | compile_haf status
compile_haf haidass_acc_family.z64 </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.67
