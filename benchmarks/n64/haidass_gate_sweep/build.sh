#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rom=haidass_gate_sweep.z64
dir=/Volumes/NVM/T64-build/haidass-gate-sweep-20261228
gate_source() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
gate_target() {
    fleet-ssh -C "$dir" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hgs "$rules" "$1"
}
rules=$(gate_source rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dir/obj"
fleet-ssh -C "$dir" mac.local test ! -e "$rom"
for stage in host pd prep pair mb embed guest; do
    gate_source "$stage" | gate_target "$stage"
done
gate_source sdk/sc64aux.c | gate_target sc64aux
gate_source sdk/crash_recovery.c | gate_target crash_recovery
gate_source sdk/common/t64_status.c | gate_target status
gate_target "$rom" </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.147
