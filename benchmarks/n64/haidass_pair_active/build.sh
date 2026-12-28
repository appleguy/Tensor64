#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rom=haidass_pair_active.z64
dir=/Volumes/NVM/T64-build/haidass-pair-active-20261228
hra_stream() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
hra_target() {
    fleet-ssh -C "$dir" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hra "$rules" "$1"
}
rules=$(hra_stream rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dir/obj"
fleet-ssh -C "$dir" mac.local test ! -e "$rom"
for stage in host pd pair embed guest; do
    hra_stream "$stage" | hra_target "$stage"
done
hra_stream sdk/sc64aux.c | hra_target sc64aux
hra_stream sdk/crash_recovery.c | hra_target crash_recovery
hra_stream sdk/common/t64_status.c | hra_target status
hra_target "$rom" </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.130
