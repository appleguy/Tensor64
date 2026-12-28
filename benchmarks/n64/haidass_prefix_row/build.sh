#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-prefix-row-20261228
hpr_render_source() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
hpr_make_component() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hpr "$rules" "$1"
}
rules=$(hpr_render_source rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local 'test ! -e haidass_prefix_row.z64'
for component in host wb embed guest; do
    hpr_render_source "$component" | hpr_make_component "$component"
done
hpr_render_source sdk/sc64aux.c | hpr_make_component sc64aux
hpr_render_source sdk/crash_recovery.c | hpr_make_component crash_recovery
hpr_render_source sdk/common/t64_status.c | hpr_make_component status
hpr_make_component haidass_prefix_row.z64 </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.89
