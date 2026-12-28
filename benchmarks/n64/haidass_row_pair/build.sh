#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=/Volumes/NVM/T64-build/haidass-row-pair-20261228
hrp_emit() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
hrp_make() {
    fleet-ssh -C "$out" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hrp "$makefile" "$1"
}
makefile=$(hrp_emit rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$out/obj"
fleet-ssh -C "$out" mac.local 'test ! -e haidass_row_pair.z64'
for target in host pd prep pair embed guest; do
    hrp_emit "$target" | hrp_make "$target"
done
hrp_emit sdk/sc64aux.c | hrp_make sc64aux
hrp_emit sdk/crash_recovery.c | hrp_make crash_recovery
hrp_emit sdk/common/t64_status.c | hrp_make status
hrp_make haidass_row_pair.z64 </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.116
