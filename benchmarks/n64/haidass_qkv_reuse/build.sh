#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-qkv-reuse-20261228
hqr_source() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
hqr_compile() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hqr "$rules" "$1"
}
rules=$(hqr_source rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local 'test ! -e haidass_qkv_reuse.z64'
for target in host pc pd mb embed guest; do
    hqr_source "$target" | hqr_compile "$target"
done
hqr_source sdk/sc64aux.c | hqr_compile sc64aux
hqr_source sdk/crash_recovery.c | hqr_compile crash_recovery
hqr_source sdk/common/t64_status.c | hqr_compile status
hqr_compile haidass_qkv_reuse.z64 </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.102
