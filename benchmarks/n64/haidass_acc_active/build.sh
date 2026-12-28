#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-acc-active-20261228
generate_hap() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps \
        /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
build_hap_component() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hap "$rules" "$1"
}
rules=$(generate_hap rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local 'test ! -e haidass_acc_active.z64'
for source in host wa wb embed guest; do
    generate_hap "$source" | build_hap_component "$source"
done
generate_hap sdk/sc64aux.c | build_hap_component sc64aux
generate_hap sdk/crash_recovery.c | build_hap_component crash_recovery
generate_hap sdk/common/t64_status.c | build_hap_component status
build_hap_component haidass_acc_active.z64 </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.75
