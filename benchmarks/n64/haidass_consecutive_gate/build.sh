#!/usr/bin/env bash
# A source stream per stage. The target refuses to change a linked image.
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-consecutive-gate-20261228
rom=haidass_consecutive_gate.z64
hcg_source() {
    PYTHONPATH=.:/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
hcg_make() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hcg "$rules" "$1"
}
rules=$(hcg_source rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local test ! -e "$rom"
for stage in host pd prep pair mb embed guest sc64aux crash_recovery status; do
    case "$stage" in
        status) unit=sdk/common/t64_status.c ;;
        crash_recovery|sc64aux) unit="sdk/$stage.c" ;;
        *) unit=$stage ;;
    esac
    hcg_source "$unit" | hcg_make "$stage"
done
hcg_make "$rom" </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.169
