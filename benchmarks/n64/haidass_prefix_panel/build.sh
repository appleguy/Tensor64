#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-prefix-panel-20261228
hpn_expand() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B generate.py "$1"
}
hpn_build() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hpn "$rules" "$1"
}
rules=$(hpn_expand rules)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local 'test ! -e haidass_prefix_panel.z64'
for part in host pa pb pc pd embed guest; do
    hpn_expand "$part" | hpn_build "$part"
done
hpn_expand sdk/sc64aux.c | hpn_build sc64aux
hpn_expand sdk/crash_recovery.c | hpn_build crash_recovery
hpn_expand sdk/common/t64_status.c | hpn_build status
hpn_build haidass_prefix_panel.z64 </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.92
