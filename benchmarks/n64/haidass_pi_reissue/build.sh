#!/usr/bin/env bash
# Only host and linker products persist on mac.local. A sealed guest is immutable.
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-pi-reissue-20261228
rom=haidass_pi_reissue.z64
rules=$(cat Makefile)
hpi_make() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hpi "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local test ! -e "$rom"
for stage in host batch embed guest sc64aux crash_recovery status; do
    case "$stage" in
        status) unit=sdk/common/t64_status.c ;;
        crash_recovery|sc64aux) unit="sdk/$stage.c" ;;
        embed) cat embed.S | hpi_make embed; continue ;;
        *) unit=$stage ;;
    esac
    python3 -B generate.py "$unit" | hpi_make "$stage"
done
hpi_make "$rom" </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203
