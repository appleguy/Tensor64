#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=${1:-/Volumes/NVM/T64-build/haidass-vocab-pipeline-boot-audit-20261228}
rom=haidass_vocab_pipeline.z64
rules=$(python3 -B generate.py Makefile)
build() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hvp "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local test ! -e "$rom"
for stage in host w8 embed guest sc64aux crash_recovery status; do
    case "$stage" in
        status) unit=sdk/common/t64_status.c ;;
        crash_recovery|sc64aux) unit="sdk/$stage.c" ;;
        embed) unit=embed.S ;;
        *) unit=$stage ;;
    esac
    python3 -B generate.py "$unit" | build "$stage"
done
python3 -B carrier.py | fleet-ssh -C "$dest" mac.local 'cat > obj/carrier.bin'
build "$rom" </dev/null
