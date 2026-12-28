#!/usr/bin/env bash
# The sealed ROM and its linked evidence remain in the Mac Pro build directory.
set -euo pipefail
cd "$(dirname "$0")"
dest=${1:-/Volumes/NVM/T64-build/haidass-vocab-window-sealed-20261228}
rom=haidass_vocab_window.z64
rules=$(cat Makefile)
hvw_make() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hvw "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local test ! -e "$rom"
for stage in host w8 embed guest sc64aux crash_recovery status; do
    case "$stage" in
        status) unit=sdk/common/t64_status.c ;;
        crash_recovery|sc64aux) unit="sdk/$stage.c" ;;
        embed) hvw_make embed <embed.S; continue ;;
        *) unit=$stage ;;
    esac
    python3 -B generate.py "$unit" | hvw_make "$stage"
done
python3 -B carrier.py | fleet-ssh -C "$dest" mac.local 'cat > obj/carrier.bin'
hvw_make "$rom" </dev/null
