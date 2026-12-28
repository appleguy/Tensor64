#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-h6-window-20261228-r2
rom=haidass_h6_window.z64
rules=$(python3 -B emit.py Makefile)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local test ! -e "$rom"
compile_stream() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' h6w "$rules" "$1"
}
for stage in host w8 guest embed sc64aux crash_recovery status; do
    case "$stage" in
        status) source=sdk/common/t64_status.c ;;
        sc64aux|crash_recovery) source="sdk/$stage.c" ;;
        embed) source=embed.S ;;
        *) source=$stage ;;
    esac
    python3 -B emit.py "$source" | compile_stream "$stage"
done
fleet-ssh -C "$dest" mac.local 'obj/host carrier > obj/carrier.bin'
compile_stream "$rom" </dev/null
fleet-ssh -C "$dest" mac.local 'python3 -B -' <<'PY'
from pathlib import Path

rom = Path("haidass_h6_window.z64").read_bytes()
carrier = Path("obj/carrier.bin").read_bytes()
assert rom[0x81000:0x81000 + len(carrier)] == carrier, "carrier origin"
print(f"verified carrier [0x81000,0x{0x81000 + len(carrier):x})")
PY
