#!/bin/sh
# Native cross-build; no SC64, no emulator and no user home scratch.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../../.." && pwd)
SCRATCH='/Volumes/NVM/AI Agent Runtime/tmp/sol7/timing_guest'
LINK="$HERE/sol7_timing_link"
cd "$ROOT"
./scripts/check_upstream_main_only.sh
mkdir -p "$SCRATCH"
if [ -e "$LINK" ] || [ -L "$LINK" ]; then
    echo "SOL7 full build link occupied; refusing to replace it" >&2
    exit 1
fi
ln -s "$SCRATCH" "$LINK"
trap 'rm -f "$LINK"' EXIT HUP INT TERM
N64_INST="$HOME/.local/share/n64-toolchain"
PATH="$N64_INST/bin:$PATH"
export N64_INST PATH
make -C "$HERE" -f Makefile.timing -j2 all BUILD_DIR=sol7_timing_link
shasum -a 256 "$SCRATCH/sol7a_timing_guest.elf" "$SCRATCH/sol7a_timing_guest.z64" "$SCRATCH/rsp_sol7a_full_matrix.elf"
