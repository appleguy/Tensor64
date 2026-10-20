#!/bin/sh
# Build-only SOL7-A guest; no console or emulator access.
# Artifacts remain under NVM scratch, never in the repository.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../../.." && pwd)
SCRATCH='/Volumes/NVM/AI Agent Runtime/tmp/sol7/guest'
LINK="$HERE/sol7_build_link"
cd "$ROOT"
./scripts/check_upstream_main_only.sh
[ -d "$SCRATCH" ] || mkdir -p "$SCRATCH"
if [ -L "$LINK" ]; then
    ACTUAL=$(readlink "$LINK")
    [ "$ACTUAL" = "$SCRATCH" ] || { echo "Unexpected SOL7 scratch link" >&2; exit 1; }
    echo "Refusing concurrent SOL7 build: link already exists" >&2
    exit 1
elif [ -e "$LINK" ]; then
    echo "SOL7 build link path occupied" >&2
    exit 1
fi
ln -s "$SCRATCH" "$LINK"
trap 'rm -f "$LINK"' EXIT HUP INT TERM
N64_INST="$HOME/.local/share/n64-toolchain"
export N64_INST
PATH="$N64_INST/bin:$PATH"
export PATH
make -C "$HERE" -j2 all BUILD_DIR=sol7_build_link
shasum -a 256 "$SCRATCH/sol7a_guest.elf" "$SCRATCH/sol7a_guest.z64" "$SCRATCH/rsp_sol7a_affine_raw_tile.elf"
