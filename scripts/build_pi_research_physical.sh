#!/bin/zsh
set -euo pipefail

ROOT_DIR="${0:A:h:h}"
cd "$ROOT_DIR"
./scripts/check_upstream_main_only.sh

if (( $# < 1 || $# > 2 )); then
  print -u2 "usage: $0 <scope: 0|1|2|3> [output-dir]"
  exit 2
fi

SCOPE="$1"
case "$SCOPE" in
  0)
    REVISION=2
    SCOPE_MARKER="scope=rdram_destination_edge+transaction_scale"
    ;;
  1)
    REVISION=3
    SCOPE_MARKER="scope=sc64_source_row"
    ;;
  2)
    REVISION=4
    SCOPE_MARKER="scope=sc64_source_decode_64k"
    ;;
  3)
    REVISION=5
    SCOPE_MARKER="scope=transaction_alignment_repeat"
    ;;
  *)
    print -u2 "unsupported PI research scope: $SCOPE"
    exit 2
    ;;
esac

N64_INST="${N64_INST:-$HOME/.local/share/n64-toolchain}"
export N64_INST
export PATH="$N64_INST/bin:$PATH"

OUT_DIR="${2:-$ROOT_DIR/dist/pi-research-physical/rev$REVISION}"
T64_WORK="${T64_WORK:-/Volumes/NVM/AI Coding Projects/Tensor64-work}"
BUILD_DIR="${T64_PI_RESEARCH_BUILD_DIR:-$T64_WORK/n64build/n64build_pi_research_rev${REVISION}_physical}"
ROM_TARGET="pi_research_rev${REVISION}_physical"
ROM_NAME="PI-Research-Rev${REVISION}-PI5-7-15-1.z64"
ELF_NAME="PI-Research-Rev${REVISION}-PI5-7-15-1.elf"

mkdir -p "$OUT_DIR"
test -x "$N64_INST/bin/n64tool"

./scripts/check_upstream_main_only.sh
GIT_HEAD=$(git rev-parse HEAD)
./scripts/check_upstream_main_only.sh
if git diff --quiet; then
  GIT_DIRTY=0
else
  GIT_DIRTY=1
fi
ROM_BUILD_ID="t64rom1:${GIT_HEAD[1,24]}"

# Use a unique ROM_TARGET. BUILD_DIR alone does not isolate libdragon's final
# repository-root .z64 target and can otherwise reuse a newer unrelated ROM.
./scripts/check_upstream_main_only.sh
make -C "$ROOT_DIR/benchmarks/n64" -j4 \
  ROM_TARGET="$ROM_TARGET" \
  BUILD_DIR="$BUILD_DIR" \
  MODEL_HARDWARE_TELEMETRY=1 \
  ROM_BUILD_ID="$ROM_BUILD_ID" \
  MODEL_PI_RESEARCH=1 \
  SC64_DEV_RELAUNCH=1 \
  PI_RESEARCH_SCOPE="$SCOPE" \
  BENCH_PI_LAT=40 \
  BENCH_PI_PWD=0 \
  BENCH_PI_PGS=15 \
  BENCH_PI_RLS=0

./scripts/check_upstream_main_only.sh
cp "$ROOT_DIR/benchmarks/n64/$ROM_TARGET.z64" "$OUT_DIR/$ROM_NAME"
./scripts/check_upstream_main_only.sh
cp "$BUILD_DIR/$ROM_TARGET.elf" "$OUT_DIR/$ELF_NAME"

./scripts/check_upstream_main_only.sh
python3 "$ROOT_DIR/benchmarks/n64/patch_telemetry_rom_header.py" "$OUT_DIR/$ROM_NAME"

./scripts/check_upstream_main_only.sh
python3 - "$OUT_DIR/$ROM_NAME" "$OUT_DIR/$ELF_NAME" "$OUT_DIR/manifest.txt"   "$GIT_HEAD" "$GIT_DIRTY" "$ROM_BUILD_ID" "$REVISION" "$SCOPE" "$SCOPE_MARKER" <<'PY'
import hashlib
import pathlib
import sys

rom = pathlib.Path(sys.argv[1])
elf = pathlib.Path(sys.argv[2])
manifest = pathlib.Path(sys.argv[3])
git_head = sys.argv[4]
git_dirty = int(sys.argv[5])
rom_build_id = sys.argv[6]
revision = int(sys.argv[7])
scope = int(sys.argv[8])
scope_marker = sys.argv[9].encode("ascii")

with rom.open("r+b") as f:
    f.seek(0)
    f.write(bytes.fromhex("801f0705"))

data = rom.read_bytes()
required = [
    rom_build_id.encode(),
    b"schema=18",
    f"research_revision={revision}".encode("ascii"),
    scope_marker,
]
for marker in required:
    if marker not in data:
        raise SystemExit(f"ROM missing expected marker {marker!r}")
for wrong_revision in {1, 2, 3, 4, 5} - {revision}:
    marker = f"research_revision={wrong_revision}".encode("ascii")
    if marker in data:
        raise SystemExit(f"ROM contains conflicting marker {marker!r}")
if data[:4] != bytes.fromhex("801f0705"):
    raise SystemExit("physical PI header was not applied")

def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest.write_text(
    "Tensor64 physical PI research candidate\n"
    f"git_head={git_head}\n"
    f"working_tree_tracked_dirty={git_dirty}\n"
    f"rom_build_id={rom_build_id}\n"
    "schema=18\n"
    f"research_revision={revision}\n"
    f"pi_research_scope={scope}\n"
    f"{scope_marker.decode('ascii')}\n"
    "requested_and_compiled_pi=5/7/15/1\n"
    "sc64_dev_relaunch=1 (AUX control only; no host AUX traffic during timed measurements)\n"
    "rom_header=801f0705\n"
    "count_rate_source=nominal_unverified\n"
    f"rom_sha256={sha256(rom)}\n"
    f"elf_sha256={sha256(elf)}\n"
    "console_upload_performed=0\n"
)
print(f"verified {rom}")
print(f"elf {elf}")
print(f"manifest {manifest}")
PY
