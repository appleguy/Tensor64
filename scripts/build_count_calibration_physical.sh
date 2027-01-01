#!/bin/zsh
set -euo pipefail

ROOT_DIR="${0:A:h:h}"
cd "$ROOT_DIR"
./scripts/check_upstream_main_only.sh

N64_INST="${N64_INST:-$HOME/.local/share/n64-toolchain}"
export N64_INST
export PATH="$N64_INST/bin:$PATH"

OUT_DIR="${1:-$ROOT_DIR/dist/count-calibration-physical}"
T64_WORK="${T64_WORK:-/Volumes/NVM/AI Coding Projects/Tensor64-work}"
BUILD_DIR="${T64_COUNT_CAL_BUILD_DIR:-$T64_WORK/n64build/n64build_count_calibration_control_physical}"
ROM_TARGET="count_calibration_control_physical"
ROM_NAME="Count-Calibration-Control-PI5-7-15-1.z64"
ELF_NAME="Count-Calibration-Control-PI5-7-15-1.elf"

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

# Use a dedicated ROM_TARGET so a newer unrelated repository-root .z64 cannot
# satisfy make's final target and silently produce the wrong physical image.
./scripts/check_upstream_main_only.sh
make -C "$ROOT_DIR/benchmarks/n64" -j4 \
  ROM_TARGET="$ROM_TARGET" \
  BUILD_DIR="$BUILD_DIR" \
  MODEL_HARDWARE_TELEMETRY=1 \
  ROM_BUILD_ID="$ROM_BUILD_ID" \
  MODEL_COUNT_CALIBRATION=1 \
  SC64_DEV_RELAUNCH=1 \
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
python3 - "$OUT_DIR/$ROM_NAME" "$OUT_DIR/$ELF_NAME" "$OUT_DIR/manifest.txt"   "$GIT_HEAD" "$GIT_DIRTY" "$ROM_BUILD_ID" <<'PY'
import hashlib
import pathlib
import sys

rom = pathlib.Path(sys.argv[1])
elf = pathlib.Path(sys.argv[2])
manifest = pathlib.Path(sys.argv[3])
git_head = sys.argv[4]
git_dirty = int(sys.argv[5])
rom_build_id = sys.argv[6]

with rom.open("r+b") as f:
    f.seek(0)
    f.write(bytes.fromhex("801f0705"))

data = rom.read_bytes()
required = [
    rom_build_id.encode(),
    b"schema=19",
    b"kind=count_calibration_control",
    b"COUNT_CALIBRATION_CONTROL_DONE",
]
for marker in required:
    if marker not in data:
        raise SystemExit(f"ROM missing expected marker {marker!r}")
if b"schema=18" in data or b"schema=13" in data:
    raise SystemExit("ROM contains conflicting benchmark schema marker")
if data[:4] != bytes.fromhex("801f0705"):
    raise SystemExit("physical PI header was not applied")

def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest.write_text(
    "Tensor64 physical CP0 Count calibration control build\n"
    f"git_head={git_head}\n"
    f"working_tree_tracked_dirty={git_dirty}\n"
    f"rom_build_id={rom_build_id}\n"
    "schema=19\n"
    "kind=count_calibration_control\n"
    "requested_and_compiled_pi=5/7/15/1\n"
    "rom_header=801f0705\n"
    "aux_count_command=0xff000003\n"
    "count_rate_source=nominal_unverified_until_host_calibration\n"
    f"rom_sha256={sha256(rom)}\n"
    f"elf_sha256={sha256(elf)}\n"
    "console_upload_performed=0\n"
)
print(f"verified {rom}")
print(f"elf {elf}")
print(f"manifest {manifest}")
PY
