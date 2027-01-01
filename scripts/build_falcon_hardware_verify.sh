#!/bin/zsh
set -euo pipefail

ROOT_DIR="${0:A:h:h}"
cd "$ROOT_DIR"
./scripts/check_upstream_main_only.sh

N64_INST="${N64_INST:-$HOME/.local/share/n64-toolchain}"
export N64_INST
export PATH="$N64_INST/bin:$PATH"

OUT_DIR="${1:-$ROOT_DIR/dist/falcon-hardware-verify}"
T64_WORK="${T64_WORK:-/Volumes/NVM/AI Coding Projects/Tensor64-work}"
BUILD_DIR="${T64_FALCON_BUILD_DIR:-$T64_WORK/n64build/n64build_falcon_hardware_verify_24}"
ROM_NAME="Falcon-H1-24tok-Hardware-Verify.z64"
MODEL_PACK="$ROOT_DIR/data/falcon-h1-tiny-90m-g64.t64f"

mkdir -p "$OUT_DIR"
test -f "$MODEL_PACK"
test -x "$N64_INST/bin/n64tool"

./scripts/check_upstream_main_only.sh
GIT_HEAD=$(git rev-parse HEAD)
./scripts/check_upstream_main_only.sh
if git diff --quiet; then
  GIT_DIRTY=0
else
  GIT_DIRTY=1
fi

# This is intentionally build-only. Do not add n64tool/sc64 upload commands here:
# physical-console ownership may belong to a different agent/session.
./scripts/check_upstream_main_only.sh
make -C "$ROOT_DIR/benchmarks/n64" -j4 \
  BUILD_DIR="$BUILD_DIR" \
  MODEL_HARDWARE_TELEMETRY=1 \
  MODEL_FALCON_DECODER=1 \
  MODEL_WEIGHTS_FILE=../../data/falcon-h1-tiny-90m-g64.t64f \
  FALCON_STATUS_INDICATOR=1 \
  FALCON_STALL_DIAGNOSTICS=0 \
  FALCON_DEV_RELAUNCH=1 \
  SC64_DEV_RELAUNCH=1 \
  FALCON_PI_QUALIFY=1 \
  FALCON_PIN_SLABS=0 \
  SMOL_MAX_NEW=24 \
  SMOL_PROMPT=1 \
  SMOL_PROMPT_TRUNC=64 \
  SMOL_PI_LAT=40 \
  SMOL_PI_PWD=0 \
  SMOL_PI_PGS=15 \
  SMOL_PI_RLS=0 \
  FALCON_EXTRA="-DT64_FALCON_HARDWARE_VERIFY=1 -DT64_FALCON_PROFILE_ALL_STEPS=0 -DT64_FALCON_FINE_PROFILE=1 -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1"

./scripts/check_upstream_main_only.sh
cp "$ROOT_DIR/benchmarks/n64/hardware_telemetry.z64" "$OUT_DIR/$ROM_NAME"
./scripts/check_upstream_main_only.sh
python3 - "$MODEL_PACK" "$OUT_DIR/$ROM_NAME" "$OUT_DIR/manifest.txt" "$GIT_HEAD" "$GIT_DIRTY" <<'PY'
import hashlib
import pathlib
import subprocess
import sys

model = pathlib.Path(sys.argv[1])
rom = pathlib.Path(sys.argv[2])
manifest = pathlib.Path(sys.argv[3])
head = sys.argv[4]
dirty = int(sys.argv[5])

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest.write_text(
    "Tensor64 Falcon-H1 physical hardware verification build\n"
    f"git_head={head}\n"
    f"working_tree_tracked_dirty={int(dirty)}\n"
    "decode_tokens=24\n"
    "prompt=1\n"
    "prompt_trunc=64\n"
    "hardware_telemetry=1\n"
    "status_indicator=1\n"
    "stall_diagnostics=0 (compact verification mode; durable decode checkpoints remain enabled)\n"
    "sc64_dev_relaunch=1\n"
    "crash_recovery=1 (via hardware telemetry + SC64 relaunch path)\n"
    "falcon_pi_qualify=1\n"
    "requested_pi=40/0/15/0 (PWD0) (runtime qualification required; fallback to boot profile)\n"
    "pinned_slabs=0\n"
    "falcon_ring=1 (source default)\n"
    "falcon_hardware_verify=1\n"
    "falcon_profile_all_steps=0\n"
    "falcon_fine_profile=1\n"
    "falcon_int16_mamba=1\n"
    "falcon_batch_epilogue=1\n"
    f"model_sha256={sha256(model)}\n"
    f"rom_sha256={sha256(rom)}\n"
    "console_upload_performed=0\n"
)
print(rom)
print(manifest)
PY

