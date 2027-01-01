#!/bin/zsh
set -euo pipefail

ROOT_DIR="${0:A:h:h}"
cd "$ROOT_DIR"
./scripts/check_upstream_main_only.sh

SCOPE="${1:-pi_large}"
case "$SCOPE" in
  all|pi_small|pi_large|sp_in|sp_out|cpu_rsp|rsp_compute) ;;
  *)
    print -u2 "unsupported scope: $SCOPE"
    print -u2 "expected: all, pi_small, pi_large, sp_in, sp_out, cpu_rsp, rsp_compute"
    exit 2
    ;;
esac

N64_INST="${N64_INST:-$HOME/.local/share/n64-toolchain}"
export N64_INST
export PATH="$N64_INST/bin:$PATH"

U05_RSP_DIAGNOSTICS="${T64_U05_RSP_DIAGNOSTICS:-0}"
case "$U05_RSP_DIAGNOSTICS" in
  0) AUTORUN_DELAY_MS=1500 ;;
  1) AUTORUN_DELAY_MS=250 ;;
  *)
    print -u2 "T64_U05_RSP_DIAGNOSTICS must be 0 or 1"
    exit 2
    ;;
esac

OUT_DIR="${2:-$ROOT_DIR/dist/cost-primitives-rev4/$SCOPE}"
T64_WORK="${T64_WORK:-/Volumes/NVM/AI Coding Projects/Tensor64-work}"
BUILD_DIR="${T64_COST_REV4_BUILD_DIR:-$T64_WORK/n64build/n64build_cost_primitives_rev4_$SCOPE}"
ROM_TARGET="cost_primitives_rev4_$SCOPE"
ROM_NAME="Cost-Primitives-Schema17-Rev4-$SCOPE-PI5-7-15-1.z64"
ELF_NAME="Cost-Primitives-Schema17-Rev4-$SCOPE-PI5-7-15-1.elf"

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
if [[ "$GIT_DIRTY" != 0 ]]; then
  print -u2 "refusing physical build from tracked-dirty source"
  exit 1
fi
ROM_BUILD_ID="t64rom1:${GIT_HEAD[1,24]}"

rm -rf "$BUILD_DIR"
./scripts/check_upstream_main_only.sh
make -C "$ROOT_DIR/benchmarks/n64" -j4 \
  ROM_TARGET="$ROM_TARGET" \
  BUILD_DIR="$BUILD_DIR" \
  MODEL_HARDWARE_TELEMETRY=1 \
  MODEL_COST_PRIMITIVES=1 \
  MODEL_RESOURCE_OVERLAP=0 \
  U05_RSP_DIAGNOSTICS="$U05_RSP_DIAGNOSTICS" \
  COST_PRIMITIVE_SCOPE="$SCOPE" \
  CALIBRATION_AUTORUN_DELAY_MS="$AUTORUN_DELAY_MS" \
  ROM_BUILD_ID="$ROM_BUILD_ID" \
  SC64_DEV_RELAUNCH=1 \
  BENCH_PI_LAT=40 \
  BENCH_PI_PWD=0 \
  BENCH_PI_PGS=15 \
  BENCH_PI_RLS=0

./scripts/check_upstream_main_only.sh
cp "$ROOT_DIR/benchmarks/n64/$ROM_TARGET.z64" "$OUT_DIR/$ROM_NAME"
./scripts/check_upstream_main_only.sh
cp "$BUILD_DIR/$ROM_TARGET.elf" "$OUT_DIR/$ELF_NAME"
python3 "$ROOT_DIR/benchmarks/n64/patch_telemetry_rom_header.py" "$OUT_DIR/$ROM_NAME"

python3 - "$OUT_DIR/$ROM_NAME" "$OUT_DIR/$ELF_NAME" "$OUT_DIR/manifest.json" \
  "$GIT_HEAD" "$ROM_BUILD_ID" "$SCOPE" "$U05_RSP_DIAGNOSTICS" <<'PY'
import hashlib
import json
import pathlib
import sys

rom = pathlib.Path(sys.argv[1])
elf = pathlib.Path(sys.argv[2])
manifest = pathlib.Path(sys.argv[3])
git_head = sys.argv[4]
rom_build_id = sys.argv[5]
scope = sys.argv[6]
u05_rsp_diagnostics = int(sys.argv[7])

data = rom.read_bytes()
required = [
    b"schema=17",
    b"cost_primitive_revision=4",
    b"cost_primitive_scope=%s",
    b"COST_PRIMITIVE",
    rom_build_id.encode(),
]
for marker in required:
    if marker not in data:
        raise SystemExit(f"ROM missing expected rev4 marker {marker!r}")
if data[0x3B:0x3E] != b"NZL":
    raise SystemExit("physical ROM lacks 32 KiB SRAM header marker")

def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

expected = {
    "all": {"cost_rows": 255, "verify_rows": 78},
    "pi_small": {"cost_rows": 54, "verify_rows": 54},
    "pi_large": {"cost_rows": 24, "verify_rows": 24},
    "sp_in": {"cost_rows": 84, "verify_rows": 0},
    "sp_out": {"cost_rows": 42, "verify_rows": 0},
    "cpu_rsp": {"cost_rows": 51, "verify_rows": 0},
    "rsp_compute": {"cost_rows": 15, "verify_rows": 0},
}[scope]

manifest.write_text(
    json.dumps(
        {
            "artifact_kind": "tensor64_cost_primitives_rev4_physical_build",
            "schema": 17,
            "cost_primitive_revision": 4,
            "cost_primitive_scope": scope,
            "source_commit": git_head,
            "tracked_source_dirty": False,
            "rom_build_id": rom_build_id,
            "u05_rsp_diagnostics": bool(u05_rsp_diagnostics),
            "calibration_eligible": not bool(u05_rsp_diagnostics),
            "pi_profile": {"lat": 5, "pwd": 7, "pgs": 15, "rls": 1},
            "autorun_delay_ms": 250 if u05_rsp_diagnostics else 1500,
            "expected_capture_rows": expected,
            "rom": {
                "file": rom.name,
                "sha256": sha256(rom),
                "size": rom.stat().st_size,
                "save_header_0x3b_0x3e": data[0x3B:0x3E].hex(),
            },
            "elf": {
                "file": elf.name,
                "sha256": sha256(elf),
                "size": elf.stat().st_size,
            },
            "console_upload_performed": False,
            "physical_capture_state": "not_captured",
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
print(manifest)
PY

print "scope=$SCOPE"
print "u05_rsp_diagnostics=$U05_RSP_DIAGNOSTICS"
print "rom=$OUT_DIR/$ROM_NAME"
print "elf=$OUT_DIR/$ELF_NAME"
print "manifest=$OUT_DIR/manifest.json"
