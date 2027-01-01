#!/bin/zsh
# Build only. This script NEVER uploads, reboots, captures or resets the N64.
# Exact model is G3 two 4,227,072-byte distinct streamed core groups x 3 passes.
set -euo pipefail
ROOT_DIR="${0:A:h:h}"
cd "$ROOT_DIR"
./scripts/check_upstream_main_only.sh
git diff --quiet && git diff --cached --quiet || { print -u2 "tracked edits outstanding; commit first"; exit 4; }
HEAD=$(git rev-parse HEAD)
GROUPED_MEM256="${GROUPED_MEM256:-0}"
GROUPED_PREFETCH_BYTES="${GROUPED_PREFETCH_BYTES:-2113536}"
case "$GROUPED_PREFETCH_BYTES" in 131072|262144|524288|2113536) ;; *) print -u2 "unsupported staged prefetch allocation"; exit 4;; esac
GROUPED_PI_SP="${GROUPED_PI_SP:-0}"
GROUPED_RSP_COMPUTE="${GROUPED_RSP_COMPUTE:-0}"
GROUPED_I4_PI="${GROUPED_I4_PI:-0}"
[[ "$GROUPED_I4_PI" == 0 || "$GROUPED_I4_PI" == 1 ]] || { print -u2 "GROUPED_I4_PI must be 0 or 1"; exit 4; }
[[ "$GROUPED_I4_PI" == 0 || "$GROUPED_MEM256" == 1 ]] || { print -u2 "I4_PI requires MEM256"; exit 4; }
[[ "$GROUPED_RSP_COMPUTE" == 0 || "$GROUPED_RSP_COMPUTE" == 1 ]] || { print -u2 "GROUPED_RSP_COMPUTE must be 0 or 1"; exit 4; }
[[ "$GROUPED_RSP_COMPUTE" == 0 || "$GROUPED_PI_SP" == 1 ]] || { print -u2 "RSP_COMPUTE requires PI_SP"; exit 4; }
[[ "$GROUPED_PI_SP" == 0 || "$GROUPED_PI_SP" == 1 ]] || { print -u2 "GROUPED_PI_SP must be 0 or 1"; exit 4; }
[[ "$GROUPED_MEM256" == 0 || "$GROUPED_MEM256" == 1 ]] || { print -u2 "GROUPED_MEM256 must be 0 or 1"; exit 4; }
ROM_BUILD_ID="t64rom1:${HEAD[1,24]}"
OUT="${1:-/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_${HEAD[1,12]}}"
if [[ -e "$OUT" ]]; then
    print -u2 "create-only hardware artifact target exists: $OUT"
    exit 5
fi
N64_INST="${N64_INST:-$HOME/.local/share/n64-toolchain}"
export N64_INST PATH="$N64_INST/bin:$PATH"
test -x "$N64_INST/bin/n64tool"
ROM_TARGET="t64_g3_grouped_pi_${HEAD[1,12]}"
BUILD_DIR="/tmp/t64_g3_grouped_pi_build_${HEAD[1,12]}"
./scripts/check_upstream_main_only.sh
make -C benchmarks/n64 -j4 \
    "ROM_TARGET=$ROM_TARGET" "BUILD_DIR=$BUILD_DIR" \
    MODEL_HARDWARE_TELEMETRY=1 MODEL_GROUPED_STREAM_PROBE=1 \
    "MODEL_GROUPED_MEM256=$GROUPED_MEM256" \
    "MODEL_GROUPED_PREFETCH_BYTES=$GROUPED_PREFETCH_BYTES" \
    "MODEL_GROUPED_PI_SP=$GROUPED_PI_SP" \
    "MODEL_GROUPED_RSP_COMPUTE=$GROUPED_RSP_COMPUTE" \
    "MODEL_GROUPED_I4_PI=$GROUPED_I4_PI" \
    BENCH_PI_LAT=40 BENCH_PI_PWD=0 BENCH_PI_PGS=15 BENCH_PI_RLS=0 \
    SC64_DEV_RELAUNCH=1 "ROM_BUILD_ID=$ROM_BUILD_ID"
./scripts/check_upstream_main_only.sh
mkdir -p "$OUT"
ROM="$OUT/G3-Grouped-PI-${HEAD[1,12]}.z64"
ELF="$OUT/G3-Grouped-PI-${HEAD[1,12]}.elf"
cp "benchmarks/n64/$ROM_TARGET.z64" "$ROM"
cp "$BUILD_DIR/$ROM_TARGET.elf" "$ELF"
python3 benchmarks/n64/patch_telemetry_rom_header.py "$ROM"
python3 - "$ROM" "$ELF" "$OUT/manifest.json" "$HEAD" "$ROM_BUILD_ID" "$GROUPED_MEM256" "$GROUPED_PI_SP" "$GROUPED_RSP_COMPUTE" "$GROUPED_I4_PI" "$GROUPED_PREFETCH_BYTES" <<'PY'
import hashlib,json,sys
from pathlib import Path
rom,elf,manifest,commit,build_id=(
    Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5])
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):h.update(chunk)
    return h.hexdigest()
# Match the historically validated Tensor64 physical-PI ROM header
# convention after the standard NZL SRAM marker is applied.
with rom.open("r+b") as f:
    f.write(bytes.fromhex("801f0705"))
data=rom.read_bytes()
if data[:4]!=bytes.fromhex("801f0705") or data[0x3b:0x3e]!=b"NZL":
    raise SystemExit("physical PI header or SRAM marker mismatch")
for marker in (build_id.encode(),b"codesign_experts.bin",b"grouped_stream_probe"):
    if marker not in data:
        raise SystemExit(f"expected marker missing: {marker!r}")
if len(data)>64*1024*1024:
    raise SystemExit("ROM exceeds 64MiB deployment budget")
out={
    "schema":"t64-grouped-stream-physical-build-v1",
    "scope":"G3 2 distinct core groups x 2 layers x 3 recurrence passes, PI only",
    "commit_sha":commit,
    "rom_build_id":build_id,
    "rom_sha256":sha(rom),
    "elf_sha256":sha(elf),
    "rom_size_bytes":len(data),
    "physical_upload_performed":False,
    "physical_measurement_taken":False,
    "source_dfs_synthetic":True,
    "grouped_memory256_test":sys.argv[6]=="1",
    "grouped_pi_sp_concurrent_test":sys.argv[7]=="1",
    "grouped_rsp_compute_pi_test":sys.argv[8]=="1",
    "grouped_full_int4_pi_test":sys.argv[9]=="1",
    "prefetch_reservation_bytes":int(sys.argv[10]),
    "prefetch_small_reservation_not_actual_tiled_transfer":int(sys.argv[10])<2113536,
    "physical_heap_samples_required":sys.argv[9]=="1",
    "requested_pi_dom1_profile":"5/7/15/1",
    "single_variable_vs_first_control":"pi_dom1_configuration_only",
    "cpu_rsp_inference_and_real_weights_included":False,
    "known_guest_reset_required_for_attribution":True,
    "complete_8MiB_runtime_fit_established":False
}
with manifest.open("x") as f: json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
print("ROM:",rom)
print("ELF:",elf)
print("Build ID:",build_id)
print("ROM SHA-256:",out["rom_sha256"])
print("No console touched.")
PY
