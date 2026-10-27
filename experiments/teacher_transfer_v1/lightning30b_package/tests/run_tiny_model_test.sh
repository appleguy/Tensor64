#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then echo "usage: run_tiny_model_test.sh BUILD_DIR TINY_MODEL.gguf" >&2; exit 2; fi
BUILD_DIR="$1"
MODEL="$2"
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRATCH="/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/pipeline-engineer/tiny-cache-test"
mkdir -p "$SCRATCH"
rm -f "$SCRATCH"/projection.i32le "$SCRATCH"/teacher_flags.u8 "$SCRATCH"/drop_reasons.u8 \
  "$SCRATCH"/requests.bin "$SCRATCH"/student_vocab.txt "$SCRATCH"/cache32.t64 "$SCRATCH"/cache32.t64.jsonl \
  "$SCRATCH"/cache32.q32 "$SCRATCH"/cache64.t64 "$SCRATCH"/cache64.t64.jsonl "$SCRATCH"/cache64.q32 \
  "$SCRATCH"/cache128.t64 "$SCRATCH"/cache128.t64.jsonl "$SCRATCH"/cache128.q32 \
  "$SCRATCH"/reference.jsonl "$SCRATCH"/fixture.log "$SCRATCH"/cache_writer.log "$SCRATCH"/reference.log \
  "$SCRATCH"/cache32.log "$SCRATCH"/cache64.log "$SCRATCH"/cache128.log \
  "$SCRATCH"/nll32_verification.json "$SCRATCH"/nll64_verification.json "$SCRATCH"/nll128_verification.json
rm -rf "$SCRATCH/cpu-backends"
GGML_PREFIX="$(pkg-config --variable=prefix ggml)"
CPU_BACKEND="${T64_CPU_BACKEND:-$GGML_PREFIX/libexec/libggml-cpu-apple_m2_m3.so}"
if [[ ! -f "$CPU_BACKEND" ]]; then echo "CPU-only ggml backend not found: $CPU_BACKEND" >&2; exit 1; fi
CPU_BACKENDS="$SCRATCH/cpu-backends"
mkdir -p "$CPU_BACKENDS"
ln -sf "$CPU_BACKEND" "$CPU_BACKENDS/$(basename "$CPU_BACKEND")"
export T64_GGML_BACKEND_DIR="$CPU_BACKENDS"
unset GGML_BACKEND_PATH
"$BUILD_DIR/make_tiny_fixture_inputs" "$MODEL" "$SCRATCH" > "$SCRATCH/fixture.log" 2>&1
nice -n 10 "$BUILD_DIR/cache_writer" "$MODEL" "$SCRATCH/requests.bin" "$SCRATCH/projection.i32le" \
  "$SCRATCH/teacher_flags.u8" "$SCRATCH/drop_reasons.u8" \
  "0000000000000000000000000000000000000000000000000000000000000000" \
  "$(cat "$SCRATCH/student_vocab.txt")" "$SCRATCH/cache32.t64" 32 4 0 --full-q "$SCRATCH/cache32.q32" > "$SCRATCH/cache32.log" 2>&1
nice -n 10 "$BUILD_DIR/cache_writer" "$MODEL" "$SCRATCH/requests.bin" "$SCRATCH/projection.i32le" \
  "$SCRATCH/teacher_flags.u8" "$SCRATCH/drop_reasons.u8" \
  "0000000000000000000000000000000000000000000000000000000000000000" \
  "$(cat "$SCRATCH/student_vocab.txt")" "$SCRATCH/cache64.t64" 64 4 0 --full-q "$SCRATCH/cache64.q32" > "$SCRATCH/cache64.log" 2>&1
nice -n 10 "$BUILD_DIR/cache_writer" "$MODEL" "$SCRATCH/requests.bin" "$SCRATCH/projection.i32le" \
  "$SCRATCH/teacher_flags.u8" "$SCRATCH/drop_reasons.u8" \
  "0000000000000000000000000000000000000000000000000000000000000000" \
  "$(cat "$SCRATCH/student_vocab.txt")" "$SCRATCH/cache128.t64" 128 4 0 --full-q "$SCRATCH/cache128.q32" > "$SCRATCH/cache128.log" 2>&1
nice -n 10 "$BUILD_DIR/teacher_nll_reference" "$MODEL" "$SCRATCH/requests.bin" 4 0 > "$SCRATCH/reference.jsonl" 2> "$SCRATCH/reference.log"
if rg -i 'metal|mtl backend' "$SCRATCH/fixture.log" "$SCRATCH/cache32.log" "$SCRATCH/cache64.log" "$SCRATCH/cache128.log" "$SCRATCH/reference.log"; then
  echo "unexpected Metal backend initialization in CPU fixture" >&2; exit 1
fi
python3 "$PKG/verify_gold_nll.py" "$SCRATCH/cache32.t64.jsonl" "$SCRATCH/reference.jsonl" --full-q "$SCRATCH/cache32.q32" --cache "$SCRATCH/cache32.t64" --out "$SCRATCH/nll32_verification.json"
python3 "$PKG/verify_gold_nll.py" "$SCRATCH/cache64.t64.jsonl" "$SCRATCH/reference.jsonl" --full-q "$SCRATCH/cache64.q32" --cache "$SCRATCH/cache64.t64" --out "$SCRATCH/nll64_verification.json"
python3 "$PKG/verify_gold_nll.py" "$SCRATCH/cache128.t64.jsonl" "$SCRATCH/reference.jsonl" --full-q "$SCRATCH/cache128.q32" --cache "$SCRATCH/cache128.t64" --out "$SCRATCH/nll128_verification.json"
python3 - "$SCRATCH/cache32.t64" "$SCRATCH/cache32.t64.jsonl" "$SCRATCH/cache32.q32" \
  "$SCRATCH/cache64.t64" "$SCRATCH/cache64.t64.jsonl" "$SCRATCH/cache64.q32" \
  "$SCRATCH/cache128.t64" "$SCRATCH/cache128.t64.jsonl" "$SCRATCH/cache128.q32" <<'PY'
import json, pathlib, struct, sys
results = []
for offset in (1, 4, 7):
    cache, sidecar, qpath = map(pathlib.Path, sys.argv[offset:offset + 3])
    raw = cache.read_bytes()
    assert raw[:8] == b"T64PC001"
    version, k, tv, sv = struct.unpack_from("<IIII", raw, 8)
    rows = struct.unpack_from("<Q", raw, 24)[0]
    assert version == 1 and rows == 3
    assert len(raw) == 64 + rows * (4 * k + 3), (len(raw), rows, k)
    assert len(sidecar.read_text().splitlines()) == rows
    assert (k, 4 * k + 3) in ((32, 131), (64, 259), (128, 515))
    qraw = qpath.read_bytes()
    assert qraw[:8] == b"T64QF001"
    qver, qsv, qrows = struct.unpack_from("<IIQ", qraw, 8)
    assert qver == 1 and qsv == sv and qrows == rows
    assert len(qraw) == 24 + rows * sv * 4
    results.append({"status":"PASS", "rows":rows, "teacher_vocab":tv, "student_vocab":sv,
                    "top_k":k, "payload_bytes_per_position":4*k+3, "cache_bytes":len(raw),
                    "full_q_bytes":len(qraw), "q_rows_verified":qrows})
print(json.dumps(results))
PY
