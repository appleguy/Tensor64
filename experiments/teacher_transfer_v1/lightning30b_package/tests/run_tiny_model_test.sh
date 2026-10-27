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
  "$SCRATCH"/cache32-corrupt.t64 "$SCRATCH"/negative-logp.log \
  "$SCRATCH"/overwrite-existing.t64 "$SCRATCH"/overwrite-cache.log \
  "$SCRATCH"/sidecar-collision.t64 "$SCRATCH"/sidecar-collision.t64.jsonl "$SCRATCH"/sidecar-collision.log \
  "$SCRATCH"/fullq-collision.t64 "$SCRATCH"/fullq-collision.t64.jsonl "$SCRATCH"/fullq-existing.q32 "$SCRATCH"/fullq-collision.log \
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
python3 - "$SCRATCH/cache32.t64" "$SCRATCH/cache32-corrupt.t64" <<'PY'
import math, pathlib, struct, sys
src, dst = map(pathlib.Path, sys.argv[1:3])
raw = bytearray(src.read_bytes())
k = struct.unpack_from("<I", raw, 12)[0]
offset = 64 + 2 * k
first, second = struct.unpack_from("<2e", raw, offset)
p1, p2 = math.exp(first), math.exp(second)
assert p1 > 0 and p2 > 0
struct.pack_into("<2e", raw, offset, math.log(p1 * 0.75), math.log(p2 + p1 * 0.25))
tail = struct.unpack_from("<e", raw, 64 + 4 * k)[0]
all_logp = struct.unpack_from(f"<{k}e", raw, 64 + 2 * k)
closure = sum(math.exp(float(x)) for x in all_logp if math.isfinite(x)) + float(tail)
assert abs(closure - 1.0) <= 0.003, closure
dst.write_bytes(raw)
PY
if python3 "$PKG/verify_gold_nll.py" "$SCRATCH/cache32.t64.jsonl" "$SCRATCH/reference.jsonl" \
  --full-q "$SCRATCH/cache32.q32" --cache "$SCRATCH/cache32-corrupt.t64" > "$SCRATCH/negative-logp.log" 2>&1; then
  echo "validator accepted a mass-preserving fp16 log-probability corruption" >&2; exit 1
fi
if ! rg -F -q 'fp16 stored log-probability mismatch' "$SCRATCH/negative-logp.log"; then
  cat "$SCRATCH/negative-logp.log" >&2; echo "validator failed for the wrong reason" >&2; exit 1
fi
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

WRITER_PREFIX=("$MODEL" "$SCRATCH/requests.bin" "$SCRATCH/projection.i32le" \
  "$SCRATCH/teacher_flags.u8" "$SCRATCH/drop_reasons.u8" \
  "0000000000000000000000000000000000000000000000000000000000000000" \
  "$(cat "$SCRATCH/student_vocab.txt")")
expect_no_clobber() {
  local output_path="$1" log_path="$2" full_q_path="${3:-}"
  if [[ -n "$full_q_path" ]]; then
    if nice -n 10 "$BUILD_DIR/cache_writer" "${WRITER_PREFIX[@]}" "$output_path" 32 4 0 --full-q "$full_q_path" > "$log_path" 2>&1; then
      echo "writer accepted existing output: $full_q_path" >&2; exit 1
    fi
  else
    if nice -n 10 "$BUILD_DIR/cache_writer" "${WRITER_PREFIX[@]}" "$output_path" 32 4 0 > "$log_path" 2>&1; then
      echo "writer accepted existing output: $output_path" >&2; exit 1
    fi
  fi
  if ! rg -F -q 'refusing to overwrite existing output' "$log_path"; then
    cat "$log_path" >&2; echo "writer refused for the wrong reason" >&2; exit 1
  fi
}
printf '%s' 'KEEP-CACHE' > "$SCRATCH/overwrite-existing.t64"
expect_no_clobber "$SCRATCH/overwrite-existing.t64" "$SCRATCH/overwrite-cache.log"
[[ "$(cat "$SCRATCH/overwrite-existing.t64")" == 'KEEP-CACHE' ]]

printf '%s' 'KEEP-SIDECAR' > "$SCRATCH/sidecar-collision.t64.jsonl"
expect_no_clobber "$SCRATCH/sidecar-collision.t64" "$SCRATCH/sidecar-collision.log"
[[ "$(cat "$SCRATCH/sidecar-collision.t64.jsonl")" == 'KEEP-SIDECAR' ]]
[[ ! -e "$SCRATCH/sidecar-collision.t64" ]]

printf '%s' 'KEEP-FULL-Q' > "$SCRATCH/fullq-existing.q32"
expect_no_clobber "$SCRATCH/fullq-collision.t64" "$SCRATCH/fullq-collision.log" "$SCRATCH/fullq-existing.q32"
[[ "$(cat "$SCRATCH/fullq-existing.q32")" == 'KEEP-FULL-Q' ]]
[[ ! -e "$SCRATCH/fullq-collision.t64" && ! -e "$SCRATCH/fullq-collision.t64.jsonl" ]]
echo 'negative checks: fp16 log-prob mismatch rejected; existing cache, sidecar and full-q paths preserved'
