"""Independently verify the T64NCG1 Ares guest SRAM receipt."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

from ..fixedpoint import FixedPointModel

SRAM_BYTES = 32768
HEADER_BYTES = 64
RECORD_BYTES = 2328
MAGICS = (b"T64NCG1\0", b"T64NCG2\0")


def _fnv32(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def _signed_bytes(data: bytes) -> list[int]:
    return [v if v < 128 else v - 256 for v in data]


def _read_i32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">i", data, offset)[0]


def verify(data: bytes, model_export: Path, vector_file: Path) -> dict:
    if len(data) != SRAM_BYTES:
        raise ValueError("expected complete 32-KiB Ares SRAM image")
    if data[:8] not in MAGICS:
        raise ValueError("T64NCG1 guest signature absent")
    completed, total, record_bytes, status, claimed = struct.unpack_from(">5I", data, 8)
    rsp_calls = struct.unpack_from(">I", data, 60)[0]
    model_data = Path(model_export).read_bytes()
    model = FixedPointModel(model_data)
    expected_hash = bytes.fromhex(model.header["source_checkpoint_sha256"])
    if data[28:60] != expected_hash:
        raise ValueError("guest checkpoint SHA does not match export")
    vectors = json.loads(Path(vector_file).read_text(encoding="utf-8"))
    if vectors.get("schema") != "t64-neural-composer-gru-guest-vectors-v1":
        raise ValueError("unsupported guest vector schema")
    if vectors.get("source_export_sha256") != hashlib.sha256(model_data).hexdigest():
        raise ValueError("guest vectors were prepared for a different export")
    expected_count = len(vectors.get("vectors", []))
    if completed != expected_count or total != expected_count or record_bytes != RECORD_BYTES:
        raise ValueError("guest completion count or record geometry mismatch")
    if status != 0:
        raise ValueError(f"guest execution returned status {status}")
    expected_rsp_calls = completed * 185
    if rsp_calls != expected_rsp_calls:
        raise ValueError(f"guest GEMV tile count {rsp_calls} != expected {expected_rsp_calls}")
    used = HEADER_BYTES + completed * RECORD_BYTES
    if used > SRAM_BYTES:
        raise ValueError("guest payload exceeds SRAM image")
    check = bytearray(data[:used])
    check[24:28] = b"\0" * 4
    if _fnv32(check) != claimed:
        raise ValueError("guest receipt checksum mismatch")

    hidden_outputs = 0
    logit_outputs = 0
    output_payload = bytearray()
    vector_output_hashes = []
    for index, vector in enumerate(vectors["vectors"]):
        base = HEADER_BYTES + index * RECORD_BYTES
        record = data[base:base + RECORD_BYTES]
        notes = list(record[:4])
        runs = list(record[4:8])
        initial_hidden_flat = _signed_bytes(record[8:136])
        initial_hidden = [initial_hidden_flat[:64], initial_hidden_flat[64:]]
        if notes != vector["notes"] or runs != vector["runs"]:
            raise ValueError(f"guest input echo mismatch in vector {index}")
        if initial_hidden != vector["initial_hidden"]:
            raise ValueError(f"guest initial state mismatch in vector {index}")
        expected = model.step(notes, runs, initial_hidden)
        actual_hidden_flat = _signed_bytes(record[136:264])
        actual_hidden = [actual_hidden_flat[:64], actual_hidden_flat[64:]]
        if actual_hidden != expected["hidden"]:
            first = next((i for i, (a, b) in enumerate(zip(
                sum(actual_hidden, []), sum(expected["hidden"], []))) if a != b), None)
            raise ValueError(f"hidden state mismatch in vector {index}, flat index {first}")
        actual_change = [_read_i32(record, 264 + 4 * i) for i in range(4)]
        if actual_change != expected["change_q12"]:
            raise ValueError(f"change logits mismatch in vector {index}")
        actual_pitch_flat = [_read_i32(record, 280 + 4 * i) for i in range(512)]
        expected_pitch_flat = [v for row in expected["pitch_q12"] for v in row]
        if actual_pitch_flat != expected_pitch_flat:
            first = next((i for i, (a, b) in enumerate(zip(
                actual_pitch_flat, expected_pitch_flat)) if a != b), None)
            raise ValueError(f"pitch logits mismatch in vector {index}, flat index {first}")
        output_bytes = record[136:RECORD_BYTES]
        if len(output_bytes) != 2192:
            raise ValueError(f"output length mismatch in vector {index}")
        output_payload.extend(output_bytes)
        vector_output_hashes.append(hashlib.sha256(output_bytes).hexdigest())
        hidden_outputs += 128
        logit_outputs += 516

    return {
        "evidence_class": "ARES_GUEST_NUMERICAL",
        "schema": "t64-neural-composer-gru-guest-verification-v1",
        "model_export_sha256": hashlib.sha256(model_data).hexdigest(),
        "source_checkpoint_sha256": model.header["source_checkpoint_sha256"],
        "vectors": completed,
        "rsp_gemv_tiles": rsp_calls,
        "exact_hidden_state_bytes": hidden_outputs,
        "exact_q12_logits": logit_outputs,
        "mismatches": 0,
        "vector_output_bytes": 2192,
        "output_payload_bytes": len(output_payload),
        "vector_output_sha256": vector_output_hashes,
        "output_payload_sha256": hashlib.sha256(output_payload).hexdigest(),
        "sram_sha256": hashlib.sha256(data).hexdigest(),
        "guest_payload_fnv32": f"{claimed:08x}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ram", type=Path)
    parser.add_argument("--model-export", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.ram.read_bytes(), args.model_export, args.vectors)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
