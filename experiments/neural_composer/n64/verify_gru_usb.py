"""Strictly verify numeric GRU USB output and SRAM against the host oracle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

from ..fixedpoint import FixedPointModel
from .guest_gru_verify import verify as verify_sram

VECTORS = 4
VECTOR_BYTES = 2192
PAYLOAD_BYTES = VECTORS * VECTOR_BYTES
CHUNK_BYTES = 64
SCHEMA = "t64nc-output-be-v1"
STRICT_SCHEMA = "t64-neural-composer-gru-numeric-strict-v1"


def _serialize_step(result: dict) -> bytes:
    output = bytearray(v & 0xFF for layer in result["hidden"] for v in layer)
    for value in result["change_q12"]:
        output.extend(struct.pack(">i", value))
    for row in result["pitch_q12"]:
        for value in row:
            output.extend(struct.pack(">i", value))
    if len(output) != VECTOR_BYTES:
        raise ValueError(f"host output geometry {len(output)} != {VECTOR_BYTES}")
    return bytes(output)


def expected_payloads(model_export: bytes, vector_doc: dict) -> list[bytes]:
    model = FixedPointModel(model_export)
    if vector_doc.get("schema") != "t64-neural-composer-gru-guest-vectors-v1":
        raise ValueError("unsupported guest vector schema")
    if vector_doc.get("source_export_sha256") != hashlib.sha256(model_export).hexdigest():
        raise ValueError("guest vectors are pinned to a different model export")
    vectors = vector_doc.get("vectors")
    if not isinstance(vectors, list) or len(vectors) != VECTORS:
        raise ValueError(f"expected exactly {VECTORS} held-out guest vectors")
    return [_serialize_step(model.step(v["notes"], v["runs"], v["initial_hidden"]))
            for v in vectors]


def expected_transcript_lines(model_export: bytes, vector_doc: dict) -> list[str]:
    payloads = expected_payloads(model_export, vector_doc)
    export_sha = hashlib.sha256(model_export).hexdigest()
    checkpoint_sha = FixedPointModel(model_export).header["source_checkpoint_sha256"]
    all_output = b"".join(payloads)
    lines = [
        f"T64NCG2,BEGIN,schema={SCHEMA},vectors={VECTORS:03d},"
        f"vector_bytes={VECTOR_BYTES:04d},payload_bytes={PAYLOAD_BYTES:04d},"
        f"checkpoint_sha256={checkpoint_sha},export_sha256={export_sha}"
    ]
    for index, payload in enumerate(payloads):
        lines.append(
            f"T64NCG2,VECTOR,index={index:03d},valid=1,bytes={VECTOR_BYTES:04d},"
            f"sha256={hashlib.sha256(payload).hexdigest()}"
        )
        for offset in range(0, VECTOR_BYTES, CHUNK_BYTES):
            chunk = payload[offset:offset + CHUNK_BYTES]
            lines.append(
                f"T64NCG2,OUT,index={index:03d},offset={offset:04d},"
                f"length={len(chunk):02d},hex={chunk.hex()}"
            )
    lines.append(
        f"T64NCG2,DONE,success=1,completed={VECTORS:03d},vectors={VECTORS:03d},"
        f"payload_bytes={PAYLOAD_BYTES:04d},"
        f"output_sha256={hashlib.sha256(all_output).hexdigest()},failure_meta=00000000"
    )
    return lines


def verify_usb_transcript(text: str, model_export: bytes, vector_doc: dict) -> dict:
    lines = text.splitlines()
    relevant = [line.rstrip("\r") for line in lines
                if line.startswith("T64NCG2,")]
    expected = expected_transcript_lines(model_export, vector_doc)
    if relevant != expected:
        first = next((i for i, (got, want) in enumerate(zip(relevant, expected))
                      if got != want), min(len(relevant), len(expected)))
        if first >= len(expected):
            detail = "unexpected extra T64NCG2 record"
        elif first >= len(relevant):
            detail = "missing T64NCG2 record"
        else:
            detail = f"T64NCG2 record {first} differs"
        raise ValueError(f"USB numeric transcript mismatch: {detail}")
    completion_marker = "T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1"
    marker_positions = [i for i, line in enumerate(lines)
                        if line.strip() == completion_marker]
    if len(marker_positions) != 1:
        raise ValueError("expected exactly one durable-save completion marker")
    last_numeric = max(i for i, line in enumerate(lines)
                       if line.startswith("T64NCG2,"))
    if marker_positions[0] <= last_numeric:
        raise ValueError("durable-save completion marker precedes numeric output")
    fatal = [line for line in text.splitlines() if (
        line.startswith("T64BENCH,CRASH,")
        or line.startswith("T64BENCH,CRASH_AUTO_REBOOT,")
        or line.startswith("T64BENCH,ERROR,")
        or line.startswith("T64NCG2,ERROR,")
        or line.startswith("ERROR,")
        or line.startswith("FATAL,")
        or "TENSOR64 CPU EXCEPTION" in line)]
    if fatal:
        raise ValueError("guest emitted an error or crash record")
    payloads = expected_payloads(model_export, vector_doc)
    all_output = b"".join(payloads)
    return {
        "vectors": VECTORS,
        "vector_output_bytes": VECTOR_BYTES,
        "payload_output_bytes": len(all_output),
        "vector_output_sha256": [hashlib.sha256(p).hexdigest() for p in payloads],
        "output_payload_sha256": hashlib.sha256(all_output).hexdigest(),
        "numeric_record_count": len(relevant),
        "completion_marker": "T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1",
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_physical_bundle(transcript: Path, sram: Path, rom: Path,
                           builder_manifest: Path, model_export: Path,
                           vectors: Path, evidence_class: str) -> dict:
    if evidence_class not in {"PHYSICAL_N64", "ARES_EMULATOR", "SYNTHETIC_TRANSCRIPT_TEST"}:
        raise ValueError("invalid evidence class")
    manifest_data = Path(builder_manifest).read_bytes()
    manifest = json.loads(manifest_data)
    if manifest.get("schema") != "t64-neural-composer-gru-numeric-build-v1":
        raise ValueError("unsupported builder manifest schema")
    if _sha(Path(rom)) != manifest.get("rom_sha256"):
        raise ValueError("ROM SHA-256 differs from builder manifest")
    elf = Path(manifest["elf_path"])
    if _sha(elf) != manifest.get("elf_sha256"):
        raise ValueError("ELF SHA-256 differs from builder manifest")
    export_data = Path(model_export).read_bytes()
    if hashlib.sha256(export_data).hexdigest() != manifest.get("model_export_sha256"):
        raise ValueError("model export SHA-256 differs from builder manifest")
    vector_data = Path(vectors).read_bytes()
    if hashlib.sha256(vector_data).hexdigest() != manifest.get("vectors_sha256"):
        raise ValueError("guest vector SHA-256 differs from builder manifest")
    vector_doc = json.loads(vector_data)
    usb = verify_usb_transcript(Path(transcript).read_text(encoding="utf-8", errors="strict"),
                                export_data, vector_doc)
    sram_result = verify_sram(Path(sram).read_bytes(), model_export, vectors)
    if sram_result["output_payload_sha256"] != usb["output_payload_sha256"]:
        raise ValueError("USB output payload and SRAM output bytes differ")
    if sram_result["rsp_gemv_tiles"] != VECTORS * 185:
        raise ValueError("unexpected RSP GEMV tile count")
    return {
        "schema": STRICT_SCHEMA,
        "passed": True,
        "evidence_class": evidence_class,
        "errors": [],
        "rom_sha256": _sha(Path(rom)),
        "elf_sha256": _sha(elf),
        "builder_manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        "usb_transcript_sha256": _sha(Path(transcript)),
        "sram_sha256": sram_result["sram_sha256"],
        "model_export_sha256": hashlib.sha256(export_data).hexdigest(),
        "vectors_sha256": hashlib.sha256(vector_data).hexdigest(),
        "output": usb,
        "guest": sram_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--sram", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--builder-manifest", type=Path, required=True)
    parser.add_argument("--model-export", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--evidence-class", required=True,
                        choices=("PHYSICAL_N64", "ARES_EMULATOR", "SYNTHETIC_TRANSCRIPT_TEST"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = verify_physical_bundle(args.transcript, args.sram, args.rom,
                                        args.builder_manifest, args.model_export,
                                        args.vectors, args.evidence_class)
    except Exception as exc:
        report = {"schema": STRICT_SCHEMA, "passed": False,
                  "evidence_class": args.evidence_class,
                  "errors": [f"{type(exc).__name__}: {exc}"]}
        temp = output.with_name(output.name + ".tmp")
        temp.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, output)
        print(json.dumps(report, sort_keys=True, indent=2))
        raise SystemExit(1)
    temp = output.with_name(output.name + ".tmp")
    temp.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, output)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
