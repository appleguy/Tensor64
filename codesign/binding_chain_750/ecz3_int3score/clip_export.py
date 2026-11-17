#!/usr/bin/env python3
"""Create the census-selected D640 clipped INT4 export without touching its source."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEFAULT_EXPORT = Path("/Volumes/NVM/Tensor64-Private/working/b-ecz4/export")
DEFAULT_ARCH = Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/architecture.json")
DEFAULT_CHECKPOINT = Path("/Volumes/NVM/Tensor64-Private/working/b-ecz4/in/ckpt_step_17172.pt")
DEFAULT_BUILD_MANIFEST = Path("/Volumes/NVM/Tensor64-Private/working/b-ecz4/build_fast_round_poll/g5l2/manifest.json")
DEFAULT_OUT = HERE / "work" / "clipped-export"
ALIGN = 64
sys.path.insert(0, str(ROOT))

from scripts import build_heldout_x5_pingpong_v3 as base
from scripts import x5v6_moe


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def align64(value: int) -> int:
    return (value + ALIGN - 1) & ~(ALIGN - 1)


def shared_matrices(arch: dict[str, Any]) -> list[tuple[str, str, int, int]]:
    d_model = int(arch["d_model"])
    q_rows = int(arch["n_heads"]) * int(arch["head_dim"])
    kv_rows = int(arch["n_kv_heads"]) * int(arch["head_dim"])
    hidden = int(arch["shared_ffn_hidden"])
    return [
        ("wq", "attn.q_proj", q_rows, d_model),
        ("wk", "attn.k_proj", kv_rows, d_model),
        ("wv", "attn.v_proj", kv_rows, d_model),
        ("wo", "attn.o_proj", d_model, q_rows),
        ("wg", "shared_ffn.gate_proj", hidden, d_model),
        ("wu", "shared_ffn.up_proj", hidden, d_model),
        ("wd", "shared_ffn.down_proj", d_model, hidden),
    ]


def clipped_codes(code: bytes) -> tuple[bytes, int]:
    table = bytes((((max(4, min(11, byte >> 4)) << 4) | max(4, min(11, byte & 15))) for byte in range(256)))
    escaped = bytes((int((byte >> 4) < 4 or (byte >> 4) > 11) + int((byte & 15) < 4 or (byte & 15) > 11) for byte in range(256)))
    return code.translate(table), sum(code.translate(escaped))


def build(source: Path, arch_path: Path, checkpoint: Path, build_manifest_path: Path, out: Path) -> dict[str, Any]:
    source = source.resolve()
    arch_path = arch_path.resolve()
    checkpoint = checkpoint.resolve()
    build_manifest_path = build_manifest_path.resolve()
    out = out.resolve()
    try:
        out.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError(f"output must remain inside worktree {ROOT}") from exc
    if out == source or source in out.parents:
        raise ValueError("output may not contain or replace the source export")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing export: {out}")

    spec = json.loads((HERE / "hot_tensors.json").read_text(encoding="utf-8"))
    source_manifest_path = source / "manifest.json"
    source_manifest_hash = file_sha256(source_manifest_path)
    if source_manifest_hash != spec["export_manifest_sha256"]:
        raise ValueError("source export manifest does not match the census pin")
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    build_manifest_hash = file_sha256(build_manifest_path)
    build_manifest = json.loads(build_manifest_path.read_text(encoding="utf-8"))
    if build_manifest_hash != spec["source_census_build_manifest_sha256"]:
        raise ValueError("source build manifest does not match the census pin")
    trained = build_manifest["g3_runtime"]["trained_export"]
    if trained["export_manifest_sha256"] != source_manifest_hash:
        raise ValueError("source build was not made from the pinned export")
    if file_sha256(arch_path) != spec["architecture_sha256"]:
        raise ValueError("architecture bytes do not match the export/census pin")
    if manifest["architecture_sha256"] != spec.get("architecture_sha256", manifest["architecture_sha256"]):
        raise ValueError("export architecture identity changed")
    if manifest["checkpoint_sha256"] != spec["source_checkpoint_sha256"]:
        raise ValueError("export checkpoint identity differs from the D640 census")
    if file_sha256(checkpoint) != spec["source_checkpoint_sha256"]:
        raise ValueError("checkpoint bytes do not match the export/census pin")
    for relative, record in manifest["files"].items():
        path = source / relative
        if path.stat().st_size != int(record["bytes"]) or file_sha256(path) != record["sha256"]:
            raise ValueError(f"{relative}: source bytes do not match export manifest")

    selected = set(spec["selected_tensors"])
    matrices = shared_matrices(arch)
    pad = int(build_manifest["ffn_data_pad_bytes_per_boundary"])
    if pad < 0 or pad % ALIGN:
        raise ValueError("invalid FFN boundary padding in source build manifest")
    groups = int(arch["n_groups"])
    layers = groups * int(arch["n_physical_layers"])
    if (groups, layers, int(arch["num_experts"]), int(arch["d_model"])) != (5, 10, 10, 640):
        raise ValueError("unexpected D640 G5L2 geometry")
    base.set_d_model(int(arch["d_model"]))

    patched: dict[str, bytes] = {}
    spans: list[dict[str, Any]] = []
    clipped_total = 0
    values_total = 0
    found: set[str] = set()
    for group in range(groups):
        filename = f"x5v6_core_{group}.bin"
        source_path = source / filename
        expected = manifest["files"][filename]
        if source_path.stat().st_size != expected["bytes"]:
            raise ValueError(f"{filename}: source size changed after manifest validation")
        blob = bytearray(source_path.read_bytes())
        records = x5v6_moe.validate_group(blob, int(arch["num_experts"]), int(arch["expert_ffn_hidden"]))
        for local, record in enumerate(records):
            shared_off, shared_len = record["shared_off"], record["shared_bytes"]
            layer = group * 2 + local
            cursor = 0
            for index, (short, path, rows, cols) in enumerate(matrices):
                if index in (5, 6):
                    cursor += pad
                if rows % 8 or cols % 64:
                    raise ValueError(f"{path}: unsupported INT4 tile shape {rows}x{cols}")
                code_bytes = rows * cols // 2
                scale_bytes = (rows // 8) * (cols // 64) * 2
                code_at = shared_off + cursor
                cursor = align64(cursor + code_bytes)
                scale_at = shared_off + cursor
                cursor = align64(cursor + scale_bytes)
                if cursor > shared_len:
                    raise ValueError(f"layer {layer}: shared matrix layout exceeds record")
                name = f"blocks.{layer}.{path}.weight"
                if name not in selected:
                    continue
                found.add(name)
                raw = bytes(blob[code_at:code_at + code_bytes])
                replacement, clipped = clipped_codes(raw)
                if len(replacement) != code_bytes:
                    raise ValueError(f"{name}: clipping changed code length")
                blob[code_at:code_at + code_bytes] = replacement
                clipped_total += clipped
                values_total += rows * cols
                spans.append({
                    "tensor": name,
                    "core_file": filename,
                    "layer": layer,
                    "code_offset": code_at,
                    "code_bytes": code_bytes,
                    "scale_offset": scale_at,
                    "scale_bytes": scale_bytes,
                    "values": rows * cols,
                    "clipped_values": clipped,
                })
            for _ in range(2 + int(arch["loops"])):
                cursor += int(arch["d_model"]) * 4
                cursor = align64(cursor)
            if cursor > shared_len or shared_len - cursor >= ALIGN:
                raise ValueError(f"layer {layer}: shared record map differs from export")
        patched[filename] = bytes(blob)

    if found != selected:
        raise ValueError(f"selected tensors missing from export: {sorted(selected - found)}")
    if values_total != int(spec["selected_values"]) or clipped_total != int(spec["clipped_values"]):
        raise ValueError(f"census mismatch: selected={values_total} clipped={clipped_total}")
    if sum(int(span["code_bytes"]) - (int(span["values"]) * 3 + 7) // 8 for span in spans) != int(spec["saved_bytes_per_token"]):
        raise ValueError("INT3 byte savings no longer match the pinned census")

    out.mkdir(parents=True)
    for source_path in sorted(source.rglob("*")):
        relative = source_path.relative_to(source)
        target = out / relative
        if source_path.is_symlink():
            raise ValueError(f"unexpected symlink in export: {relative}")
        if source_path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif relative.as_posix() == "manifest.json":
            continue
        elif relative.name in patched and len(relative.parts) == 1:
            target.write_bytes(patched[relative.name])
        elif source_path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source_path, target)
            except OSError:
                shutil.copy2(source_path, target)

    for filename, data in patched.items():
        manifest["files"][filename] = {"bytes": len(data), "sha256": sha256(data)}
    manifest["int3_clipped_variant"] = {
        "source_export_manifest_sha256": source_manifest_hash,
        "source_census_build_manifest_sha256": build_manifest_hash,
        "source_census_commit": spec["source_census_commit"],
        "clip_range_signed": spec["clip_range"],
        "scale_policy": spec["scale_policy"],
        "selected_tensors": spec["selected_tensors"],
        "selected_values": values_total,
        "clipped_values": clipped_total,
        "int3_bytes_saved_per_token": int(spec["saved_bytes_per_token"]),
        "matrix_spans": spans,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"export": str(out), "selected_tensors": len(found), "selected_values": values_total,
            "clipped_values": clipped_total, "int3_bytes_saved_per_token": spec["saved_bytes_per_token"],
            "manifest_sha256": file_sha256(out / "manifest.json")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--architecture", type=Path, default=DEFAULT_ARCH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--build-manifest", type=Path, default=DEFAULT_BUILD_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build(args.source_export, args.architecture, args.checkpoint, args.build_manifest, args.out), sort_keys=True))
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"clip_export: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
