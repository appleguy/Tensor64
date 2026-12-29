"""Publish the pinned V8 releases as sector-aligned packed tensor extents.

Usage: publish_v8_packed.py Q4.gguf Q8.gguf OUTPUT.bin OUTPUT.json
The JSON manifest describes byte offsets from the beginning of OUTPUT.bin.
The raw GGUF header extent provides vocabulary metadata only: its original
GGUF tensor directory does not describe this packed file.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from codesign.event_sim import v6_consumer_pack as codec
import export_v8
import v8_value_v6r as v6r

SECTOR = 512
COMBINED_BYTES = 218_452_192
FORMATS = {"q4": "v6c-q4-k-slab8-be-half-v1",
           "q6": "v6c-q6-k-slab8-be-half-v1",
           "q8": v6r.LAYOUT, "raw": "gguf-native-le-v1"}


def matrix_spec(name, layer=None, *, combined=False):
    if name == "token_embd.weight":
        return "q4" if combined else "q6", 768, 32000, 1, 104
    if name in ("output_norm.weight",):
        return "raw", 768, 1, 1, 0
    if layer is None:
        raise ValueError(f"unexpected tensor {name}")
    role = name.removeprefix(f"blk.{layer}.").removesuffix(".weight")
    down = "q4" if combined or (layer < 9 and layer % 3) else "q6"
    specs = {"attn_k": ("q4",768,256,1,64),
             "attn_q": ("q4",768,768,1,64),
             "attn_output": ("q4",768,768,1,64),
             "attn_v": ("q8",768,256,1,64),
             "ffn_down_exps": (down,512,768,24,64),
             "ffn_gate_exps": ("q4",768,512,24,64),
             "ffn_up_exps": ("q4",768,512,24,64),
             "ffn_gate_inp": ("raw",768,24,1,0),
             "attn_norm": ("raw",768,1,1,0),
             "ffn_norm": ("raw",768,1,1,0)}
    if name != f"blk.{layer}.{role}.weight" or role not in specs:
        raise ValueError(f"unexpected tensor {name}")
    return specs[role]


def encode_band(kind, cols, rows, data):
    if kind == "q8":
        if (cols, rows) != (768, 64):
            raise ValueError("unsupported Q8 band")
        return v6r.pack_band(data)
    if (kind, cols) not in (("q4",768), ("q4",512), ("q6",512), ("q6",768)) or rows <= 0 or rows % 8:
        raise ValueError("unsupported packed band")
    slabs, width = cols // 256, codec.NATIVE[kind]
    if len(data) != rows * slabs * width:
        raise ValueError("invalid native band length")
    return b"".join(codec.encode_tile(kind, [data[(r * slabs + s) * width:(r * slabs + s + 1) * width]
                                               for r in range(t, t + 8)])
                    for s in range(slabs) for t in range(0, rows, 8))


def plan(q4, q8):
    # Reuse the deployed exporter validation, including header fields and V8 swaps.
    next(export_v8.stripe32_segments(q4, q8, stripe32=False))
    return _plan(q4, q8)


def plan_combined(image):
    """Plan the assembled Q4 tied/all-down native V8 with Q8_0 V tensors."""
    source = memoryview(image.data)
    if (len(source) != COMBINED_BYTES or image.alignment != 32
            or not 8 <= image.data_offset <= len(source) or image.data_offset % 32
            or bytes(source[:8]) != b"GGUF\x03\x00\x00\x00"):
        raise ValueError("invalid combined V8 image header or length")
    cursor = image.data_offset
    for tensor in image.tensors:
        field = tensor.field
        at = field.offset + sum(part.nbytes for part in field.parts[:-2])
        if (field.parts[-2].nbytes != 4 or field.parts[-1].nbytes != 8
                or not 0 <= at <= image.data_offset - 12
                or tensor.data_offset != cursor or tensor.n_bytes % 32
                or struct.unpack_from("<IQ", source, at) !=
                   (int(tensor.tensor_type), cursor - image.data_offset)):
            raise ValueError(f"invalid combined V8 directory extent: {tensor.name}")
        cursor += tensor.n_bytes
    if cursor != len(source):
        raise ValueError("invalid combined V8 tensor coverage")
    return _plan(image, image, combined=True)


def _plan(q4, q8, *, combined=False):
    other = {t.name: t for t in q8.tensors}
    jobs = [("gguf_metadata", None, "raw", q4.data_offset,
             1, 1, 0, memoryview(q4.data)[:q4.data_offset])]
    expected_names = {"output_norm.weight", "token_embd.weight"}
    for layer in range(12):
        for role in ("attn_k", "attn_q", "attn_output", "attn_v", "ffn_down_exps",
                     "ffn_gate_exps", "ffn_up_exps", "ffn_gate_inp", "attn_norm", "ffn_norm"):
            expected_names.add(f"blk.{layer}.{role}.weight")
    if len(q4.tensors) != len(expected_names) or {t.name for t in q4.tensors} != expected_names:
        raise ValueError("unexpected V8 tensor names")
    for base in q4.tensors:
        name = base.name
        layer = int(name.split('.')[1]) if name.startswith("blk.") else None
        kind, cols, rows, experts, band = matrix_spec(name, layer, combined=combined)
        src = other[name] if kind == "q8" else base
        expected_type = {"q4": "Q4_K", "q6": "Q6_K", "q8": "Q8_0", "raw": "F32"}[kind]
        shape = (cols,) if rows == 1 else (cols, rows)
        if experts != 1:
            shape += (experts,)
        per_row = cols * 4 if kind == "raw" else cols // (32 if kind == "q8" else 256) * {"q4":144,"q6":210,"q8":34}[kind]
        if (src.tensor_type.name != expected_type or tuple(src.shape) != shape or
                tuple(base.shape) != shape or src.n_bytes != per_row * rows * experts):
            raise ValueError(f"incompatible tensor: {name}")
        source = memoryview(q8.data if kind == "q8" else q4.data)
        if src.data_offset < 0 or src.data_offset + src.n_bytes > len(source):
            raise ValueError(f"truncated tensor: {name}")
        for expert in range(experts):
            start = src.data_offset + expert * rows * per_row
            jobs.append((name, expert if experts > 1 else None, kind, cols, rows,
                         experts, band, source[start:start + rows * per_row]))
    return jobs


def publish(jobs, output):
    if output.tell() != 0:
        raise ValueError("output must start at byte zero")
    extents = []
    ids = set()
    for name, expert, kind, cols, rows, experts, band, source in jobs:
        if (kind not in FORMATS or rows <= 0 or cols <= 0 or experts <= 0 or not source
                or (expert is not None and not 0 <= expert < experts)):
            raise ValueError("invalid extent")
        if kind == "raw":
            bands = [(0, rows, source)]
        else:
            if band <= 0 or band % 8 or rows % 8 or len(source) % rows:
                raise ValueError("invalid band geometry")
            stride = len(source) // rows
            bands = ((start, min(band, rows-start), source[start*stride:min(start+band,rows)*stride])
                     for start in range(0, rows, band))
        for start, count, data in bands:
            offset = output.tell()
            if offset % SECTOR:
                raise ValueError("output is not sector aligned")
            encoded = data if kind == "raw" else encode_band(kind, cols, count, data)
            valid = len(encoded)
            padded = (valid + SECTOR - 1) // SECTOR * SECTOR
            identity = f"{name}:{expert if expert is not None else '-'}:{start}"
            if identity in ids or not valid:
                raise ValueError("duplicate ID or empty extent")
            ids.add(identity)
            export_v8.write_segment(output, encoded)
            export_v8.write_segment(output, bytes(padded - valid))
            extents.append(dict(id=identity, name=name, expert=expert, format=FORMATS[kind],
                                cols=cols, row_start=start, rows=count, offset=offset,
                                payload_offset=offset, valid_bytes=valid, padded_bytes=padded))
    return dict(schema="tensor64-packed-v8-v1", sector_bytes=SECTOR,
                image_bytes=output.tell(), tied_embedding_head="token_embd.weight",
                ordering="source tensor directory, expert index, ascending row start",
                layouts={FORMATS["q4"]: "slab-major; eight-row tiles; 1184 bytes/tile; BE half trailers",
                         FORMATS["q6"]: "slab-major; eight-row tiles; 1680 bytes/tile; original BE half trailers",
                         FORMATS["q8"]: "slab-major; eight-row tiles; 2176 bytes/tile; original LE half scales",
                         FORMATS["raw"]: "unchanged GGUF little-endian bytes"},
                padding="zero bytes after payload through end of backing extent",
                metadata_note="gguf_metadata is original metadata only; tensor directory offsets are not packed offsets",
                extents=extents)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("q4", "q8", "output", "manifest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    paths = [p.resolve() for p in (args.q4,args.q8,args.output,args.manifest)]
    if len(set(paths)) != 4:
        parser.error("inputs and outputs must be distinct")
    for p, pin in ((args.q4, export_v8.Q4), (args.q8, export_v8.BLOB)):
        digest = subprocess.check_output(["zhash", str(p.resolve(strict=True))], text=True).split()
        if not digest or digest[0] != pin:
            raise ValueError("input does not match pinned V8 publisher release")
    sys.path.insert(0, str(Path.home() / "llama.cpp/gguf-py"))
    from gguf import GGUFReader
    jobs = plan(GGUFReader(str(args.q4), "r"), GGUFReader(str(args.q8), "r"))
    # Exclusive creation avoids overwriting an existing output or either input.
    with args.manifest.open("x") as manifest:
        created = False
        try:
            with args.output.open("xb") as out:
                created = True
                result = publish(jobs, out)
            json.dump(result, manifest, indent=2)
            manifest.write("\n")
        except BaseException:
            args.manifest.unlink()
            if created:
                args.output.unlink()
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24
