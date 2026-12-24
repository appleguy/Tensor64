"""L1 R1 export: W4 pack container, trace symbols and byte fixtures.

The container is deliberately boring so a guest host build can be compared
byte for byte:

  magic ``T64L1P1\\0`` (8 bytes)
  u32 big-endian header length
  UTF-8 JSON header (sorted keys, ASCII) with every tensor's offset/size
  payload, tensors concatenated in header order

W4 payloads are ``planes`` exponent bytes followed by the planar 8x64 code
tiles and the big-endian Q0.15 scale table.  Q/K projection rows are exported in
the guest half-split RoPE layout (see ``quant.permute_interleaved_to_half_split``)
so ``t64_rope`` reproduces the trainer's interleaved rotation exactly.
"""
from __future__ import annotations

import hashlib
import json
from math import prod
import struct
from pathlib import Path

import numpy as np

from . import quant
from .architecture import (
    BANKS, EXPERTS, HEAD as HEAD_WIDTH, KV_HEADS as KV_HEADS, LETTERS,
    Q_HEADS, R1Architecture, ROW_WIDTH, SITES, STEMS, VOCAB, WIDTH,
)

ROPE_HEADS = Q_HEADS
MAGIC = b"T64L1P1\0"
SCHEMA = "t64-l1-pack-v1"

# Stage names shared with e2e_decoder_v1/e2e_core.c.
L1_STAGES = (
    "embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore",
    "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax", "engram",
)


def trace_symbols() -> dict:
    """Symbols the export keeps in the trace for the three E rereads.

    Every core visits letter 4 (site 4, 9 and 14) and then rereads its cached
    K/V once; the three rereads must stay distinguishable in the trace.
    """
    program = R1Architecture()
    rereads = [
        {
            "name": f"eread_{op.pass_index}",
            "visit": op.pass_index,
            "site": op.route_site,
            "stages": {"key": "akey", "softmax": "asoft", "value": "aval"},
            "kv": "shared with the ordinary E read of the same visit",
        }
        for op in program.rereads
    ]
    sites = [
        {"symbol": f"site_{op.route_site:02d}", "visit": op.pass_index, "letter": op.letter}
        for op in program.core
    ]
    return {"stages": list(L1_STAGES), "rereads": rereads, "sites": sites}


# ---------------------------------------------------------------------------
# container writer
# ---------------------------------------------------------------------------


class PackWriter:
    def __init__(self, config: dict, source: dict | None = None):
        self.config = dict(config)
        self.source = dict(source or {})
        self.entries: list[dict] = []
        self.blobs: list[bytes] = []
        self._offset = 0

    def _add(self, name: str, kind: str, blob: bytes, shape, planes: int = 1,
             exponents=None, **extra):
        if any(entry["name"] == name for entry in self.entries):
            raise ValueError(f"duplicate tensor {name}")
        entry = {
            "name": name,
            "kind": kind,
            "shape": list(shape),
            "planes": planes,
            "offset": self._offset,
            "nbytes": len(blob),
        }
        if exponents is not None:
            entry["exponents"] = list(exponents)
        entry.update(extra)
        self.entries.append(entry)
        self.blobs.append(blob)
        self._offset += len(blob)

    def add_w4(self, name: str, matrix: quant.W4):
        codes = np.ascontiguousarray(matrix.codes, dtype=np.int8)
        blob = (
            bytes([matrix.exponent])
            + quant.pack_codes(codes)
            + quant.pack_scales(matrix.scales)
        )
        self._add(name, "w4", blob, matrix.shape, planes=1, exponents=[matrix.exponent])

    def add_w4_stack(self, name: str, stack: quant.W4Stack):
        blobs = [bytes(int(e) for e in stack.exponents)]
        for plane in range(stack.codes.shape[0]):
            blobs.append(quant.pack_codes(stack.codes[plane]))
        for plane in range(stack.codes.shape[0]):
            blobs.append(quant.pack_scales(stack.scales[plane]))
        self._add(name, "w4", b"".join(blobs), stack.codes.shape[1:],
                  planes=stack.codes.shape[0], exponents=list(stack.exponents))

    def add_f32(self, name: str, array):
        value = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite {name}")
        self._add(name, "f32be", value.astype(">f4", copy=False).tobytes(), value.shape)

    def add_w8(self, name: str, router: quant.W8):
        blob = np.ascontiguousarray(router.codes, dtype=np.int8).tobytes() + \
            np.ascontiguousarray(router.scales, dtype=np.uint16).astype(">u2").tobytes()
        self._add(name, "w8", blob, router.codes.shape)

    def write(self, path: Path, engram_writer=None, engram_shape=None):
        """Write the container.  ``engram_writer(stream)`` streams FP16 rows."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        engram_entry = None
        if engram_writer is not None:
            engram_entry = {
                "name": "engram.rows.weight",
                "kind": "f16be",
                "shape": list(engram_shape),
                "planes": 1,
                "offset": self._offset,
                "nbytes": int(np.prod(engram_shape)) * 2,
            }
        header = {
            "schema": SCHEMA,
            "config": self.config,
            "source": self.source,
            "tensors": self.entries + ([engram_entry] if engram_entry else []),
            "trace": trace_symbols(),
        }
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
        with temp.open("wb") as stream:
            stream.write(MAGIC)
            stream.write(struct.pack(">I", len(encoded)))
            stream.write(encoded)
            for blob in self.blobs:
                stream.write(blob)
            if engram_writer is not None:
                engram_writer(stream)
            stream.flush()
        temp.replace(path)
        return path


# ---------------------------------------------------------------------------
# container reader
# ---------------------------------------------------------------------------


def tensor_directory(entries, payload_bytes=None):
    """Canonical writer order is dense. Check every logical extent before mmap access."""
    if not isinstance(entries, list):
        raise ValueError("bad tensor directory")
    tensors = {}
    cursor = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("bad tensor entry")
        name = entry.get("name")
        if not isinstance(name, str) or not name or name in tensors:
            raise ValueError("invalid or duplicate tensor name")
        shape, kind, planes = entry.get("shape"), entry.get("kind"), entry.get("planes")
        if (not isinstance(shape, list) or not all(type(v) is int and v > 0 for v in shape)
                or type(planes) is not int or planes < 1 or (planes != 1 and kind != "w4")):
            raise ValueError(f"bad dimensions for {name}")
        if kind == "w4" and len(shape) == 2:
            rows, cols = shape
            exps = entry.get("exponents")
            if (rows % 8 or cols % 4 or not isinstance(exps, list) or len(exps) != planes
                    or not all(type(x) is int and 0 <= x <= 255 for x in exps)):
                raise ValueError(f"invalid W4 directory for {name}")
            size = planes * (1 + rows * cols // 2 + 2 * ((cols + 63) // 64) * (rows // 8))
        elif kind == "w8" and len(shape) == 2:
            size = shape[0] * (shape[1] + 2)
        elif kind in ("f32be", "f16be"):
            size = prod(shape) * (4 if kind == "f32be" else 2)
        else:
            raise ValueError(f"unknown encoding for {name}")
        if (type(entry.get("offset")) is not int or entry["offset"] != cursor
                or type(entry.get("nbytes")) is not int or entry["nbytes"] != size):
            raise ValueError(f"inconsistent tensor extent for {name}")
        tensors[name] = entry
        cursor += size
    if payload_bytes is not None and cursor != payload_bytes:
        raise ValueError("payload length differs from tensor directory")
    return tensors


class Pack:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = np.memmap(self.path, dtype=np.uint8, mode="r")
        if len(self.raw) < 12 or bytes(self.raw[:8]) != MAGIC:
            raise ValueError("bad L1 pack magic")
        length = struct.unpack(">I", bytes(self.raw[8:12]))[0]
        if length > len(self.raw) - 12:
            raise ValueError("truncated L1 header")
        self.header = json.loads(bytes(self.raw[12:12 + length]).decode("ascii"))
        if self.header.get("schema") != SCHEMA:
            raise ValueError(f"unexpected schema {self.header.get('schema')}")
        self.base = 12 + length
        self.config = self.header["config"]
        if "architecture" in self.config or "architecture_sha256" in self.config:
            R1Architecture(self.config.get("refinement")).check_config(self.config)
        self.tensors = tensor_directory(self.header["tensors"], len(self.raw) - self.base)
        for entry in self.tensors.values():
            if entry["kind"] == "w4" and list(self._bytes(entry)[:entry["planes"]]) != entry["exponents"]:
                raise ValueError("payload disagrees with W4 exponent directory")
        self.trace = self.header["trace"]

    def _bytes(self, entry) -> memoryview:
        start = self.base + entry["offset"]
        return memoryview(self.raw[start:start + entry["nbytes"]])

    def f32(self, name: str) -> np.ndarray:
        entry = self.tensors[name]
        if entry["kind"] != "f32be":
            raise ValueError(f"{name} is {entry['kind']}, not f32be")
        return np.frombuffer(self._bytes(entry), dtype=">f4").astype(np.float32).reshape(
            entry["shape"])

    def w4(self, name: str):
        entry = self.tensors[name]
        if entry["kind"] != "w4":
            raise ValueError(f"{name} is {entry['kind']}, not w4")
        rows, cols = entry["shape"]
        planes = entry["planes"]
        groups = (cols + 63) // 64
        raw = self._bytes(entry)
        exponents = [int(b) for b in np.frombuffer(raw[:planes], dtype=np.uint8)]
        full_groups, tail = divmod(cols, 64)
        code_bytes = (rows // 8) * (full_groups * 256 + tail * 4)
        scale_bytes = 2 * groups * (rows // 8)
        position = planes
        codes, scales = [], []
        full_parts = []
        for plane in range(planes):
            full_parts.append(np.frombuffer(
                raw[position:position + code_bytes], dtype=np.uint8))
            position += code_bytes
        for part in full_parts:
            codes.append(quant.unpack_codes(part.tobytes(), rows, cols))
        for plane in range(planes):
            scales.append(np.frombuffer(
                raw[position:position + scale_bytes], dtype=">u2"
            ).astype(np.uint16).reshape(groups, rows // 8))
            position += scale_bytes
        if planes == 1:
            return quant.W4(codes[0], scales[0], exponents[0])
        return quant.W4Stack(np.stack(codes), np.stack(scales), tuple(exponents))

    def w8(self, name: str) -> quant.W8:
        entry = self.tensors[name]
        rows, cols = entry["shape"]
        raw = self._bytes(entry)
        codes = np.frombuffer(raw[:rows * cols], dtype=np.int8).reshape(rows, cols).copy()
        scales = np.frombuffer(raw[rows * cols:], dtype=">u2").astype(np.uint16)
        return quant.W8(codes, scales)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def engram_rows(self):
        entry = self.tensors["engram.rows.weight"]
        data = np.memmap(self.path, dtype=">f2", mode="r",
                         offset=self.base + entry["offset"], shape=tuple(entry["shape"]))
        return data


# ---------------------------------------------------------------------------
# checkpoint export
# ---------------------------------------------------------------------------

DENSE_NAMES = ("q", "k", "v", "o")
FFN_NAMES = ("gate", "up", "down")
GAINS = ("attention_gain", "ffn_gain", "reread_gain", "final_gain")


def _w4_shapes():
    shapes = {"embedding.weight": (2048, 512)}
    return shapes


def _w4_names() -> list:
    names = ["embedding.weight"]
    for index in range(STEMS + 1):
        names += [f"dense.{index}.attention.{name}.weight" for name in DENSE_NAMES]
        names += [f"dense.{index}.ffn.{name}.weight" for name in FFN_NAMES]
    for index in range(len(LETTERS)):
        names += [f"core.{index}.attention.{name}.weight" for name in DENSE_NAMES]
        names += [f"core.{index}.adapters.{a}.{b}.weight" for a in (0, 1) for b in (0, 1)]
    names += ["wide.gate.weight", "wide.up.weight", "wide.down.weight"]
    names += ["engram.key.weight", "engram.value.weight"]
    return names


def check_tensors(model: dict, *, also=()) -> None:
    """Refuse a checkpoint holding tensors that would be silently dropped.

    ``route_ema`` is the only tensor the pack leaves out on purpose: it is
    training-time routing state, and inference reads ``route_offset``.
    """
    known = {*_w4_names(), *GAINS, "route_offset", "route_ema",
             "engram.filter", "engram.rows.weight", *also}
    for index in range(len(LETTERS)):
        known.update(f"core.{index}.{name}" for name in (*FFN_NAMES, "router.weight"))
    unknown = [name for name in model if name not in known]
    if unknown:
        raise SystemExit(f"checkpoint tensors not exported: {unknown}")


def export_model(state: dict, destination: Path, *, permit_exponents=(0, 1),
                 engram_chunk: int = 65536, progress=None, w4_method="peak"):
    """Export one trainer checkpoint (``latest.pt`` state dict) to a pack."""
    model = state["model"]
    # QK-norm gains are not packed: export_n1.py reads them from the checkpoint.
    # the attention gate's weights and biases go the same way.
    check_tensors(model, also=[f"{block}.attention.{kind}" for kind in ("q_norm", "k_norm", "gate_weight", "gate_bias")
                               for block in (*(f"dense.{i}" for i in range(STEMS + 1)),
                                             *(f"core.{i}" for i in range(len(LETTERS))))])
    identity = state.get("identity", {})
    refinement = int(model["wide.gate.weight"].shape[0])
    program = R1Architecture(refinement)
    program.check_identity(identity, allow_legacy=True)
    for name, shape in {
        "embedding.weight": (VOCAB, WIDTH), "wide.gate.weight": (refinement, WIDTH),
        "wide.up.weight": (refinement, WIDTH), "wide.down.weight": (WIDTH, refinement),
        "engram.rows.weight": (sum(BANKS), ROW_WIDTH), "route_offset": (SITES, EXPERTS),
        "attention_gain": (len(program.visits), WIDTH), "ffn_gain": (len(program.visits), WIDTH),
        "reread_gain": (len(program.rereads), WIDTH),
    }.items():
        if tuple(model[name].shape) != shape:
            raise ValueError(f"R1 checkpoint shape mismatch in {name}")
    config = {
        **program.pack_config(),
        "rope_layout": "guest half-split (q/k projection rows de-interleaved)",
        "implementation": identity.get("implementation", {}),
        "torch": identity.get("torch", ""),
    }
    source = {
        "checkpoint_progress": state.get("progress"),
        "identity_spec": identity.get("spec"),
        "manifest": identity.get("manifest"),
        "seed": identity.get("seed"),
    }
    if w4_method != "peak":
        source["w4_scale_method"] = w4_method
    writer = PackWriter(config, source)
    histogram = {}
    w4_names = _w4_names()

    for name in w4_names:
        if name not in model:
            raise KeyError(f"checkpoint lacks {name}")
        weight = model[name].float().numpy() if hasattr(model[name], "numpy") else np.asarray(model[name])
        weight = np.ascontiguousarray(weight, dtype=np.float32)
        if ".attention.q." in name or ".attention.k." in name:
            # Rotate in the guest's half-split layout: permute the float rows
            # before the 8-row tiles are formed, because a tile scale covers
            # rows that the permutation separates.
            weight = quant.permute_interleaved_to_half_split(weight, HEAD_WIDTH)
        matrix = quant.quantize_w4(weight, allowed=permit_exponents, method=w4_method)
        histogram[matrix.exponent] = histogram.get(matrix.exponent, 0) + 1
        writer.add_w4(name, matrix)
        if progress:
            progress(f"w4 {name} e={matrix.exponent}")

    for index in range(len(LETTERS)):
        for name in ("gate", "up", "down"):
            key = f"core.{index}.{name}"
            weight = np.asarray(model[key])
            stack = quant.quantize_w4_stack(weight, allowed=permit_exponents, method=w4_method)
            for exponent in stack.exponents:
                histogram[exponent] = histogram.get(exponent, 0) + 1
            writer.add_w4_stack(f"core.{index}.{name}", stack)
        writer.add_w8(f"core.{index}.router.weight", quant.quantize_w8(np.asarray(model[f"core.{index}.router.weight"])))

    for name in GAINS:
        writer.add_f32(name, np.asarray(model[name]))
    writer.add_f32("route_offset", np.asarray(model["route_offset"]))
    writer.add_f32("engram.filter", np.asarray(model["engram.filter"]))

    def engram_writer(stream):
        table = model["engram.rows.weight"]
        rows = int(table.shape[0])
        for start in range(0, rows, engram_chunk):
            stop = min(rows, start + engram_chunk)
            block = np.asarray(table[start:stop], dtype=np.float32)
            stream.write(np.ascontiguousarray(block).astype(">f2", copy=False).tobytes())

    path = writer.write(destination, engram_writer=engram_writer,
                        engram_shape=tuple(model["engram.rows.weight"].shape))
    total = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    manifest = {
        "schema": SCHEMA,
        "path": str(path),
        "bytes": total,
        "sha256": digest.hexdigest(),
        "architecture": program.document(),
        "exponent_histogram": {str(k): v for k, v in sorted(histogram.items())},
        "config": config,
    }
    if w4_method != "peak":
        manifest["w4_scale_method"] = w4_method
    manifest_path = path.with_suffix(path.suffix + ".json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# byte fixtures for the host C oracle
# ---------------------------------------------------------------------------

FIXTURE_MAGIC = b"T64F1\0\0\0"


def fixture_payload(weight, vectors, exponent=None, allowed=(0, 1)) -> bytes:
    matrix = quant.quantize_w4(weight, exponent, allowed)
    rows, cols = matrix.shape
    blobs = [
        FIXTURE_MAGIC,
        struct.pack(">IIII", rows, cols, matrix.exponent, len(vectors)),
        quant.pack_codes(matrix.codes),
        quant.pack_scales(matrix.scales),
    ]
    for vector in vectors:
        codes, scale = quant.quantize_act(vector)
        q6 = quant.gemv_q6(matrix.codes, matrix.scales, matrix.exponent, codes)
        values = quant.q6_to_f32(q6, scale)
        blobs.append(struct.pack(">f", float(scale)))
        blobs.append(np.ascontiguousarray(codes, dtype="<i2").tobytes())
        blobs.append(np.ascontiguousarray(q6, dtype="<i4").tobytes())
        blobs.append(np.ascontiguousarray(values, dtype="<f4").tobytes())
    return b"".join(blobs)


def write_fixture(directory: Path, name: str, weight, vectors, exponent=None,
                  allowed=(0, 1)) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = fixture_payload(weight, vectors, exponent, allowed)
    path = directory / f"{name}.t64f"
    path.write_bytes(payload)
    matrix = quant.quantize_w4(weight, exponent, allowed)
    meta = {
        "name": name,
        "file": str(path),
        "bytes": len(payload),
        "rows": int(matrix.shape[0]),
        "cols": int(matrix.shape[1]),
        "exponent": int(matrix.exponent),
        "vectors": len(vectors),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return meta


def standard_fixture_matrices(seed: int = 11):
    """Deterministic matrices that exercise sign, saturation, ties and a tail."""
    rng = np.random.default_rng(seed)
    aligned = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
    aligned[0] = np.linspace(-0.2, 0.3, 128)          # asymmetric positive tail
    aligned[1] = np.linspace(0.3, -0.2, 128)          # asymmetric negative tail
    aligned[2, :] = 0.0                               # zero tile row block
    aligned[3, :16] = 2.0                             # saturation
    aligned[4, :16] = -2.0
    tail = (rng.standard_normal((64, 72)) * 0.05).astype(np.float32)
    tail[0] = np.linspace(-0.1, 0.1, 72)
    adapter_a = (rng.standard_normal((64, 512)) * 0.02).astype(np.float32)
    adapter_b = (rng.standard_normal((512, 64)) * 0.001).astype(np.float32)
    return {"aligned": aligned, "tail": tail, "adapter_a": adapter_a, "adapter_b": adapter_b}


def standard_fixture_vectors(cols: int, seed: int = 12):
    rng = np.random.default_rng(seed)
    vectors = [
        np.zeros(cols, dtype=np.float32),
        np.full(cols, 8191.0 / 8191 * 0.7, dtype=np.float32),
        np.full(cols, -0.7, dtype=np.float32),
        (rng.standard_normal(cols) * 0.3).astype(np.float32),
        (rng.standard_normal(cols) * 2.0).astype(np.float32),
        np.linspace(-1.0, 1.0, cols).astype(np.float32),
        np.where(np.arange(cols) % 2, 0.5, -0.5).astype(np.float32),
        np.float32(1e-9) * rng.standard_normal(cols).astype(np.float32),
    ]
    return vectors


def write_standard_fixtures(directory: Path) -> dict:
    matrices = standard_fixture_matrices()
    manifests = {}
    for name in ("aligned", "tail"):
        matrix = matrices[name]
        vectors = standard_fixture_vectors(matrix.shape[1])
        manifests[name] = write_fixture(directory, f"gemv_{name}", matrix, vectors)
    return manifests
