"""Read the deployed Falcon T64FHM01 pack without importing runtime code."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

import numpy as np


MAGIC = b"T64FHM01"
HEADER_BYTES = 256
DIRECTORY_ENTRY_BYTES = 32
FALCON_LAYER_ROLES = (
    "in_proj", "q_proj", "k_proj", "v_proj", "o_proj",
    "out_proj", "gate_proj", "up_proj", "down_proj",
)


@dataclass(frozen=True)
class PackHeader:
    version: int
    total_bytes: int
    vocab: int
    hidden: int
    layers: int
    ffn: int
    q_heads: int
    kv_heads: int
    head_dim: int
    group_size: int
    max_slab_rows: int
    directory_offset: int
    tensor_count: int
    params_offset: int


@dataclass(frozen=True)
class TensorEntry:
    index: int
    name: str
    rows: int
    cols: int
    slab_rows: int
    slab_count: int
    offset: int
    slab_bytes: int
    code_bytes_per_slab: int
    true_rows: int

    @property
    def byte_length(self) -> int:
        return self.slab_count * self.slab_bytes

    @property
    def code_bytes_total(self) -> int:
        return self.slab_count * self.code_bytes_per_slab

    @property
    def metadata_bytes_total(self) -> int:
        return self.byte_length - self.code_bytes_total


def _be32(buf: bytes, offset: int) -> int:
    return struct.unpack_from(">I", buf, offset)[0]


def tensor_name(index: int) -> str:
    if index == 0:
        return "embedding_vocab.weight"
    logical = index - 1
    layer, role = divmod(logical, len(FALCON_LAYER_ROLES))
    return f"layer.{layer}.{FALCON_LAYER_ROLES[role]}.weight"


def read_header(path: str | Path) -> PackHeader:
    with Path(path).open("rb") as stream:
        header = stream.read(HEADER_BYTES)
    if len(header) != HEADER_BYTES:
        raise ValueError("truncated T64F header")
    if header[:8] != MAGIC:
        raise ValueError(f"bad T64F magic {header[:8]!r}")
    return PackHeader(
        version=_be32(header, 8),
        total_bytes=_be32(header, 12),
        vocab=_be32(header, 16),
        hidden=_be32(header, 20),
        layers=_be32(header, 24),
        ffn=_be32(header, 28),
        q_heads=_be32(header, 32),
        kv_heads=_be32(header, 36),
        head_dim=_be32(header, 40),
        group_size=_be32(header, 44),
        max_slab_rows=_be32(header, 48),
        directory_offset=_be32(header, 52),
        tensor_count=_be32(header, 56),
        params_offset=_be32(header, 60),
    )


def read_directory(path: str | Path) -> list[TensorEntry]:
    pack_path = Path(path)
    header = read_header(pack_path)
    with pack_path.open("rb") as stream:
        stream.seek(header.directory_offset)
        raw = stream.read(header.tensor_count * DIRECTORY_ENTRY_BYTES)
    if len(raw) != header.tensor_count * DIRECTORY_ENTRY_BYTES:
        raise ValueError("truncated T64F tensor directory")

    entries: list[TensorEntry] = []
    for index in range(header.tensor_count):
        values = struct.unpack_from(">8I", raw, index * DIRECTORY_ENTRY_BYTES)
        entry = TensorEntry(index, tensor_name(index), *values)
        if entry.cols % header.group_size:
            raise ValueError(f"{entry.name}: cols not divisible by group size")
        groups = entry.cols // header.group_size
        expected_codes = groups * entry.slab_rows * (header.group_size // 2)
        expected_metadata = groups * entry.slab_rows * 4
        if entry.code_bytes_per_slab != expected_codes:
            raise ValueError(
                f"{entry.name}: code bytes {entry.code_bytes_per_slab} != "
                f"expected {expected_codes}"
            )
        if entry.slab_bytes != expected_codes + expected_metadata:
            raise ValueError(
                f"{entry.name}: slab bytes {entry.slab_bytes} != expected "
                f"{expected_codes + expected_metadata}"
            )
        if entry.rows != entry.slab_rows * entry.slab_count:
            raise ValueError(f"{entry.name}: rows/slab geometry is inconsistent")
        if entry.offset + entry.byte_length > header.total_bytes:
            raise ValueError(f"{entry.name}: byte range exceeds pack")
        entries.append(entry)
    return entries


def find_tensor(path: str | Path, name: str) -> TensorEntry:
    for entry in read_directory(path):
        if entry.name == name:
            return entry
    raise KeyError(name)


def pack_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def bf16_bits_to_float(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", (bits & 0xFFFF) << 16))[0]


def decode_quantized_tensor(
    path: str | Path, entry: TensorEntry, *, group_size: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return logical UINT4 codes and BF16-expanded scale/bias arrays.

    Physical rows-in-lanes packing is erased here on purpose; it belongs only
    in the layout overlay, not in the ONNX semantic workload.
    """
    if group_size != 64:
        raise ValueError("T64FHM01 Falcon pack currently requires group size 64")
    groups = entry.cols // group_size
    codes = np.empty((entry.true_rows, entry.cols), dtype=np.uint8)
    scales = np.empty((entry.true_rows, groups), dtype=np.float32)
    biases = np.empty((entry.true_rows, groups), dtype=np.float32)

    with Path(path).open("rb") as stream:
        for slab_index in range(entry.slab_count):
            stream.seek(entry.offset + slab_index * entry.slab_bytes)
            slab = stream.read(entry.slab_bytes)
            if len(slab) != entry.slab_bytes:
                raise ValueError(f"{entry.name}: truncated slab {slab_index}")
            rows_here = min(
                entry.slab_rows,
                max(0, entry.true_rows - slab_index * entry.slab_rows),
            )
            for row in range(rows_here):
                logical_row = slab_index * entry.slab_rows + row
                for group in range(groups):
                    meta_offset = (
                        entry.code_bytes_per_slab
                        + (group * entry.slab_rows + row) * 4
                    )
                    meta_word = struct.unpack_from(">I", slab, meta_offset)[0]
                    scales[logical_row, group] = bf16_bits_to_float(meta_word >> 16)
                    biases[logical_row, group] = bf16_bits_to_float(meta_word)

                    block_start = (
                        group * entry.slab_rows * 32 + (row // 8) * 256
                    )
                    row_lane = row % 8
                    col_base = group * group_size
                    for lane in range(16):
                        lane_offset = block_start + lane * 16 + row_lane * 2
                        word = struct.unpack_from(">H", slab, lane_offset)[0]
                        for nibble in range(4):
                            code = (word // (16 ** nibble)) % 16
                            codes[logical_row, col_base + lane * 4 + nibble] = code
    return codes, scales, biases
