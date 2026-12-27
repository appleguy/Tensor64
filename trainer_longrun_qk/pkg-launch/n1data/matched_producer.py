"""Write compact S1 matched shards from a stream of preselected UTF-8 spans."""

from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from n1stack.manifest import file_sha256
from . import CONTEXT
from .matched import PACKING, VOCABS


@dataclass(frozen=True)
class TextCodec:
    """Caller supplies a pinned codec with automatic special tokens disabled."""

    encode: Callable[[str], Sequence[int]]
    decode: Callable[[Sequence[int]], str]


def _encode(text, key, codec):
    vocab = VOCABS[key]
    ids = list(codec.encode(text))
    if not 0 < len(ids) < CONTEXT:
        raise ValueError(f"{key} member does not fit with EOS")
    reserved = (vocab.pad, vocab.eos, vocab.bos)
    if any(not isinstance(piece, (int, np.integer)) or isinstance(piece, (bool, np.bool_))
           or not 0 <= piece < vocab.size or piece in reserved for piece in ids):
        raise ValueError(f"{key} member contains an invalid or reserved ID")
    if codec.decode(ids) != text:
        raise ValueError(f"{key} member does not round-trip")
    return [*ids, vocab.eos]


def _write_arrays(root, rows, spans, codecs):
    ids = {
        key: np.lib.format.open_memmap(
            root / f"{key}.ids.npy", mode="w+", dtype="<u2", shape=(rows, CONTEXT)
        )
        for key in VOCABS
    }
    pointers, members = array("I", [0]), array("I")
    lengths = {key: array("H") for key in VOCABS}
    row, used = 0, 0
    previous_doc, previous_end = -1, 0
    # Hash only written spans, framed by three little-endian uint32 values.
    with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as digest:
        with digest.stdin:
            for doc, start, body in spans:
                if not isinstance(body, bytes) or not body:
                    raise ValueError("Expected a nonempty UTF-8 byte span")
                end = start + len(body)
                if not (0 <= doc < 2**32 and 0 <= start < end < 2**32):
                    raise ValueError("Member identity does not fit uint32")
                if doc < previous_doc or (doc == previous_doc and start < previous_end):
                    raise ValueError("Expected source document order and nonoverlapping spans")
                text = body.decode("utf-8", errors="strict")
                enc = {key: _encode(text, key, codecs[key]) for key in VOCABS}
                width = max(map(len, enc.values()))
                if used + width > CONTEXT:
                    pointers.append(len(members) // 3)
                    row += 1
                    used = 0
                    if row == rows:
                        break
                if used == 0:
                    offsets = dict.fromkeys(VOCABS, 0)
                    for matrix in ids.values():
                        matrix[row].fill(0)
                for key, pieces in enc.items():
                    offset = offsets[key]
                    ids[key][row, offset:offset + len(pieces)] = pieces
                    lengths[key].append(len(pieces))
                    offsets[key] = offset + len(pieces)
                used += width
                members.extend((doc, start, end))
                digest.stdin.write(struct.pack("<III", doc, start, end))
                digest.stdin.write(body)
                previous_doc, previous_end = doc, end
            if used:
                pointers.append(len(members) // 3)
        stream_sha = digest.stdout.read().decode().split()
        if digest.wait() or not stream_sha:
            raise RuntimeError("Could not hash the matched member stream")
    if len(pointers) != rows + 1:
        raise ValueError(f"Source supplied {len(pointers) - 1} of {rows} requested rows")
    for key, mmap in ids.items():
        mmap.flush()
        np.save(root / f"{key}.lengths.npy", np.asarray(lengths[key], dtype="<u2"))
    np.save(root / "row_ptr.npy", np.asarray(pointers, dtype="<u4"))
    np.save(root / "members.npy", np.asarray(members, dtype="<u4").reshape(-1, 3))
    return stream_sha[0]


def write_shard(root: Path, spans: Iterable[tuple[int, int, bytes]],
                codecs: dict[str, TextCodec], *, source_sha256: str,
                rows: int, start_row: int = 0, prefix_sha256: str | None = None):
    """Group by maximum encoded member length and write one local shard.

    The input is in source document order. Byte offsets refer to the frozen
    decoded UTF-8 source. Next-fit can read one member beyond the last row.
    That member is uncommitted; resume by the last written member's byte end.
    """
    if (set(codecs) != set(VOCABS) or rows <= 0 or start_row < 0
            or (start_row == 0) != (prefix_sha256 is None)
            or not re.fullmatch("[a-f0-9]{64}", source_sha256)
            or (prefix_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", prefix_sha256))):
        raise ValueError("Invalid matched shard identity or geometry")
    root.mkdir()
    try:
        stream_sha = _write_arrays(root, rows, spans, codecs)
        manifest = {
            "format": PACKING,
            "source_sha256": source_sha256,
            "stream_sha256": stream_sha,
            "start_row": start_row,
            "rows": rows,
            "prefix_sha256": prefix_sha256,
            "tokenizers": {key: vocab.sha256 for key, vocab in VOCABS.items()},
            "files": {item.name: file_sha256(item) for item in sorted(root.glob("*.npy"))},
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        for item in root.iterdir():
            item.unlink()
        root.rmdir()
        raise
    return manifest
