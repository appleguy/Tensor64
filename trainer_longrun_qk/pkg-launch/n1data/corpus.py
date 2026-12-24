"""Frozen pretokenized source intervals, eligibility checks and historical audit."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import (CONTEXT, SEGMENT, SUPERVISION, POSITION, X, Y,
               LONG_DOCUMENTS, LongDocumentRows)
from .documents import iter_documents

SOURCE_SHA = "3d83caf8e20dd644c045f8ee1669be00a40b7dc1126e8c73dbc07edace3847c8"
HOLDOUT_SHA = "5203b4c5831a620b311dc761ef9afa48780b6815cc928db4357e2c9772027f46"
TOKENIZER_SHA = "7f2324a941e383dbc766e852b9be4a3c178a5e1184935401d55bac2b916672f9"
PACKING = "n1data_pack_rows"
POLICY = "packer_segments"
GLOBAL_ROWS = 64
SEED = 121216
LIMIT = 16384
SOURCES = ("fineweb", "dclm", "cosmopedia", "finephrase")


@dataclass(frozen=True)
class Stream:
    name: str
    tokens: np.ndarray
    start: int
    end: int
    weight: int
    excluded: tuple[tuple[int, int], ...]


def _read(path, pin):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("input manifest digest mismatch")
    return json.loads(raw)


def streams(source, holdout):
    src, held = _read(source, SOURCE_SHA), _read(holdout, HOLDOUT_SHA)
    if src["tokenizer_sha256"] != TOKENIZER_SHA or held["tokenizer_sha256"] != TOKENIZER_SHA:
        raise ValueError("wrong tokenizer")
    if tuple(r["name"] for r in src["ranges"]) != SOURCES:
        raise ValueError("source mix mismatch")
    for r in src["ranges"]:
        key = r["name"]
        skip = held["dedup"]["eval_intervals"][key]
        if r["source"] != skip["source"] or not skip["union"]:
            raise ValueError("unmatched evaluation exclusions")
        tokens = np.memmap(r["source"], dtype="<u2", mode="r")
        if tokens[r["stop"]] != 0:
            raise ValueError("closing EOS missing at historical range end")
        yield Stream(key, tokens, r["start"], r["stop"] + 1, r["rows"],
                     tuple(map(tuple, skip["union"])))


def _held_ranges(stream: Stream):
    """Include entire documents touching an evaluation range, even at its edges."""
    t = stream.tokens
    for left, right in stream.excluded:
        if not 0 <= left < right <= len(t):
            raise ValueError("invalid held-out range")
        if stream.start < right and left < stream.end:
            raise ValueError("training and held-out source intervals intersect")
        # Include the full document to which an in-range EOS belongs.
        lo = left - 1
        while lo > 0 and t[lo] != 0:
            lo -= 1
        hi = right
        if t[hi - 1] != 0:
            while hi < len(t) and t[hi] != 0:
                hi += 1
            hi = min(len(t), hi + 1)
        yield max(0, lo), hi


def held_digests(stream: Stream):
    for lo, hi in _held_ranges(stream):
        yield from (d.digest for d in iter_documents(stream.tokens, lo, hi))


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def audit_long(directory: Path, *, chunk=512):
    """One sequential, read-only pass. Report only aggregate counts and hashes."""
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("invalid audit batch")
    info = _read(directory / "manifest.json", HOLDOUT_SHA)
    train = info["train"]
    source = directory / "train.npy"
    raw = np.load(source, mmap_mode="r", allow_pickle=False)
    rows = LongDocumentRows(raw)
    if (not raw.flags.c_contiguous or raw.offset + raw.nbytes != source.stat().st_size
            or len(rows) != train["rows"] or len(rows) != info["steps"] * GLOBAL_ROWS):
        raise ValueError("long file layout differs")
    with source.open("rb") as f:
        digest = hashlib.sha256(f.read(raw.offset))
    counts = dict(targets=0, boundaries=0, unreset=0, rows_changed=0, live_positions_changed=0)
    for start in range(0, len(rows), chunk):
        section = slice(start, start + chunk)
        original = raw[section]
        digest.update(memoryview(original).cast("B"))
        b = rows[section]
        if any(not np.array_equal(original[:, i], b[:, i]) for i in (X, Y, SUPERVISION)):
            raise ValueError("long adapter changed inputs, labels or supervision")
        live = b[:, SUPERVISION] == 1
        boundary = (b[:, Y, :-1] == 0) & live[:, 1:]
        seg, pos = b[:, SEGMENT], b[:, POSITION]
        old_seg = original[:, SEGMENT]
        if (not np.array_equal(np.diff(seg, axis=1) == 1, boundary)
                or not np.array_equal((pos[:, 1:] == 0) & live[:, 1:], boundary)
                or np.any((np.diff(pos, axis=1) != 1) & live[:, 1:] & ~boundary)
                or np.any(seg[:, 0] != 0) or np.any(pos[:, 0] != 0)
                or np.any((seg != -1) & ~live) or np.any((pos != 0) & ~live)):
            raise ValueError("reset or padding contract failed")
        changed = live & ((old_seg != seg) | (original[:, POSITION] != pos))
        counts["targets"] += int(live.sum())
        counts["boundaries"] += int(boundary.sum())
        counts["unreset"] += int((boundary & (np.diff(old_seg, axis=1) == 0)).sum())
        counts["rows_changed"] += int(changed.any(axis=1).sum())
        counts["live_positions_changed"] += int(changed.sum())
    if digest.hexdigest() != train["sha256"] or counts["targets"] != train["targets"]:
        raise ValueError("long source bytes or target count differ")
    return dict(policy=LONG_DOCUMENTS, rows=len(rows), train_sha256=digest.hexdigest(),
                data_sha256=HOLDOUT_SHA, **counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-long", type=Path, required=True, help="verify a read-only historical pack")
    print(json.dumps(audit_long(p.parse_args().audit_long),sort_keys=True))


if __name__ == "__main__":
    main()
