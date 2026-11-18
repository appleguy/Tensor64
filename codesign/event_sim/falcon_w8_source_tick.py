"""Lower the held Falcon W8 source path to ordered, unpriced decode events."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

BANK_SHA = "ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1"
SOURCE_REV = "440b13f849ed51cefb6f0675737678c0c93865da"
MATRIX_OPS = ("in", "q", "k", "v", "o", "mamba_out", "gate", "up", "down")
SECTOR = 512
LIMIT = 16
VOCAB = 32768
HEAD_ROWS = 1024
LBA = 10_000_000


@dataclass(frozen=True)
class Entry:
    rows: int
    cols: int
    slab_rows: int
    count: int
    offset: int
    slab_bytes: int
    code_bytes: int
    true_rows: int


def entries(bank: bytes):
    if hashlib.sha256(bank).hexdigest() != BANK_SHA:
        raise ValueError("held source Tick requires the pinned W8 bank")
    magic, *h = struct.unpack_from(">8s26I", bank)
    _, total, vocab, dim, layers = h[:5]
    directory, count = h[11:13]
    if (magic, h[0], vocab, dim, layers, h[9], count) != (b"T64FHW01", 1, VOCAB, 512, 24, 32, 217):
        raise ValueError("incorrect W8 bank layout")
    result = [Entry(*struct.unpack_from(">8I", bank, directory + 32 * i)) for i in range(count)]
    previous_end = 0
    for e in result:
        if (e.rows != e.slab_rows * e.count or not 0 < e.true_rows <= e.rows or
                not e.count or e.cols % 32 or e.offset % 16 or
                e.code_bytes != e.slab_rows * e.cols or e.slab_bytes != e.code_bytes * 9 // 8 or
                e.offset < previous_end or e.offset + e.slab_bytes * e.count > total):
            raise ValueError("unexpected W8 matrix extent or dimensions")
        previous_end = e.offset + e.slab_bytes * e.count
    return result


def card_commands(offset: int, length: int):
    """Raw cart calls at steady state, assuming an 8-byte-aligned slab buffer."""
    copied = 0
    ops = []
    while length > 0:
        skip = offset % SECTOR
        direct = not skip and length >= SECTOR and copied % 8 == 0
        count = min(LIMIT, length // SECTOR if direct else (skip + length + SECTOR - 1) // SECTOR)
        usable = min(length, count * SECTOR - skip)
        ops.append((LBA + offset // SECTOR, count, direct, usable))
        copied += usable
        offset += usable
        length -= usable
    return ops


def lower(tensors: list[Entry], token: int):
    """No sizes for unpriced non-matrix CPU work and no inferred engine occupancy."""
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("embedding token out of range")
    head = tensors[0]
    if (head.rows, head.cols, head.slab_rows, head.count) != (VOCAB, 512, HEAD_ROWS, 32):
        raise ValueError("unexpected head geometry")
    events = []

    def emit(resource, phase, op, **kwargs):
        i = len(events)
        events.append(dict(index=i, after=i - 1 if i else None, resource=resource,
                           phase=phase, op=op, time_ticks=None, **kwargs))

    def read(phase, ifile, slab):
        t = tensors[ifile]
        offset = t.offset + t.slab_bytes * slab
        calls = card_commands(offset, t.slab_bytes)
        sizes = Counter(n for _, n, _, _ in calls)
        emit("SD_COMMAND_BLOCKING", phase, "read_slab", tensor=ifile, slab=slab,
             payload_bytes=t.slab_bytes, sector_bytes=sum(n * SECTOR for _, n, _, _ in calls),
             commands=len(calls), command_histogram=dict(sorted(sizes.items())),
             first_lba=calls[0][0], last_lba=calls[-1][0] + calls[-1][1] - 1,
             bounce_copy_bytes=sum(n for _, _, direct, n in calls if not direct))

    def gemv(phase, ifile, slab):
        t = tensors[ifile]
        read(phase, ifile, slab)
        emit("CPU", phase, "scalar_w8_gemv", tensor=ifile, slab=slab, macs=t.slab_rows * t.cols)

    read("embedding", 0, token // HEAD_ROWS)
    emit("CPU", "embedding", "decode_and_scale_row", values=512)
    for layer in range(24):
        phase = f"layer{layer:02d}"
        emit("CPU", phase, "input_norm_quant")
        for j, op in enumerate(MATRIX_OPS):
            ifile = 1 + len(MATRIX_OPS) * layer + j
            for slab in range(tensors[ifile].count):
                gemv(phase, ifile, slab)
            if op in ("in", "v", "o", "mamba_out", "up", "down"):
                emit("CPU", phase, {
                    "in": "mamba_step", "v": "rope_kv_attention_quant",
                    "o": "attention_residual_mamba_quant", "mamba_out": "mamba_residual_ffn_norm_quant",
                    "up": "silu_product_quant", "down": "ffn_residual",
                }[op])
    emit("CPU", "head", "final_norm_quant")
    for slab in range(head.count):
        gemv("head", 0, slab)
        emit("CPU", "head", "greedy_and_logits_crc", vocab_rows=HEAD_ROWS)

    sections = {k: Counter() for k in ("embedding", "body", "head")}
    for e in events:
        part = sections[e["phase"] if e["phase"] in ("embedding", "head") else "body"]
        part["events"] += 1
        for k in ("payload_bytes", "sector_bytes", "commands", "bounce_copy_bytes", "macs"):
            part[k] += e.get(k, 0)
    total = Counter()
    for c in sections.values():
        total.update(c)
    return {"evidence": "STATIC_SOURCE_AND_BANK; not measured service or an emulator run",
            "source_commit": SOURCE_REV, "bank_sha256": BANK_SHA, "embedding_token": token,
            "scope": "steady decode embedding to full head; excludes setup, prefill, display and retry",
            "unknown": ["blocking SD command service", "CPU work time", "actual RSP/SP DMA/PI occupancy"],
            "prediction_ms": None, "sections": sections, "total": total, "events": events}


def milestone_deltas(events):
    """Counters between first-token boundaries, relative to embedding entry.

    The payload/MAC columns describe both backends. Only the raw SD backend
    has the listed raw sector/command/bounce work. No filesystem or setup I/O
    (including directory reads) is included.
    """
    marks = (
        ("embedding_read", "embedding", "read_slab"),
        ("embedding_row", "embedding", "decode_and_scale_row"),
        ("first_body_read", "layer00", "read_slab"),
        ("first_body_gemv", "layer00", "scalar_w8_gemv"),
        ("body_done", "layer23", "ffn_residual"),
        ("first_head_crc", "head", "greedy_and_logits_crc"),
    )
    fields = ("payload_bytes", "sector_bytes", "commands", "bounce_copy_bytes", "macs")
    cursor = 0
    delta = Counter()
    result = {}
    last_head_crc = max((e["index"] for e in events if e["op"] == "greedy_and_logits_crc"), default=-1)
    for expected_index, event in enumerate(events):
        if event["index"] != expected_index or event["after"] != (expected_index - 1 if expected_index else None):
            raise ValueError("expected sequential source events")
        for field in fields:
            delta[field] += event.get(field, 0)
        if cursor < len(marks) and (event["phase"], event["op"]) == marks[cursor][1:]:
            label = marks[cursor][0]
            cursor += 1
        elif cursor == len(marks) and event["index"] == last_head_crc:
            label = "full_head_crc"
        else:
            continue
        result[label] = dict(last_event=event["index"], **delta)
        delta.clear()
    if tuple(result) != tuple(m[0] for m in marks) + ("full_head_crc",) or delta:
        raise ValueError("incomplete source-token milestones")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("--token", type=int, required=True)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--milestones", action="store_true", help="include first-token counter deltas")
    a = ap.parse_args()
    result = lower(entries(a.bank.read_bytes()), a.token)
    if a.milestones:
        result["milestone_deltas"] = milestone_deltas(result["events"])
    if a.summary:
        del result["events"]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
