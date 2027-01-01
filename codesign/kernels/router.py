"""The V6 router program at any shape: rows x columns of 16-bit weights, one power of two a row, 32-bit float scores.

Eight rows are multiplied side by side, so rows are filled up to a multiple of eight with zero rows, whose
scores the caller ignores. Text comes from router_stage.S; only its sizes and local-memory addresses change.
Weights are the packet of benchmarks/n64/tinybrain/router_image.py: pack_router(source, cols, rows).
"""
from pathlib import Path
import random
import struct

SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/n64/tinybrain_staged_native/router_stage.S"
WEIGHTS, INPUTS, RESULT = 0x100000, 0x200000, 0x210000
CONFIG, PAGES, PAGE = 0xfc0, 0x600, 1024


def lanes(rows):
    return -(-rows // 8) * 8


def places(columns, rows):
    """Local-memory addresses of row shifts, scores and 48-bit sums."""
    n = lanes(rows)
    if columns % 64 or not 64 <= columns <= 768:
        raise ValueError("columns must be a multiple of 64 up to 768")
    for base, end in ((0xe00, CONFIG), (2 * columns, PAGES)):
        if base + 12 * n <= end:
            return base, base + 2 * n, base + 6 * n
    raise ValueError(f"{rows} rows x {columns} columns do not fit local memory")


def source(columns, rows):
    n, (shift, score, total) = lanes(rows), places(columns, rows)
    text = SOURCE.read_text()
    for old, new in (("ori t3, zero, 1535", f"ori t3, zero, {2 * columns - 1}"),
                     ("ori t1, zero, 0x9000", f"ori t1, zero, {2 * n * columns:#x}"),
                     ("ori t2, zero, 0xe00", f"ori t2, zero, {shift:#x}"),
                     ("ori t3, zero, 47", f"ori t3, zero, {2 * n - 1}"),
                     ("ori s3, zero, 36", f"ori s3, zero, {2 * n * columns // PAGE}"),
                     ("ori s4, zero, 0xe90", f"ori s4, zero, {total:#x}"),
                     ("ori a2, zero, 12", f"ori a2, zero, {columns // 64}"),
                     ("ori s1, zero, 0xe00", f"ori s1, zero, {shift:#x}"),
                     ("ori s2, zero, 0xe30", f"ori s2, zero, {score:#x}"),
                     ("ori s3, zero, 0xe90", f"ori s3, zero, {total:#x}"),
                     ("sltiu t0, s2, 0xe90", f"sltiu t0, s2, {total:#x}"),
                     ("ori t2, zero, 0xe30", f"ori t2, zero, {score:#x}"),
                     ("ori t3, zero, 95", f"ori t3, zero, {4 * n - 1}")):
        if text.count(old) != 1:
            raise ValueError(f"router_stage.S changed: {old!r}")
        text = text.replace(old, f"@{new}")  # marked, so a new size is never taken for an old one
    return text.replace("@", "")


def program(code, columns, rows, seed=4):
    """One launch with made-up weights and input. The answer is the exact sum, rounded once to a 32-bit float."""
    from event_run import Program
    pick, n = random.Random(seed), lanes(rows)
    weights = [[pick.randint(-32767, 32767) if row < rows else 0 for _ in range(columns)] for row in range(n)]
    shifts = [pick.randint(-20, -12) if row < rows else 0 for row in range(n)]
    inputs, power = [pick.randint(-32767, 32767) for _ in range(columns)], -12
    packet = b"".join(struct.pack(">8h", *(weights[row][c] for row in range(top, top + 8)))
                      for top in range(0, n, 8) for c in range(columns)) + struct.pack(f">{n}h", *shifts)
    answer = struct.pack(f">{n}f", *(sum(w * x for w, x in zip(row, inputs)) * 2. ** (power + shift) for row, shift in zip(weights, shifts)))
    dmem = bytearray(4096)
    struct.pack_into(">5I", dmem, CONFIG, WEIGHTS, 173 + power, INPUTS, RESULT, 0)
    return Program(f"router {rows}x{columns}", code, bytes(dmem), inputs=[(WEIGHTS, packet), (INPUTS, struct.pack(f">{columns}h", *inputs))],
                   outputs=[("rdram", RESULT, answer)])
