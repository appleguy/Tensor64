"""Read the existing shuffled five-plane N1 pack. Never rewrite the pack."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def file_digest(path):
    return subprocess.check_output(["zhash", str(path)], text=True).split()[0]


# N1 BPE, matching the console prefix. No BOS. EOS is zero.
QUESTION = [49, 85, 394, 290, 26]
LF = 199
ANSWER = [LF, 1788, 987, 264, 26]
ROWS = 64
CONTEXT = 512
HELD_SHA = "7a4829c836fd0ac018dcdfc1bd1ca017aa162643849781f9bcc305a95de68273"


def mask_row(row, statement):
    """Weight targets, not inputs. The colon predicts the first reply piece."""
    x, y, segment, pos, weight = row
    live = x != 0
    if not np.array_equal(segment >= 0, live) or not live.any():
        raise ValueError("Invalid live positions")
    if y[-1] or not np.array_equal(y[:-1][live[:-1]], x[1:][live[:-1]]):
        raise ValueError("Expected shifted targets and a final EOS")
    if statement:
        weight[:] = live
        return 0
    weight.fill(0)
    tokens = x.tolist()
    turns = 0
    for start in np.flatnonzero(live & (pos == 0)).tolist():
        end = tokens.index(0, start) if 0 in tokens[start:] else len(tokens)
        if tokens[start:start + len(QUESTION)] != QUESTION:
            raise ValueError("Expected Question: at the start of every exchange")
        inside = False
        # Inside a reply, only LF + Question: starts a new turn.
        # Other newlines and quoted Answer: markers are reply content.
        for i in range(start, end):
            if tokens[i] != LF:
                continue
            if tokens[i:i + len(ANSWER)] == ANSWER and not inside:
                first = i + len(ANSWER)
                inside = True
            elif tokens[i+1:i+1 + len(QUESTION)] == QUESTION and inside:
                if i <= first:
                    raise ValueError("Empty reply")
                weight[first-1:i] = 1  # includes the LF before the next question
                turns += 1
                inside = False
        if not inside or first >= end:
            raise ValueError("Missing Answer: or empty final reply")
        weight[first-1:end] = 1  # includes EOS
        turns += 1
    if not turns or not np.all(weight[live & (y == 0)]):
        raise ValueError("Missing chat stop")
    return turns


def read_pack(folder: Path, mode: str):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    identity = manifest["identity"]
    # "documents" in the pack counts the entire general pool after concatenation.
    if mode == "full" and (identity["rows"], identity["showings"]) != (42, 50):
        raise ValueError("Two passes need 42 identity rows x 50 per pass, 4200 total")
    rows = np.load(folder / "planes.npy", allow_pickle=False)
    kind = np.load(folder / "kind.npy", allow_pickle=False)
    n = manifest["rows"]
    if (rows.shape != (n, 5, CONTEXT) or rows.dtype != np.int16 or n <= ROWS
            or kind.shape != (n,) or not np.isin(kind, [0, 1]).all()):
        raise ValueError("Expected chat rows [N,5,512] and binary kind")
    turns = 0
    for i, row in enumerate(rows):
        try:
            turns += mask_row(row, kind[i])
        except ValueError as e:
            raise ValueError(f"Chat row {i}: {e}") from e
    packed_turns = manifest["answer_weight"]["turns"]
    marker_facts = {}
    if turns != packed_turns:
        # The packer counts every Answer: marker, even one quoted in a reply.
        # Verify that count independently; only structural replies drive masks.
        tokens = rows[:, 0]
        width = CONTEXT - len(ANSWER) + 1
        markers = tokens[:, :width] == LF
        for offset, piece in enumerate(ANSWER[1:], start=1):
            markers &= tokens[:, offset:offset + width] == piece
        markers &= kind[:, None] == 0
        if int(markers.sum()) != packed_turns:
            raise ValueError("Answer marker count differs from the packed turns")
        marker_facts["packed_answer_markers"] = packed_turns
    # Keep all examples, including a partial final batch, with no duplicated targets.
    pad = -n % ROWS
    if pad:
        rows = np.pad(rows, ((0, pad), (0, 0), (0, 0)))
        rows[n:, 2] = -1
    used = rows[:2 * ROWS] if mode == "rehearsal" else rows
    # Per-invocation targets are also recorded by Lightning in steps.jsonl.
    facts = dict(stream_targets=int(used[:, 4].sum()),
                 stream_stops=int(((used[:, 4] != 0) & (used[:, 1] == 0)).sum()),
                 identity_rows=identity["rows"], identity_showings_per_pack=identity["showings"],
                 rows=n, pad=pad, turns=turns, targets=int(rows[:, 4].sum()),
                 statement_targets=int(rows[:n, 4].sum(axis=1)[kind == 1].sum()),
                 manifest_sha=file_digest(folder / "manifest.json"),
                 train_sha=file_digest(folder / "planes.npy"),
                 kind_sha=file_digest(folder / "kind.npy"), **marker_facts)
    return rows, facts
