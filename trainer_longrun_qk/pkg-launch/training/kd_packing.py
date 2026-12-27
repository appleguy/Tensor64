"""Packing contracts for KD (numpy only). Row formats are selected explicitly:

* legacy_rows_of: data-cut-bestfit-c512 (segments derived from EOS-as-previous-input; see kd-next DESIGN.md).
* n1data_pack_rows: rows from `n1data.pack_rows` (stack commit 65d0ff4): int32 (5, T) x, y, segment, position,
  supervision. Segments are explicit (a new segment per non-continuing record), padding is x=0, y=0, segment -1,
  position 0, supervision 0 and only trails the row, attention is live where segment >= 0, and carried overlap
  tokens are live but unsupervised. The packer's supervision plane is the only target mask; no label is inferred.
"""
from __future__ import annotations

import hashlib

import numpy as np

from n1data.matched import PACKING as MATCHED, VOCABS

X, Y, SEG, POS, MASK = range(5)


LEGACY, N1DATA = "legacy_rows_of", "n1data_pack_rows"


def row_digests(rows: np.ndarray) -> np.ndarray:
    """sha256 per training row over all five planes (input, target, segment, position, mask)."""
    rows = np.ascontiguousarray(rows)
    out = np.empty((len(rows), 32), np.uint8)
    for i, row in enumerate(rows):
        out[i] = np.frombuffer(hashlib.sha256(np.ascontiguousarray(row, dtype="<i4").tobytes()).digest(), np.uint8)
    return out


def rows_of_planes(x, y):
    """The packer's own derivation of (seg, pos, mask) from input and target planes.

    Identical to `rows_of` in pack_ctx.py as copied in verify_long_cut.py:27-36 (scratch) and called by
    pack_bestfit_c512.py:80: a segment starts at column 0 and after every input token 0 (padding; EOS is never
    an input); position counts from the segment start; a target is valid when the input is not 0 and the target
    is not negative.
    """
    x = np.asarray(x, dtype=np.int32)
    y = np.asarray(y, dtype=np.int32)
    w = x.shape[1]
    add = np.arange(w, dtype=np.int32)[None, :]
    start = np.zeros(x.shape, dtype=bool)
    start[:, 0] = True
    start[:, 1:] = x[:, :-1] == 0
    pos = add - np.maximum.accumulate(np.where(start, add, 0), axis=1)
    seg = start.cumsum(axis=1) - 1
    valid = (x > 0) & (y >= 0)
    return seg, pos, valid.astype(np.int32)


def _check_legacy(rows: np.ndarray) -> dict:
    """Packing contract of data-cut-bestfit-c512 (see DESIGN.md). Returns boundary counts; never changes rows.

    * rows are (n, 5, T) = input, target, segment, position, mask;
    * segment, position and mask equal the packer's derivation from input and target (rows_of);
    * the mask is a target-validity flag. A valid target is the true next source token of the input, so the last
      column may be valid, and a target may differ from the next input (piece boundary) without error;
    * EOS (0) is a legal target and never an input.
    Any other deviation raises ValueError: the cache would no longer be aligned with what the trainer supervises.
    """
    rows = np.asarray(rows)
    if rows.ndim != 3 or rows.shape[1] != 5:
        raise ValueError("training rows must be (rows, 5, context)")
    x, y, seg, pos, mask = (rows[:, i].astype(np.int32) for i in range(5))
    if x.min() < 0 or y.min() < 0:
        raise ValueError("negative token ids")
    want_seg, want_pos, want_mask = rows_of_planes(x, y)
    if not np.array_equal(mask, want_mask):
        raise ValueError("mask is not the packer's validity rule (input > 0 and target >= 0)")
    if not np.array_equal(seg, want_seg) or not np.array_equal(pos, want_pos):
        raise ValueError("segment or position planes differ from the packer's derivation")
    return _classify_legacy(rows)


def check_prepacked(rows: np.ndarray) -> dict:
    """Contract of `n1data.pack_rows` rows. Raises ValueError on any deviation; returns counts."""
    rows = np.asarray(rows)
    if rows.ndim != 3 or rows.shape[1] != 5 or rows.dtype.kind not in "iu":
        raise ValueError("prepacked rows must be an integer array (rows, 5, context)")
    x, y, seg, pos, sup = (rows[:, i].astype(np.int64) for i in range(5))
    live = seg >= 0
    if x.min() < 0 or y.min() < 0 or seg.min() < -1 or pos.min() < 0:
        raise ValueError("negative token, position or segment id other than -1 padding")
    if not np.array_equal(live, x > 0):
        raise ValueError("live positions (segment >= 0) must be exactly the positions with input > 0")
    if not live[:, 0].all() or bool((live[:, 1:] & ~live[:, :-1]).any()):
        raise ValueError("padding must be trailing and rows must start live")
    pad = ~live
    if bool((y[pad] != 0).any() or (pos[pad] != 0).any() or (sup[pad] != 0).any()):
        raise ValueError("padding must be y=0, position=0, supervision=0")
    if sup.min() < 0 or sup.max() > 1 or bool((sup.astype(bool) & pad).any()):
        raise ValueError("supervision must be 0/1 and only on live positions")
    both = live[:, 1:] & live[:, :-1]
    step = seg[:, 1:] - seg[:, :-1]
    if bool((seg[:, 0] != 0).any()) or bool((both & ~np.isin(step, (0, 1))).any()):
        raise ValueError("segments must start at 0 and grow by at most one")
    new = np.concatenate([live[:, :1], both & (step == 1)], axis=1)         # explicit segment starts
    cont = np.concatenate([np.zeros_like(live[:, :1]), both & (step == 0)], axis=1)
    prev_pos = np.concatenate([np.zeros_like(pos[:, :1]), pos[:, :-1]], axis=1)
    if bool((new & (pos != 0)).any()) or bool((cont & (pos != prev_pos + 1)).any()):
        raise ValueError("position must be 0 at a segment start and advance by one inside a segment")
    eos = sup.astype(bool)[:, :-1] & (y[:, :-1] == 0)
    if bool((eos & both & (step == 0)).any()):
        raise ValueError("a supervised EOS must be followed by a new segment or padding")
    return classify_prepacked(rows)


def classify_prepacked(rows) -> dict:
    """Boundary counts from explicit planes only (segment starts, padding, supervision); no label comparison."""
    rows = np.asarray(rows)
    seg, sup = rows[:, SEG].astype(np.int64), rows[:, MASK].astype(bool)
    live = seg >= 0
    return dict(rows=len(rows), live=int(live.sum()), padding=int((~live).sum()), supervised=int(sup.sum()),
                unsupervised_live=int((live & ~sup).sum()),
                supervised_eos=int((sup & (rows[:, Y] == 0)).sum()),
                segment_starts=int((live[:, 1:] & live[:, :-1] & (seg[:, 1:] != seg[:, :-1])).sum()),
                row_end_supervised=int(sup[:, -1].sum()))


def check_matched(rows):
    """KLM consumes real EOS separators. EOS is a target, never a live input for loss."""
    vocab = VOCABS["klm4k"]
    if rows.ndim != 3 or rows.shape[1] != 5 or rows.dtype.kind not in "iu":
        raise ValueError("Expected five integer planes for matched KLM")
    x, y, seg, pos, mask = rows.transpose(1, 0, 2)
    pad, end = x == vocab.pad, x == vocab.eos
    live = ~(pad | end)
    if ((x < 0).any() or (x >= vocab.size).any() or (x == vocab.bos).any()
            or not live[:, 0].all() or live[:, -1].any()
            or (pad[:, :-1] & ~pad[:, 1:]).any() or (end[:, :-1] & end[:, 1:]).any()
            or (live[:, :-1] & pad[:, 1:]).any()):
        raise ValueError("Expected whole matched KLM members with EOS and trailing padding")
    targets = np.where(live, np.roll(x, -1, axis=1), vocab.pad)
    columns = np.arange(x.shape[1])
    offsets = np.maximum.accumulate(np.where(end, columns + 1, 0), axis=1)
    if (not np.array_equal(mask, live) or not np.array_equal(y, targets)
            or not np.array_equal(seg, np.where(live, end.cumsum(1), -1))
            or not np.array_equal(pos, np.where(live, columns - offsets, 0))):
        raise ValueError("KLM target, mask or document reset mismatch")
    return dict(rows=len(rows), supervised=int(live.sum()), supervised_eos=int(end.sum()),
                padding=int(pad.sum()))


def check_packing(rows: np.ndarray, contract: str = LEGACY) -> dict:
    """Validate rows under an explicit contract; never changes them. Returns boundary counts."""
    if contract == MATCHED:
        return check_matched(rows)
    if contract == N1DATA:
        return check_prepacked(rows)
    if contract == LEGACY:
        return _check_legacy(rows)
    raise ValueError(f"unknown packing contract {contract!r}")


def check_packing_chunked(rows, contract: str = LEGACY, chunk: int = 2048) -> dict:
    """check_packing over slices of `chunk` rows (rows may be a memory map); counts are summed. Same result and
    same errors as the whole-array check, with peak memory bounded by one chunk."""
    total = {}
    for a in range(0, len(rows), chunk):
        part = check_packing(np.asarray(rows[a:a + chunk]), contract)
        for key, value in part.items():
            total[key] = total.get(key, 0) + value
    return total or check_packing(np.asarray(rows), contract)


def classify(rows, contract: str = LEGACY) -> dict:
    if contract == MATCHED:
        return check_matched(rows)
    return classify_prepacked(rows) if contract == N1DATA else _classify_legacy(rows)


def _classify_legacy(rows) -> dict:
    """Counts of boundary kinds among valid targets. KD applies at every valid target alike.

    * piece_break: t < T-1, valid, y[t] != x[t+1]: the next input starts another piece.
      eos_break: such a position whose target is EOS (document ended); cut_break: target is a real token
      (the document continues in another piece or row).
    * row_end: the last column, valid; its target is the true next source token (or EOS), not x shifted.
    * seg_change: seg[t+1] != seg[t] (only after padding in this packer, never between pieces).
    """
    rows = np.asarray(rows)
    x, y, seg = (rows[:, i].astype(np.int32) for i in (0, 1, 2))
    valid = rows[:, 4].astype(bool)
    brk = valid[:, :-1] & (y[:, :-1] != x[:, 1:])
    return dict(rows=len(rows), valid=int(valid.sum()), eos_targets=int((valid & (y == 0)).sum()),
                piece_breaks=int(brk.sum()), eos_breaks=int((brk & (y[:, :-1] == 0)).sum()),
                cut_breaks=int((brk & (y[:, :-1] != 0)).sum()), row_end_valid=int(valid[:, -1].sum()),
                seg_changes=int((seg[:, 1:] != seg[:, :-1]).sum()), padding=int((x == 0).sum()))


CONTRACTS = (LEGACY, N1DATA, MATCHED)
PACKER_POLICY = "packer_segments"
CONTEXT_POLICIES = ("seams_visible", "reset_at_boundaries", PACKER_POLICY)


def policies_for(contract):
    """Context policies a packing contract admits. The packer's own segments are the only policy for n1data."""
    if contract in (N1DATA, MATCHED):
        return (PACKER_POLICY,)
    if contract == LEGACY:
        return ("seams_visible", "reset_at_boundaries")
    raise ValueError(f"unknown packing contract {contract!r}")
CONVENTION = "position t predicts y[t]"


def policy_planes(rows, policy):
    """(seg, pos) the teacher is run with under a context policy. Never changes the stored rows.

    seams_visible: the stored planes. Historical and current training use this: attention crosses every
      piece seam (cut or EOS-to-next-document) inside a row, because segments change only after padding.
    reset_at_boundaries: additionally start a new segment after every break (valid t with y[t] != x[t+1]).
    """
    rows = np.asarray(rows)
    if policy in ("seams_visible", PACKER_POLICY):
        return rows[:, SEG].astype(np.int32), rows[:, POS].astype(np.int32)
    if policy != "reset_at_boundaries":
        raise ValueError(f"unknown context policy {policy!r}")
    x, y = rows[:, X].astype(np.int32), rows[:, Y].astype(np.int32)
    valid = rows[:, MASK].astype(bool)
    start = np.zeros(x.shape, dtype=bool)
    start[:, 0] = True
    start[:, 1:] = (x[:, :-1] == 0) | (valid[:, :-1] & (y[:, :-1] != x[:, 1:]))
    add = np.arange(x.shape[1], dtype=np.int32)[None, :]
    return start.cumsum(axis=1) - 1, add - np.maximum.accumulate(np.where(start, add, 0), axis=1)


def convention_probe(idx, rows, valid=None):
    """Hit rate of y[t+s] in the cached top-k at position t, for s = -1, 0, +1, over valid targets.

    A teacher whose position t predicts y[t] hits most at s = 0. A teacher shifted by one position hits most
    at s = -1 or +1. idx: (n, T, k) cached ids; rows: (n, 5, T); valid: positions that count (default the row mask;
    callers pass mask AND teacher mask).
    """
    idx = np.asarray(idx)
    y = np.asarray(rows)[:, Y].astype(np.int32)
    valid = (np.asarray(rows)[:, MASK].astype(bool) if valid is None else np.asarray(valid).astype(bool))
    out = {}
    for s in (-1, 0, 1):
        lo, hi = max(0, -s), idx.shape[1] - max(0, s)
        yy = y[:, lo + s:hi + s]
        ok = valid[:, lo:hi] & valid[:, lo + s:hi + s]
        hit = (idx[:, lo:hi] == yy[..., None]).any(-1) & ok
        out[str(s)] = float(hit.sum() / max(int(ok.sum()), 1))
    return out


def convention_ok(probe, margin=0.05):
    return probe["0"] >= max(probe["-1"], probe["1"]) + margin
