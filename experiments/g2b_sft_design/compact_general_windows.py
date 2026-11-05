"""Compact, deterministic exposure accounting for fixed general windows.

This is a building block only: it does not verify source admission, bind phase
manifests, count chat labels, or make a trainer launchable. The input is the
existing v2 row-aligned binary document span index. Token data may be mapped;
only the cumulative window index and exposure/permutation arrays are resident.
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np

from experiments.t64_quality.document_masked_sampler_v2 import (
    BinarySpanIndex,
    _validate_binary_spans,
)


class CompactGeneralWindows:
    """Draw disjoint target windows, at most four times each, without scans.

    Document spans include BOS and EOS; a span of length n has n-1 target
    positions. Disjoint windows make the per-window exposure limit equivalent
    to a per-position limit. Incomplete windows are retained only when at
    least 95% of their positions are valid, matching the fixture policy.
    """

    def __init__(self, spans: BinarySpanIndex, token_count: int, seq_len: int,
                 *, binding: str, seed: int = 1996):
        if not isinstance(spans, BinarySpanIndex) or isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 2:
            raise ValueError("invalid span index or sequence length")
        if not isinstance(binding, str) or len(binding) != 64 or any(c not in "0123456789abcdef" for c in binding):
            raise ValueError("binding must be a lowercase SHA-256")
        cumulative, digest = self._index(spans, token_count, seq_len)
        self.spans, self.seq_len, self.binding = spans, seq_len, binding
        self.index_digest = digest
        self.cumulative = cumulative
        total = int(cumulative[-1])
        self.exposures = np.zeros(total, dtype=np.uint8)
        self.active = np.arange(total, dtype=np.uint32)
        self.remaining = total
        self.view = None
        self.view_binding = binding
        self.view_digest = None
        self.pending_extension = False
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _index(spans: BinarySpanIndex, token_count: int, seq_len: int):
        _validate_binary_spans(spans.starts, spans.lengths, token_count)
        digest = hashlib.sha256()
        for first in range(0, len(spans), 262144):
            end = min(len(spans), first + 262144)
            digest.update(np.ascontiguousarray(spans.starts[first:end], dtype="<i8").tobytes())
            digest.update(np.ascontiguousarray(spans.lengths[first:end], dtype="<i8").tobytes())
        cumulative = np.empty(len(spans), dtype=np.int64)
        total = 0
        for first in range(0, len(spans), 262144):
            end = min(len(spans), first + 262144)
            targets = spans.lengths[first:end] - 1
            full, tail = np.divmod(targets, seq_len)
            windows = full + ((tail > 0) & (tail * 20 >= seq_len * 19))
            cumulative[first:end] = total + np.cumsum(windows, dtype=np.int64)
            total = int(cumulative[end - 1])
        if total <= 0 or total > np.iinfo(np.uint32).max:
            raise ValueError("no windows or too many windows for compact ordinals")
        return cumulative, digest.hexdigest()

    def extend(self, spans: BinarySpanIndex, token_count: int, *, binding: str) -> None:
        """Append documents after a phase hold, preserving all prior counters.

        Prior document order and spans must remain unchanged. The caller is
        responsible for verifying that their contents and sources also match.
        A new explicit view is required before appended windows may be drawn.
        """
        if (not isinstance(spans, BinarySpanIndex) or self.view is None or self.pending_extension or
                not isinstance(binding, str) or len(binding) != 64 or
                any(c not in "0123456789abcdef" for c in binding)):
            raise ValueError("extension requires an explicit view and SHA-256 binding")
        old_docs = len(self.spans)
        if (len(spans) <= old_docs or not np.array_equal(spans.starts[:old_docs], self.spans.starts)
                or not np.array_equal(spans.lengths[:old_docs], self.spans.lengths)):
            raise ValueError("extension changed prior document spans")
        cumulative, digest = self._index(spans, token_count, self.seq_len)
        total = int(cumulative[-1])
        new_counts = np.zeros(total, dtype=np.uint8)
        new_counts[:len(self.exposures)] = self.exposures
        new_active = np.empty(total, dtype=np.uint32)
        new_active[:self.remaining] = self.active[:self.remaining]
        self.spans, self.binding = spans, binding
        self.cumulative, self.index_digest = cumulative, digest
        self.exposures, self.active = new_counts, new_active
        self.pending_extension = True

    def set_view(self, ordinals: np.ndarray, *, binding: str) -> None:
        """Switch to a sorted, immutable phase view without resetting counts.

        The caller binds the view to its verified manifest and must ensure its
        ordinals describe exactly that phase's source-qualified records.
        """
        if (not isinstance(binding, str) or len(binding) != 64 or
                any(c not in "0123456789abcdef" for c in binding)):
            raise ValueError("view binding must be a lowercase SHA-256")
        if (not isinstance(ordinals, np.ndarray) or ordinals.dtype != np.uint32 or
                ordinals.ndim != 1 or
                (len(ordinals) > 0 and int(ordinals[-1]) >= len(self.exposures)) or
                np.any(ordinals[1:] <= ordinals[:-1])):
            raise ValueError("invalid sorted phase view")
        self.view = ordinals.copy()
        self.view_binding = binding
        self.view_digest = hashlib.sha256(self.view.astype("<u4", copy=False).tobytes()).hexdigest()
        eligible = self.view[self.exposures[self.view] < 4]
        self.active[:len(eligible)] = eligible
        self.remaining = len(eligible)
        self.pending_extension = False

    def locate(self, ordinal: int) -> tuple[int, int, int]:
        """Return document ordinal and half-open target offsets in that document."""
        if isinstance(ordinal, bool) or not isinstance(ordinal, (int, np.integer)) or not 0 <= ordinal < len(self.exposures):
            raise ValueError("invalid window ordinal")
        doc = int(np.searchsorted(self.cumulative, ordinal, side="right"))
        previous = int(self.cumulative[doc - 1]) if doc else 0
        start = (int(ordinal) - previous) * self.seq_len
        stop = min(start + self.seq_len, int(self.spans.lengths[doc]) - 1)
        return doc, start, stop

    def draw(self) -> tuple[int, int, int, int]:
        if self.pending_extension:
            raise RuntimeError("general extension requires a new phase view")
        if self.remaining == 0:
            raise RuntimeError("general windows exhausted at four exposures")
        slot = int(self.rng.integers(self.remaining))
        ordinal = int(self.active[slot])
        self.exposures[ordinal] += 1
        if self.exposures[ordinal] == 4:
            self.remaining -= 1
            self.active[slot] = self.active[self.remaining]
        return (ordinal, *self.locate(ordinal))

    def read_window(self, ordinal: int, tokens: np.ndarray, *, left_len: int,
                    pad_id: int = 3, ignore_id: int = -100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read next-token targets and left context without crossing a document."""
        if (not isinstance(tokens, np.ndarray) or tokens.ndim != 1 or tokens.dtype != np.uint16
                or len(tokens) != int(self.spans.starts[-1] + self.spans.lengths[-1])
                or isinstance(left_len, bool) or not isinstance(left_len, int) or left_len < 1):
            raise ValueError("invalid token store or left context")
        doc, start, stop = self.locate(ordinal)
        first = int(self.spans.starts[doc])
        count = stop - start
        inputs = np.full(self.seq_len, pad_id, dtype=np.int64)
        labels = np.full(self.seq_len, ignore_id, dtype=np.int64)
        left = np.full(left_len, pad_id, dtype=np.int64)
        inputs[:count] = tokens[first + start:first + stop]
        labels[:count] = tokens[first + start + 1:first + stop + 1]
        available = min(start, left_len)
        if available:
            left[-available:] = tokens[first + start - available:first + start]
        return inputs, labels, left

    def state(self) -> dict:
        if self.pending_extension:
            raise ValueError("general extension requires a new phase view")
        return {"binding": self.binding, "seq_len": self.seq_len,
                "index_digest": self.index_digest, "view_binding": self.view_binding,
                "view_digest": self.view_digest,
                "exposures": self.exposures.copy(),
                "active": self.active[:self.remaining].copy(),
                "rng": copy.deepcopy(self.rng.bit_generator.state)}

    def set_state(self, state: dict) -> None:
        if self.pending_extension:
            raise ValueError("general extension requires a new phase view")
        if (state.get("binding") != self.binding or state.get("seq_len") != self.seq_len
                or state.get("index_digest") != self.index_digest
                or state.get("view_binding") != self.view_binding
                or state.get("view_digest") != self.view_digest):
            raise ValueError("window index binding changed during resume")
        counts, active = state.get("exposures"), state.get("active")
        if (not isinstance(counts, np.ndarray) or counts.dtype != np.uint8 or counts.shape != self.exposures.shape
                or np.any(counts > 4) or not isinstance(active, np.ndarray) or active.dtype != np.uint32
                or active.ndim != 1):
            raise ValueError("invalid compact exposure state")
        expected = np.flatnonzero(counts < 4) if self.view is None else self.view[counts[self.view] < 4]
        if len(active) != len(expected) or not np.array_equal(np.sort(active), expected):
            raise ValueError("invalid compact exposure state")
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(state["rng"])
        self.exposures = counts.copy()
        self.active[:len(active)] = active
        self.remaining = len(active)
        self.rng = rng
