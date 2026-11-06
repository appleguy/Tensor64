"""Compact general-window replay over a pinned P2 store; not a trainer path.

There is no phase admission or chat binding here. Callers must preserve the
store unchanged, and must not treat this experiment as a production launch.
"""
import numpy as np

from experiments.g2b_sft_design.compact_general_windows import CompactGeneralWindows
from experiments.t64_quality.document_masked_sampler_v2 import BinarySpanIndex


class P2GeneralReplay:
    def __init__(self, store, seq_len, phase_sha, *, seed=1996, left_len=2):
        if isinstance(left_len, bool) or not isinstance(left_len, int) or left_len < 1:
            raise ValueError("invalid left context length")
        self.store, self.left_len = store, left_len
        lengths = store.lengths()
        if len(lengths) == 0:
            raise ValueError("empty P2 token store")
        starts = np.empty(len(lengths), dtype=np.int64)
        starts[0] = 0
        np.cumsum(lengths[:-1], out=starts[1:])
        self.pool = CompactGeneralWindows(BinarySpanIndex(starts, lengths),
                                          int(starts[-1] + lengths[-1]), seq_len,
                                          binding=store.sha256, seed=seed)
        self.pool.set_view(np.arange(len(self.pool.exposures), dtype=np.uint32), binding=phase_sha)

    def draw(self):
        ordinal, doc, start, stop = self.pool.draw()
        record = self.store.document(doc)
        tokens = record.pop("tokens")
        count = stop - start
        if len(tokens) != int(self.pool.spans.lengths[doc]):
            raise ValueError("P2 token record length changed")
        x = np.full(self.pool.seq_len, 3, dtype=np.int64)
        y = np.full(self.pool.seq_len, -100, dtype=np.int64)
        left = np.full(self.left_len, 3, dtype=np.int64)
        x[:count], y[:count] = tokens[start:stop], tokens[start + 1:stop + 1]
        available = min(start, self.left_len)
        if available:
            left[-available:] = tokens[start - available:start]
        return {**record, "ordinal": ordinal, "document": doc, "start": start, "stop": stop,
                "x": x, "y": y, "left": left}

    def state(self):
        return {"left_len": self.left_len, "pool": self.pool.state()}

    def consumed_targets(self):
        """Count valid targets represented by the compact exposure state."""
        exposures = self.pool.exposures
        lengths = self.pool.spans.lengths - 1
        tail = lengths % self.pool.seq_len
        partial = (tail > 0) & (tail * 20 >= self.pool.seq_len * 19)
        ordinals = self.pool.cumulative[partial] - 1
        missing = np.sum(exposures[ordinals].astype(np.uint64)
                         * (self.pool.seq_len - tail[partial]).astype(np.uint64), dtype=np.uint64)
        return int(np.sum(exposures, dtype=np.uint64)) * self.pool.seq_len - int(missing)

    def set_state(self, state):
        if state.get("left_len") != self.left_len:
            raise ValueError("P2 left context binding changed")
        self.pool.set_state(state["pool"])
