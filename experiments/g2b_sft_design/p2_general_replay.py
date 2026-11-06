"""Compact general-window replay over a pinned P2 store; not a trainer path.

There is no phase admission or chat binding here. Callers must preserve the
store unchanged, and must not treat this experiment as a production launch.
"""
from contextlib import closing
import hashlib
import json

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

    def bind_source_view(self, manifest_bytes, expected_sha):
        """Bind a source-filtered TRAIN view; the manifest is not admission.

        The caller must independently qualify the sources and keep the pinned
        store immutable. Switching views preserves exposures and RNG state.
        """
        if (not isinstance(manifest_bytes, bytes) or not isinstance(expected_sha, str)
                or hashlib.sha256(manifest_bytes).hexdigest() != expected_sha):
            raise ValueError("phase manifest hash mismatch")

        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate phase manifest key")
                result[key] = value
            return result

        try:
            manifest = json.loads(manifest_bytes, object_pairs_hook=unique_object)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid phase manifest") from exc
        if (not isinstance(manifest, dict) or set(manifest) != {
                "schema", "role", "phase", "store_sha256", "receipt_sha256", "sources"}
                or manifest["schema"] != "t64-p2-source-view-v1"
                or manifest["role"] != "TRAIN" or manifest["phase"] not in ("stable", "decay")
                or manifest["store_sha256"] != self.store.sha256
                or manifest["receipt_sha256"] != self.store.metadata.get("receipt_sha256")):
            raise ValueError("phase manifest binding mismatch")
        sources = manifest["sources"]
        if not isinstance(sources, list) or not sources:
            raise ValueError("phase manifest requires sources")
        selected = set()
        for source in sources:
            if (not isinstance(source, dict) or set(source) != {"source", "source_family"}
                    or any(not isinstance(source[k], str) or not source[k] for k in source)):
                raise ValueError("invalid phase source")
            identity = (source["source"], source["source_family"])
            if identity in selected:
                raise ValueError("duplicate phase source")
            selected.add(identity)
        doc_mask = np.zeros(len(self.pool.cumulative), dtype=bool)
        found = set()
        index = -1
        with closing(self.store._connect()) as db:
            for index, (ordinal, source, family) in enumerate(db.execute(
                    "SELECT ordinal,source,source_family FROM documents ORDER BY ordinal")):
                if index >= len(doc_mask) or ordinal != index:
                    raise ValueError("P2 source index is not contiguous")
                identity = (source, family)
                if identity in selected:
                    doc_mask[index] = True
                    found.add(identity)
        if index + 1 != len(doc_mask) or found != selected:
            raise ValueError("phase source missing from P2 store")
        counts = np.diff(self.pool.cumulative, prepend=0)
        mask = np.repeat(doc_mask, counts)
        windows = np.flatnonzero(mask).astype(np.uint32)
        if not len(windows):
            raise ValueError("phase source view has no eligible windows")
        self.pool.set_view(windows, binding=expected_sha)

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
