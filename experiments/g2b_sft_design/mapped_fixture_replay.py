"""CPU-fixture bridge to compact mapped windows.

This retains the fixture's in-memory manifest, chat records and audit ledger.
Mixed-canary labels are self-declared and are not admission checks. It is not a
production corpus loader.
"""
from __future__ import annotations

import hashlib
import json
import tempfile

import numpy as np

from experiments.g2b_sft_design.compact_general_windows import CompactGeneralWindows
from experiments.g2b_sft_design.templates import document
from experiments.g2b_sft_design.verified_replay import VerifiedReplay
from experiments.t64_quality.document_masked_sampler_v2 import BinarySpanIndex


class MappedFixtureReplay(VerifiedReplay):
    """Use mapped general windows while retaining fixture-only chat handling."""

    def __init__(self, train, dev, tokenizer, seq_len, phase="stable", seed=1996,
                 left_len=2, tokenizer_sha=None):
        if (train.get("fixture_kind") != "admitted_documents_synthetic_chat" or
                dev.get("fixture_kind") != "admitted_documents_synthetic_chat") and not (train.get("synthetic") and dev.get("synthetic")):
            raise ValueError("mapped fixture requires synthetic data or a labelled mixed canary")
        super().__init__(train, dev, tokenizer, seq_len, phase, seed, left_len, tokenizer_sha)
        self._documents = []
        self._document_hashes = []
        self._by_id = {}
        self._mapped = None
        self._mapped_file = None
        self._compact = None
        self._seed = seed
        self._bind_general(train, tokenizer)

    def _bind_general(self, manifest, tokenizer):
        phase_docs = []
        for record in manifest["records"]:
            if record["kind"] != "general" or manifest.get("phase") == "sft":
                continue
            x, y = document(tokenizer, record["text"])
            tokens = [*x, y[-1]]
            identity = (record["source_id"], record["record_id"], tokens)
            doc = self._by_id.get(record["record_id"])
            if doc is None:
                doc = len(self._documents)
                self._by_id[record["record_id"]] = doc
                self._documents.append((record, tokens))
                self._document_hashes.append(hashlib.sha256(
                    json.dumps([tokens[:-1], tokens[1:]], separators=(",", ":")).encode()).hexdigest())
            else:
                old_record, old_tokens = self._documents[doc]
                if identity != (old_record["source_id"], old_record["record_id"], old_tokens):
                    raise ValueError("general record identity changed across phases")
            phase_docs.append(doc)

        if not self._documents:
            raise ValueError("mapped fixture requires general documents")
        lengths = np.asarray([len(tokens) for _, tokens in self._documents], dtype=np.int64)
        starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths[:-1])))
        spans = BinarySpanIndex(starts, lengths)
        binding = hashlib.sha256(json.dumps(
            [[r["source_id"], r["record_id"], tokens] for r, tokens in self._documents],
            separators=(",", ":")).encode()).hexdigest()
        if self._compact is None or len(spans) != len(self._compact.spans):
            file = tempfile.TemporaryFile(prefix="t55-mapped-fixture-")
            mapped = np.memmap(file, dtype=np.uint16, mode="w+", shape=(int(lengths.sum()),))
            for start, (_, tokens) in zip(starts, self._documents):
                if any(token < 0 or token > np.iinfo(np.uint16).max for token in tokens):
                    raise ValueError("fixture token outside uint16")
                mapped[int(start):int(start) + len(tokens)] = tokens
            mapped.flush()
            if self._compact is None:
                self._compact = CompactGeneralWindows(spans, len(mapped), self.seq_len,
                                                      binding=binding, seed=self._seed)
            else:
                self._compact.extend(spans, len(mapped), binding=binding)
                self._mapped._mmap.close()
                self._mapped_file.close()
            self._mapped, self._mapped_file = mapped, file
        ordinals = []
        for doc in sorted(phase_docs):
            first = int(self._compact.cumulative[doc - 1]) if doc else 0
            ordinals.extend(range(first, int(self._compact.cumulative[doc])))
        if not ordinals and manifest.get("phase") != "sft":
            raise ValueError("phase has no usable general windows")
        self._compact.set_view(np.asarray(ordinals, dtype=np.uint32), binding=manifest["manifest_sha256"])

    def transition(self, phase, train, dev, tokenizer):
        if not train.get("synthetic") and train.get("fixture_kind") != "admitted_documents_synthetic_chat":
            raise ValueError("mapped fixture requires synthetic data or a labelled mixed canary")
        super().transition(phase, train, dev, tokenizer)
        self._bind_general(train, tokenizer)

    def _draw(self, kind):
        if kind != "general":
            return super()._draw(kind)
        if not self._compact.remaining:
            return None
        ordinal, doc, start, stop = self._compact.draw()
        record, _ = self._documents[doc]
        x, y, left = self._compact.read_window(ordinal, self._mapped, left_len=self.left_len)
        key = f"general:{record['record_id']}:{start}"
        self.ledger.consume_indexed_general(phase=self.phase, record_id=record["record_id"],
                                            source_id=record["source_id"], role=record["role"],
                                            content_sha256=self._document_hashes[doc],
                                            pool=self._compact, ordinal=ordinal, document=doc)
        self.uses[key] = self.uses.get(key, 0) + 1
        if self.uses[key] == 4:
            index = next(i for i, row in enumerate(self.train["general"]) if row["key"] == key)
            self.eligible["general"].remove(index)
        count = stop - start
        return {"x": x[:count].tolist(), "y": y[:count].tolist(), "left": left.tolist(), "key": key}

    def state(self):
        state = super().state()
        compact = self._compact.state()
        compact["exposures"] = compact["exposures"].tobytes()
        compact["active"] = compact["active"].astype("<u4", copy=False).tobytes()
        state["mapped_general"] = compact
        return state

    def set_state(self, state):
        if any(record.get("kind") == "general" for record in state["ledger"]["records"].values()):
            raise ValueError("fixture checkpoint uses the old general interval ledger")
        compact = dict(state["mapped_general"])
        compact["exposures"] = np.frombuffer(compact["exposures"], dtype=np.uint8).copy()
        compact["active"] = np.frombuffer(compact["active"], dtype="<u4").astype(np.uint32, copy=True)
        self._compact.set_state(compact)
        super().set_state(state)
        for ordinal, count in enumerate(self._compact.exposures):
            doc, start, _ = self._compact.locate(ordinal)
            record, _ = self._documents[doc]
            if int(count) != self.uses.get(f"general:{record['record_id']}:{start}", 0):
                raise ValueError("compact and ledger exposures disagree")
