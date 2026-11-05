"""Synthetic trainer bridge for a pinned compact chat snapshot.

Snapshots may extend at a phase boundary. This is not an admitted corpus
loader and retains the fixture's in-memory reference ledger.
"""
import hashlib
import json

import numpy as np

from experiments.g2b_sft_design.compact_chat_replay import CompactChatReplay
from experiments.g2b_sft_design.mapped_fixture_replay import MappedFixtureReplay
from experiments.g2b_sft_design.templates import PAD


class StoredChatFixtureReplay(MappedFixtureReplay):
    def __init__(self, train, dev, tokenizer, seq_len, *, store, seed=1996, left_len=2, tokenizer_sha=None):
        if (store.seq_len != seq_len or store.dev_sha != dev["manifest_sha256"]
                or store.tokenizer_sha != tokenizer_sha):
            raise ValueError("fixture chat store configuration changed")
        super().__init__(train, dev, tokenizer, seq_len, seed=seed, left_len=left_len,
                         tokenizer_sha=tokenizer_sha)
        self._chat = CompactChatReplay(store, seed=seed)
        view, lookup = self._chat_view(self.train)
        self._chat.set_phase("stable", view, self.train_sha)
        self._chat_lookup = lookup

    def _chat_view(self, packed, store=None):
        store = self._chat.store if store is None else store
        lookup = {}
        for index, item in enumerate(packed["chat"]):
            rec = item["record"]
            result = store._db.execute(
                "SELECT rowid, record_sha256 FROM chat WHERE record_id=?", (rec["record_id"],)).fetchone()
            if result is None:
                raise ValueError("fixture chat record absent from store")
            ordinal = result[0] - 1
            digest = hashlib.sha256(json.dumps(rec, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")).encode("utf-8")).digest()
            row = store.get_ordinal(ordinal)
            if (result[1] != digest or row["source_id"] != rec["source_id"]
                    or row["inputs"] != item["x"] or row["labels"] != item["y"]):
                raise ValueError("fixture chat store record differs from manifest")
            lookup[rec["record_id"]] = (ordinal, index)
        return np.asarray(sorted(value[0] for value in lookup.values()), dtype=np.uint32), lookup

    def transition(self, phase, train, dev, tokenizer, *, store=None):
        if store is not None and not store.extends(self._chat.store):
            raise ValueError("chat store is not a compatible extension")
        view, lookup = self._chat_view(self._pack(train, tokenizer), store)
        super().transition(phase, train, dev, tokenizer)
        if store is not None:
            self._chat.extend_store(store)
        self._chat.set_phase(phase, view, self.train_sha)
        self._chat_lookup = lookup

    def _draw(self, kind):
        if kind != "chat":
            return super()._draw(kind)
        if not self._chat.remaining:
            return None
        row = self._chat.draw()
        index = self._chat_lookup[row["record_id"]][1]
        item = self.train["chat"][index]
        record = item["record"]
        self.ledger.consume_chat(phase=self.phase, record_id=record["record_id"], source_id=record["source_id"],
                                 role=record["role"], inputs=row["inputs"], labels=row["labels"])
        self.ledger.counts[self.phase]["masked"] += self.seq_len - len(row["labels"])
        key = item["key"]
        self.uses[key] = self.uses.get(key, 0) + 1
        if self.uses[key] == 4:
            self.eligible["chat"].remove(index)
        return {"x": row["inputs"], "y": row["labels"], "left": [PAD] * self.left_len, "key": key}

    def state(self):
        result = super().state()
        chat = self._chat.state()
        chat["exposures"] = chat["exposures"].tobytes()
        chat["active"] = chat["active"].astype("<u4", copy=False).tobytes()
        result["stored_chat"] = chat
        return result

    def set_state(self, state):
        if "stored_chat" not in state:
            raise ValueError("fixture checkpoint lacks stored chat state")
        chat = dict(state["stored_chat"])
        chat["exposures"] = np.frombuffer(chat["exposures"], dtype=np.uint8).copy()
        chat["active"] = np.frombuffer(chat["active"], dtype="<u4").astype(np.uint32, copy=True)
        self._chat.set_state(chat)
        super().set_state(state)
        for ordinal, count in enumerate(self._chat.exposures):
            row = self._chat.store.get_ordinal(ordinal)
            if int(count) != self.uses.get(f"chat:{row['record_id']}", 0):
                raise ValueError("stored chat and fixture exposures disagree")
        if self._chat.unique_labels != self.ledger.unique_chat_labels:
            raise ValueError("stored chat and fixture unique labels disagree")
        for phase in self._chat.counts:
            if (self._chat.counts[phase]["labels"] != self.ledger.counts[phase]["chat"]
                    or self._chat.counts[phase]["eos"] != self.ledger.counts[phase]["eos"]
                    or self._chat.blocks[phase] != self.ledger.blocks[phase]):
                raise ValueError("stored chat and fixture accounting disagree")
