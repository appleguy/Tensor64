"""Prototype source-bound replay, not yet connected to the production trainer.

The in-memory representation is intended for small CPU fixtures. Admission,
large-corpus streaming, phase freeze and actual trainer integration are still
required before this is suitable for a launch.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.source_manifest import verify_train_dev_disjoint
from experiments.g2b_sft_design.templates import IGNORE, PAD, chat, document


class VerifiedReplay:
    def __init__(self, train, dev, tokenizer, seq_len, phase="stable", seed=1996, left_len=2, tokenizer_sha=None):
        if phase != "stable" or seq_len < 2 or left_len < 1:
            raise ValueError("invalid replay configuration")
        verify_train_dev_disjoint(train, dev)
        self.seq_len, self.left_len, self.phase = seq_len, left_len, phase
        self.train_sha, self.dev_sha = train["manifest_sha256"], dev["manifest_sha256"]
        self.root_train_sha = self.train_sha
        self.tokenizer_sha = tokenizer_sha
        self.ledger = ReplayLedger(self.train_sha)
        self.ledger.bind_phase(phase, self.train_sha)
        self.rng = np.random.default_rng(seed)
        self.uses = {}
        self.reduced_chat_draws = 0
        self.train = self._pack(train, tokenizer)
        self.dev = self._pack(dev, tokenizer)
        self.record_identities = self._identities(self.train)
        self._reset_eligible()
        self._bind_packed()
        if not self.train["general"] or not self.train["chat"] or not any(self.dev.values()):
            raise ValueError("replay requires usable general and chat TRAIN and DEV data")
        self.val = {kind: True for kind, rows in self.dev.items() if rows}

    def _bind_packed(self):
        tokenization = [[split, kind, row["key"], row["x"], row["y"], row["left"]]
                        for split, packed in (("train", self.train), ("dev", self.dev))
                        for kind, rows in packed.items() for row in rows]
        self.packed_sha = hashlib.sha256(json.dumps(tokenization, separators=(",", ":")).encode()).hexdigest()

    @staticmethod
    def _identities(packed):
        result = {}
        for kind, rows in packed.items():
            for row in rows:
                rec = row["record"]
                identity = ([kind, rec["source_id"], row["record_length"], row["content_sha"]] if kind == "general"
                            else [kind, rec["source_id"], row["x"], row["y"]])
                key = rec["record_id"]
                if key in result and result[key] != identity:
                    raise ValueError("inconsistent record identity")
                result[key] = identity
        return result

    def _reset_eligible(self):
        self.eligible = {kind: [i for i, row in enumerate(rows) if self.uses.get(row["key"], 0) < 4]
                         for kind, rows in self.train.items()}

    def transition(self, phase, train, dev, tokenizer):
        """Bind the next frozen manifest without resetting cross-phase exposures."""
        if (self.phase, phase) not in {("stable", "decay"), ("decay", "sft")}:
            raise ValueError("invalid replay phase transition")
        if train.get("phase") != phase:
            raise ValueError("phase manifest does not declare the requested phase")
        if dev["manifest_sha256"] != self.dev_sha:
            raise ValueError("DEV manifest changed across phases")
        verify_train_dev_disjoint(train, dev)
        packed = self._pack(train, tokenizer)
        if not packed["chat"] or (phase == "decay" and not packed["general"]):
            raise ValueError("phase has no usable required records")
        identities = self._identities(packed)
        for key, identity in identities.items():
            if key in self.record_identities and self.record_identities[key] != identity:
                raise ValueError("record identity changed across phases")
        self.ledger.bind_phase(phase, train["manifest_sha256"])
        self.record_identities.update(identities)
        self.train, self.train_sha, self.phase = packed, train["manifest_sha256"], phase
        self._reset_eligible()
        self._bind_packed()

    def _pack(self, manifest, tokenizer):
        packed = {"general": [], "chat": []}
        for record in manifest["records"]:
            kind = record["kind"]
            if kind == "chat":
                x, y = chat(tokenizer, record["turns"], max_tokens=self.seq_len)
                packed[kind].append({"record": record, "x": x, "y": y,
                                     "left": [PAD] * self.left_len, "key": f"chat:{record['record_id']}"})
            else:
                x, y = document(tokenizer, record["text"])
                content_sha = hashlib.sha256(json.dumps([x, y], separators=(",", ":")).encode()).hexdigest()
                for start in range(0, len(y), self.seq_len):
                    stop = min(start + self.seq_len, len(y))
                    if 20 * (stop - start) < 19 * self.seq_len:
                        continue
                    history = x[max(0, start - self.left_len):start]
                    packed[kind].append({"record": record, "x": x[start:stop], "y": y[start:stop],
                                         "left": [PAD] * (self.left_len - len(history)) + history,
                                         "start": start, "stop": stop, "record_length": len(y),
                                         "content_sha": content_sha, "key": f"general:{record['record_id']}:{start}"})
        return packed

    def _draw(self, kind):
        eligible = self.eligible[kind]
        if not eligible:
            return None
        index = int(self.rng.integers(len(eligible)))
        row = self.train[kind][eligible[index]]
        record = row["record"]
        common = {"phase": self.phase, "record_id": record["record_id"],
                  "source_id": record["source_id"], "role": record["role"]}
        if kind == "chat":
            self.ledger.consume_chat(**common, inputs=row["x"], labels=row["y"])
            self.ledger.counts[self.phase]["masked"] += self.seq_len - len(row["y"])
        else:
            self.ledger.consume_general(**common, start=row["start"], stop=row["stop"],
                                        record_length=row["record_length"], content_sha256=row["content_sha"],
                                        slots=self.seq_len)
        self.uses[row["key"]] = self.uses.get(row["key"], 0) + 1
        if self.uses[row["key"]] == 4:
            eligible[index] = eligible[-1]
            eligible.pop()
        return row

    def _tensor_batch(self, rows, device):
        xs, ys, left = [], [], []
        for row in rows:
            pad = self.seq_len - len(row["x"])
            xs.append(row["x"] + [PAD] * pad)
            ys.append(row["y"] + [IGNORE] * pad)
            left.append(row["left"])
        return tuple(torch.tensor(v, dtype=torch.long, device=device) for v in (xs, ys, left))

    def batch(self, batch_size, device):
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        rows = []
        for _ in range(batch_size):
            kind = self.ledger.next_kind(self.phase)
            row = self._draw(kind)
            if row is None and kind == "chat" and self.phase in {"stable", "decay"}:
                self.reduced_chat_draws += 1
                row = self._draw("general")
            if row is None:
                raise RuntimeError("replay exhausted without exceeding repeat caps")
            rows.append(row)
        return self._tensor_batch(rows, device)

    def val_batches(self, name, n_seqs, batch_size, device):
        if name not in self.val or n_seqs <= 0 or batch_size <= 0:
            raise ValueError("invalid DEV validation request")
        rows = self.dev[name][:n_seqs]
        for i in range(0, len(rows), batch_size):
            yield self._tensor_batch(rows[i:i + batch_size], device)

    def state(self):
        return {"train_sha": self.train_sha, "root_train_sha": self.root_train_sha, "dev_sha": self.dev_sha, "phase": self.phase, "tokenizer_sha": self.tokenizer_sha,
                "seq_len": self.seq_len, "left_len": self.left_len, "packed_sha": self.packed_sha, "ledger": self.ledger.state(),
                "rng": self.rng.bit_generator.state, "uses": dict(self.uses),
                "eligible": {kind: list(indices) for kind, indices in self.eligible.items()},
                "record_identities": dict(self.record_identities),
                "reduced_chat_draws": self.reduced_chat_draws}

    def set_state(self, state):
        if (state["train_sha"], state["root_train_sha"], state["dev_sha"], state["phase"], state["seq_len"], state["left_len"], state["packed_sha"], state["tokenizer_sha"]) != (
                self.train_sha, self.root_train_sha, self.dev_sha, self.phase, self.seq_len, self.left_len, self.packed_sha, self.tokenizer_sha):
            raise ValueError("replay configuration changed during resume")
        ledger = ReplayLedger.from_state(state["ledger"], self.root_train_sha)
        if ledger.phase_manifests.get(self.phase) != self.train_sha:
            raise ValueError("replay phase manifest changed during resume")
        uses = dict(state["uses"])
        for kind, indices in state["eligible"].items():
            expected = {i for i, row in enumerate(self.train[kind]) if uses.get(row["key"], 0) < 4}
            if len(indices) != len(set(indices)) or set(indices) != expected:
                raise ValueError("invalid eligible replay state")
        if set(state["eligible"]) != set(self.train):
            raise ValueError("invalid eligible replay kinds")
        self.ledger = ledger
        self.rng.bit_generator.state = state["rng"]
        self.uses = uses
        self.eligible = {kind: list(indices) for kind, indices in state["eligible"].items()}
        self.record_identities = dict(state["record_identities"])
        self.reduced_chat_draws = state["reduced_chat_draws"]
