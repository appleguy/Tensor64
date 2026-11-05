"""Accounting primitives for G2-B replay; not yet connected to the trainer.

The ledger records consumed targets, not planned input slots. A caller must
bind its manifest and checkpoint this state together with the optimizer and
sampler cursor. It deliberately cannot make a training run launchable.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOS, EOT, IGNORE, PAD, SYSTEM, USER

BLOCK_LABELS = 250_000
PHASES = {"stable", "decay", "sft"}


class ReplayLedger:
    def __init__(self, manifest_sha256: str):
        if len(manifest_sha256) != 64 or any(c not in "0123456789abcdef" for c in manifest_sha256):
            raise ValueError("manifest SHA-256 must be lower-case hexadecimal")
        self.manifest_sha256 = manifest_sha256
        self.phase_manifests: dict[str, str] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.counts = {phase: {"general": 0, "chat": 0, "masked": 0, "eos": 0} for phase in PHASES}
        self.unique_chat_labels = 0
        self.chat_exposures = 0
        self.blocks = {phase: {"labels": 0, "eos": 0, "completed": []} for phase in PHASES}

    def bind_phase(self, phase: str, manifest_sha256: str) -> None:
        """Bind a phase as its manifest freezes, without resetting cross-phase counts."""
        if phase not in PHASES or len(manifest_sha256) != 64 or any(c not in "0123456789abcdef" for c in manifest_sha256):
            raise ValueError("invalid phase manifest binding")
        old = self.phase_manifests.get(phase)
        if old is not None and old != manifest_sha256:
            raise ValueError("phase manifest changed during the run")
        self.phase_manifests[phase] = manifest_sha256

    def consume_chat(self, *, phase: str, record_id: str, source_id: str,
                     role: str, inputs: list[int], labels: list[int]) -> None:
        if phase not in self.phase_manifests or role != "TRAIN" or not record_id or not source_id:
            raise ValueError("chat requires a phase, source and TRAIN record identity")
        supervised = [label for label in labels if label != IGNORE]
        if (len(inputs) != len(labels) or not inputs or inputs[0] != BOS or not supervised
                or labels[-1] != EOS or supervised.count(EOS) != 1):
            raise ValueError("complete chat requires one supervised final EOS")
        if any(label != IGNORE and label != inputs[i + 1]
               for i, label in enumerate(labels[:-1])):
            raise ValueError("chat labels are not aligned with next-token inputs")
        # Audit the mask independently from the template producer. A merely
        # aligned label could otherwise train on user/system text or silently
        # omit assistant targets. Inputs here are unpadded complete records.
        speaker = None
        for i, token in enumerate(inputs):
            if token in (SYSTEM, USER, ASSISTANT):
                speaker = token
            elif token == EOT:
                speaker = None
            elif token in (EOS, PAD) or (token == BOS and i != 0):
                raise ValueError("unexpected control in complete chat inputs")
            target = inputs[i + 1] if i + 1 < len(inputs) else EOS
            should_supervise = speaker == ASSISTANT and target not in (SYSTEM, USER, ASSISTANT, EOT)
            if (labels[i] != IGNORE) != should_supervise:
                raise ValueError("chat mask must supervise assistant text and final EOS only")
        digest = hashlib.sha256(json.dumps([source_id, inputs, labels], separators=(",", ":")).encode()).hexdigest()
        old = self.records.get(record_id)
        if old is not None and (old["kind"] != "chat" or old["digest"] != digest):
            raise ValueError("record identity changed across phases")
        if old is not None and old["exposures"] >= 4:
            raise ValueError("chat record exposure cap reached")
        if old is None:
            self.records[record_id] = {"kind": "chat", "digest": digest, "exposures": 1}
            self.unique_chat_labels += len(supervised)
        else:
            old["exposures"] += 1
        self.chat_exposures += 1
        self.counts[phase]["chat"] += len(supervised)
        self.counts[phase]["masked"] += len(labels) - len(supervised)
        self.counts[phase]["eos"] += 1
        # Split exactly at label boundaries; a record can straddle a block.
        block = self.blocks[phase]
        for label in supervised:
            block["labels"] += 1
            block["eos"] += int(label == EOS)
            if block["labels"] == BLOCK_LABELS:
                block["completed"].append({"labels": block["labels"], "eos": block["eos"]})
                block["labels"] = block["eos"] = 0

    def consume_general(self, *, phase: str, record_id: str, source_id: str,
                        role: str, start: int, stop: int, record_length: int,
                        content_sha256: str, slots: int) -> None:
        if phase not in {"stable", "decay"} or phase not in self.phase_manifests or role != "TRAIN" or not record_id or not source_id:
            raise ValueError("general text requires a main phase and TRAIN source identity")
        if not (0 <= start < stop <= record_length) or slots < stop - start or 20 * (stop - start) < 19 * slots:
            raise ValueError("invalid general interval or less than 95% valid positions")
        if len(content_sha256) != 64 or any(c not in "0123456789abcdef" for c in content_sha256):
            raise ValueError("invalid general content SHA-256")
        old = self.records.get(record_id)
        identity = [source_id, record_length, content_sha256]
        if old is not None and (old["kind"] != "general" or old["identity"] != identity):
            raise ValueError("record identity changed across phases")
        intervals = [] if old is None else old["intervals"]
        # Sweep events to check each token position, including overlapping windows.
        events: dict[int, int] = {start: 1, stop: -1}
        for a, b in intervals:
            events[a] = events.get(a, 0) + 1
            events[b] = events.get(b, 0) - 1
        exposure = 0
        for pos in sorted(events):
            exposure += events[pos]
            if exposure > 4:
                raise ValueError("general token exposure cap reached")
        if old is None:
            self.records[record_id] = {"kind": "general", "identity": identity, "intervals": [[start, stop]]}
        else:
            old["intervals"].append([start, stop])
        self.counts[phase]["general"] += stop - start
        self.counts[phase]["masked"] += slots - (stop - start)

    def consume_indexed_general(self, *, phase: str, record_id: str, source_id: str,
                                role: str, content_sha256: str, pool, ordinal: int,
                                document: int) -> None:
        """Account one just-drawn disjoint window using the compact index's cap.

        Call exactly once after ``pool.draw()``. The pool, including its view,
        exposures and draw order, must be saved and restored with this ledger.
        Unlike ``consume_general``, this does not independently retain intervals.
        """
        from experiments.g2b_sft_design.compact_general_windows import CompactGeneralWindows

        if (not isinstance(pool, CompactGeneralWindows) or phase not in {"stable", "decay"}
                or phase not in self.phase_manifests or pool.view_binding != self.phase_manifests[phase]
                or role != "TRAIN" or not record_id or not source_id):
            raise ValueError("indexed general text requires a bound TRAIN phase and source")
        doc, start, stop = pool.locate(ordinal)
        if (doc != document or not 1 <= int(pool.exposures[ordinal]) <= 4
                or 20 * (stop - start) < 19 * pool.seq_len):
            raise ValueError("invalid indexed general draw")
        if len(content_sha256) != 64 or any(c not in "0123456789abcdef" for c in content_sha256):
            raise ValueError("invalid general content SHA-256")
        identity = [source_id, int(pool.spans.lengths[doc]) - 1, content_sha256]
        old = self.records.get(record_id)
        if old is not None and (old["kind"] != "general_indexed" or old["identity"] != identity):
            raise ValueError("record identity changed across phases")
        if old is None:
            self.records[record_id] = {"kind": "general_indexed", "identity": identity}
        self.counts[phase]["general"] += stop - start
        self.counts[phase]["masked"] += pool.seq_len - (stop - start)

    def next_kind(self, phase: str) -> str:
        """Choose the underrepresented class using sampled valid positions."""
        if phase == "sft":
            return "chat"
        if phase not in {"stable", "decay"}:
            raise ValueError("unknown phase")
        n = self.counts[phase]
        # Rational arithmetic: stable 5/100; decay 225/1000.
        numerator, denominator = (5, 100) if phase == "stable" else (225, 1000)
        return "chat" if denominator * n["chat"] < numerator * (n["general"] + n["chat"]) else "general"

    def require_eos_floor(self, phase: str) -> None:
        """Check complete blocks only; partial blocks remain explicitly pending."""
        if phase not in PHASES:
            raise ValueError("unknown phase")
        for index, block in enumerate(self.blocks[phase]["completed"]):
            if 100 * block["eos"] < block["labels"]:
                raise ValueError(f"{phase} EOS rate below 1% in block {index}")

    def state(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.__dict__))

    @classmethod
    def from_state(cls, state: dict[str, Any], manifest_sha256: str) -> "ReplayLedger":
        if state.get("manifest_sha256") != manifest_sha256:
            raise ValueError("manifest changed during resume")
        obj = cls(manifest_sha256)
        obj.__dict__.update(json.loads(json.dumps(state)))
        return obj
