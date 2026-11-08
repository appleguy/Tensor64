"""Receipt-pinned P2 original DEV validation; never reads EVAL or legacy val.npz.

This is a reusable DEV reader, not authorization to launch G2-B training.
Source membership and bytes are checked again on every validation pass.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.g2b_sft_design.admitted_cpu_canary import sha
from experiments.g2b_sft_design.catalog_dev import CatalogDev
from experiments.g2b_sft_design.source_catalog import _check_sha
from experiments.g2b_sft_design.templates import PAD, document


class P2AdmittedDev:
    """Validate only the P2 receipt's original DEV role, preserving byte boundaries."""

    def __init__(self, root, receipt_sha, tokenizer_sha, tokenizer, seq_len, left_len):
        for digest in (receipt_sha, tokenizer_sha):
            _check_sha(digest)
        if seq_len < 2 or left_len < 1:
            raise ValueError("invalid P2 DEV sequence configuration")
        self.root = Path(root).resolve(strict=True)
        self.receipt_sha, self.tokenizer_sha = receipt_sha, tokenizer_sha
        self.tokenizer, self.seq_len, self.left_len = tokenizer, seq_len, left_len
        self.val = {"general": True}
        self.scored_utf8_bytes = 0
        self.complete_dev = False
        self.dev_sha = self._receipt()["output_files"]["DEV.jsonl"]["sha256"]

    def _receipt(self):
        path = self.root / "receipt.json"
        if sha(path) != self.receipt_sha:
            raise ValueError("P2 DEV admission receipt hash mismatch")
        receipt = json.loads(path.read_text())
        if (receipt.get("schema") != "t64-p2-original-utf8-admission-v1"
                or receipt.get("status") != "UNCLEAN"
                or receipt.get("admission_verdict") != "PASS"
                or receipt.get("tokenizer_sha256") != self.tokenizer_sha
                or not isinstance(receipt.get("output_files", {}).get("DEV.jsonl", {}).get("sha256"), str)):
            raise ValueError("P2 DEV receipt/tokenizer binding differs")
        for name in ("DEV.jsonl", "DEV.utf8.bin"):
            binding = receipt["output_files"].get(name)
            if (not isinstance(binding, dict) or not isinstance(binding.get("bytes"), int)
                    or binding["bytes"] <= 0):
                raise ValueError("P2 DEV role is missing original byte binding")
            _check_sha(binding["sha256"])
        return receipt

    def _rows(self, receipt):
        # P2 DEV's frozen JSONL retains the original P1 absolute span paths.
        # Its own independently SHA-pinned DEV.utf8.bin is byte-identical:
        # resolve spans against that file rather than the historical P1 tree.
        manifest, raw_file = self.root / "DEV.jsonl", self.root / "DEV.utf8.bin"
        for path in (manifest, raw_file):
            bound = receipt["output_files"][path.name]
            if path.stat().st_size != bound["bytes"] or sha(path) != bound["sha256"]:
                raise ValueError(f"P2 {path.name} original bytes changed")
        total_bytes = raw_file.stat().st_size
        with manifest.open(encoding="utf-8") as rows, raw_file.open("rb") as data:
            for line in rows:
                row = json.loads(line)
                span = row.get("original_utf8")
                if (row.get("schema") != "t64-p1-original-utf8-v2"
                        or row.get("role") != "dev" or row.get("split") != "DEV"
                        or row.get("exclusion") is not None
                        or row.get("rights", {}).get("private_research_only_release_unreviewed") is not False
                        or not isinstance(span, dict)
                        or not isinstance(span.get("path"), str)
                        or Path(span["path"]).name != "DEV.utf8.bin"
                        or type(span.get("offset")) is not int or span["offset"] < 0
                        or type(span.get("length")) is not int or span["length"] < 1
                        or span["length"] != row.get("byte_len")
                        or span["offset"] + span["length"] > total_bytes):
                    raise ValueError("invalid P2 original DEV role or span")
                data.seek(span["offset"])
                original = data.read(span["length"])
                if hashlib.sha256(original).hexdigest() != row.get("sha256"):
                    raise ValueError("P2 DEV original document hash changed")
                yield row, original.decode("utf-8", errors="strict")

    def val_batches(self, name, n_seqs, batch_size, device):
        if name != "general" or n_seqs <= 0 or batch_size <= 0:
            raise ValueError("invalid P2 DEV validation request")
        rows, emitted = [], 0
        self.scored_utf8_bytes, self.complete_dev = 0, False
        # Refuse EVAL/legacy arrays; verify the full pinned DEV files and each
        # original source span before emitting a scored window.
        for _, text in self._rows(self._receipt()):
            x, y = document(self.tokenizer, text)
            for start in range(0, len(y), self.seq_len):
                if emitted >= n_seqs:
                    if rows:
                        yield CatalogDev._batch(self, rows, device)
                    return
                context = x[max(0, start - self.left_len):start]
                rows.append((x[start:start + self.seq_len], y[start:start + self.seq_len],
                             [PAD] * (self.left_len - len(context)) + context))
                emitted += 1
                if len(rows) == batch_size:
                    yield CatalogDev._batch(self, rows, device)
                    rows = []
            # Count original scored bytes only after all of a document's
            # targets were covered (including a masked final partial window).
            self.scored_utf8_bytes += len(text.encode("utf-8"))
        if not emitted:
            raise ValueError("P2 DEV has no usable sequences")
        if rows:
            yield CatalogDev._batch(self, rows, device)
        self.complete_dev = True
