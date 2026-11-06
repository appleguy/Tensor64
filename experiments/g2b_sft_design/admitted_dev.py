"""Receipt-pinned original DEV stream for the bounded CPU fixture only.

The corpus must remain immutable during a run. This does not qualify it for
production, establish near-duplicate clearance, or inspect EVAL.
"""
import json
from pathlib import Path

from experiments.g2b_sft_design.admitted_cpu_canary import iter_role, sha
from experiments.g2b_sft_design.catalog_dev import CatalogDev
from experiments.g2b_sft_design.source_catalog import _check_sha
from experiments.g2b_sft_design.templates import PAD, document


class AdmittedDev:
    def __init__(self, root, receipt_sha, original_dev_sha, tokenizer, seq_len, left_len):
        _check_sha(receipt_sha)
        _check_sha(original_dev_sha)
        if seq_len < 2 or left_len < 1:
            raise ValueError("invalid DEV sequence configuration")
        self.root = Path(root).resolve(strict=True)
        self.receipt_sha, self.original_dev_sha = receipt_sha, original_dev_sha
        self.tokenizer, self.seq_len, self.left_len = tokenizer, seq_len, left_len
        self.val = {"general": True}
        self._receipt()

    def _receipt(self):
        path = self.root / "receipt.json"
        if sha(path) != self.receipt_sha:
            raise ValueError("admission receipt hash mismatch")
        receipt = json.loads(path.read_text())
        if (receipt.get("status") != "UNCLEAN"
                or receipt.get("admission_verdict") != "PASS_BOUNDED_ORIGINAL_BYTE_AND_SPLIT_CHECKS"
                or receipt["output_files"]["DEV.jsonl"]["sha256"] != self.original_dev_sha):
            raise ValueError("admitted DEV receipt binding differs")
        return receipt

    def val_batches(self, name, n_seqs, batch_size, device):
        if name != "general" or n_seqs <= 0 or batch_size <= 0:
            raise ValueError("invalid admitted DEV validation request")
        rows, emitted = [], 0
        for _, _, text in iter_role(self.root, "DEV", self._receipt()):
            x, y = document(self.tokenizer, text)
            for start in range(0, len(y), self.seq_len):
                if 20 * min(self.seq_len, len(y) - start) < 19 * self.seq_len:
                    continue
                context = x[max(0, start - self.left_len):start]
                rows.append((x[start:start + self.seq_len], y[start:start + self.seq_len],
                             [PAD] * (self.left_len - len(context)) + context))
                emitted += 1
                if len(rows) == batch_size or emitted == n_seqs:
                    yield CatalogDev._batch(self, rows, device)
                    rows = []
                if emitted == n_seqs:
                    return
        if not emitted:
            raise ValueError("admitted DEV has no usable sequences")
        if rows:
            yield CatalogDev._batch(self, rows, device)
