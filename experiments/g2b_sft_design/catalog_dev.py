"""Stream provisional, pinned DEV records for the G2-B trainer fixture.

This is not corpus admission or near-duplicate verification. The catalog must
remain immutable while in use and must have been built by source_catalog.
"""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

from experiments.g2b_sft_design.source_catalog import _check_sha, _sha256
from experiments.g2b_sft_design.templates import IGNORE, PAD, chat, document


class CatalogDev:
    def __init__(self, path, sha, dev_sha, tokenizer, seq_len, left_len):
        _check_sha(sha)
        _check_sha(dev_sha)
        if seq_len < 2 or left_len < 1:
            raise ValueError("invalid DEV sequence configuration")
        self.path = Path(path).resolve(strict=True)
        self.sha, self.dev_sha = sha, dev_sha
        self.tokenizer, self.seq_len, self.left_len = tokenizer, seq_len, left_len
        self._verify()
        with closing(self._connect()) as db:
            kinds = {row[0] for row in db.execute("SELECT DISTINCT kind FROM sources WHERE role='DEV'")}
        if not kinds or not kinds <= {"general", "chat"}:
            raise ValueError("invalid DEV source kinds")
        self.val = {kind: True for kind in sorted(kinds)}

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)

    def _verify(self):
        if _sha256(self.path) != self.sha:
            raise ValueError("DEV catalog hash mismatch")
        with closing(self._connect()) as db:
            row = db.execute("SELECT sha256,phase,synthetic FROM manifests WHERE role='DEV'").fetchone()
            if row not in ((self.dev_sha, None, 1), (self.dev_sha, None, 2)):
                raise ValueError("DEV catalog binding differs or is not a CPU fixture")

    def val_batches(self, name, n_seqs, batch_size, device):
        if name not in self.val or n_seqs <= 0 or batch_size <= 0:
            raise ValueError("invalid DEV validation request")
        self._verify()
        rows, emitted = [], 0
        with closing(self._connect()) as db:
            query = ("SELECT r.body FROM records r JOIN sources s ON r.role=s.role "
                     "AND r.source_id=s.source_id WHERE r.role='DEV' AND s.kind=? ORDER BY r.rowid")
            for (body,) in db.execute(query, (name,)):
                record = json.loads(body)
                if record.get("role") != "DEV" or record.get("kind") != name:
                    raise ValueError("catalog returned a non-DEV record")
                if name == "chat":
                    x, y = chat(self.tokenizer, record["turns"], max_tokens=self.seq_len)
                    pieces = [(x, y, [PAD] * self.left_len)]
                else:
                    x, y = document(self.tokenizer, record["text"])
                    pieces = ((x[start:start + self.seq_len], y[start:start + self.seq_len],
                               [PAD] * (self.left_len - len(x[max(0, start - self.left_len):start]))
                               + x[max(0, start - self.left_len):start])
                              for start in range(0, len(y), self.seq_len)
                              if 20 * min(self.seq_len, len(y) - start) >= 19 * self.seq_len)
                for xpart, ypart, left in pieces:
                    rows.append((xpart, ypart, left))
                    emitted += 1
                    if len(rows) == batch_size or emitted == n_seqs:
                        yield self._batch(rows, device)
                        rows = []
                    if emitted == n_seqs:
                        return
        if emitted == 0:
            raise ValueError("DEV source has no usable sequences")
        if rows:
            yield self._batch(rows, device)

    def _batch(self, rows, device):
        import torch
        xs, ys, left = [], [], []
        for x, y, context in rows:
            pad = self.seq_len - len(x)
            xs.append(x + [PAD] * pad)
            ys.append(y + [IGNORE] * pad)
            left.append(context)
        return tuple(torch.tensor(v, dtype=torch.long, device=device) for v in (xs, ys, left))
