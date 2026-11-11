"""Trainer adapter for the E3 v2 shared-byte schedule."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.paired_schedule import updates
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.stream_documents import FAMILIES, documents


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PairedSampler:
    def __init__(self, spec_file, expected_sha, arm, tokenizer_file, arch_file, batch_size, grad_accum, seq_len, seed, *, prefetch=False, planned_steps=None, global_target_ce=False):
        spec_file = Path(spec_file)
        if sha(spec_file) != expected_sha:
            raise ValueError("E3 v2 spec hash mismatch")
        spec = json.loads(spec_file.read_text(encoding="utf8"))
        if arm not in ("p16", "c16") or spec["seed"] != seed:
            raise ValueError("E3 v2 arm or seed mismatch")
        for item in spec["files"].values():
            if sha(item["path"]) != item["sha256"]:
                raise ValueError("E3 v2 input file hash mismatch")
        files = {k: Path(v["path"]) for k, v in spec["files"].items()}
        if sha(tokenizer_file) != spec["files"][arm]["sha256"] or sha(arch_file) != spec["files"]["arch"]["sha256"]:
            raise ValueError("E3 v2 tokenizer or architecture mismatch")
        self.excluded = set()
        with files["panel"].open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                digest = hashlib.sha256(row["text"].encode("utf8")).hexdigest()
                if digest != row["sha256"]:
                    raise ValueError("E3 v2 panel document digest mismatch")
                self.excluded.add(digest)
        if not self.excluded:
            raise ValueError("E3 v2 panel is empty")
        old = Tokenizer.from_file(str(files["source_tokenizer"]))
        p16, c16 = (Tokenizer.from_file(str(files[a])) for a in ("p16", "c16"))
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.tokenizer_identity import verify_identity
        self.tokenizer_identities = {name: verify_identity(name, sha(files[name]), tokenizer)
                                     for name, tokenizer in (("p16", p16), ("c16", c16))}
        rng = np.random.default_rng(seed)
        family_paths = {f: files[f] for f in FAMILIES}
        weights = np.array([.45, .20, .33], dtype=float)
        weights /= weights.sum()
        def stream():
            iters = {f: iter(documents(family_paths[f], old)) for f in FAMILIES}
            while True:
                family = FAMILIES[int(rng.choice(len(FAMILIES), p=weights))]
                try:
                    yield next(iters[family])
                except StopIteration:
                    iters[family] = iter(documents(family_paths[family], old))
                    yield next(iters[family])
        self.generator = updates(stream(), p16, c16, byte_budget=spec["byte_budget"],
                                 batch_size=batch_size, grad_accum=grad_accum,
                                 seq_len=seq_len, excluded=self.excluded)
        if prefetch:
            if planned_steps is None or planned_steps < 1:
                raise ValueError("prefetch requires a positive planned step count")
            from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.one_ahead import OneAhead
            self.generator = OneAhead(self.generator, planned_steps)
        self.prefetch = prefetch
        self.global_target_ce = global_target_ce
        self.total_valid_targets = None
        self.arm = arm
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.micro = 0
        self.current = None
        self.val = {}
        self.total_bytes = self.total_real_tokens = self.total_padded_positions = 0
        self.stats = {}
        self.stream_digest = hashlib.sha256()

    def batch(self, batch_size, device):
        if batch_size != self.batch_size:
            raise ValueError("E3 v2 batch geometry mismatch")
        if self.micro == 0:
            started = time.perf_counter()
            self.current = next(self.generator)
            elapsed = time.perf_counter() - started
            wait_s = self.generator.last_wait_s if self.prefetch else elapsed
            build_s = self.generator.last_build_s if self.prefetch else elapsed
            if self.global_target_ce:
                self.total_valid_targets = int(np.count_nonzero(self.current["arms"][self.arm]["y"] != 65535))
                if not self.total_valid_targets:
                    raise ValueError("E3 v2 update contains no labelled targets")
            update_digest = hashlib.sha256()
            for doc_sha in self.current["document_sha256"]:
                digest_bytes = bytes.fromhex(doc_sha)
                update_digest.update(digest_bytes)
                self.stream_digest.update(digest_bytes)
            self.total_bytes += self.current["bytes"]
            self.total_real_tokens += self.current["arms"][self.arm]["real_tokens"]
            self.total_padded_positions += self.current["arms"][self.arm]["padded_positions"]
            self.stats = {"document_stream_sha256": self.stream_digest.hexdigest(),
                          "update_document_sha256": update_digest.hexdigest(),
                          "update_ready_wait_s": wait_s, "update_build_s": build_s,
                          "bytes": self.current["bytes"], "documents": self.current["documents"],
                          "real_tokens": self.current["arms"][self.arm]["real_tokens"],
                          "padded_positions": self.current["arms"][self.arm]["padded_positions"],
                          "total_bytes": self.total_bytes, "total_real_tokens": self.total_real_tokens,
                          "total_padded_positions": self.total_padded_positions}
        arm = self.current["arms"][self.arm]
        x = torch.from_numpy(arm["x"][self.micro].astype(np.int64)).to(device)
        y = arm["y"][self.micro].astype(np.int64)
        y[y == 65535] = -100
        y = torch.from_numpy(y).to(device)
        left = torch.from_numpy(arm["left"][self.micro].astype(np.int64)).to(device)
        self.micro = (self.micro + 1) % self.grad_accum
        return x, y, left

    def close(self):
        if self.prefetch:
            self.generator.close()

    def state(self):
        # Fresh runs only: do not claim resumability until stream cursors are saved.
        return {"unsupported_resume": True, **self.stats}
