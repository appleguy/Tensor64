"""Whole-document sampler (owner order: train on whole documents, not snippets).

A row holds whole documents from one source. A document that fits in a row is
never cut; a longer document is cut only into consecutive full rows. The unused
tail of a row is EOS input with target -100 (no loss).

Ported from `Research/c2k-enhancement-20261210/wholedoc.py` with the resume
contract the audit (`whole-doc-resume-audit-20261210.md`) asked for: the saved
state carries the per-source scan cursors, the ordered pool of pending spans,
the long-document tails and the PRNG row counter, so the next emitted batch
after a resume is byte-identical to the uninterrupted run. `data_pos` keeps the
effective per-source document ordinals for humans and every legacy tool.
"""
from __future__ import annotations

import hashlib
import math
import os
import tempfile

import numpy as np
import torch


def doc_index(path: str, cache_dir: str | None = None):
    """Return (memmap, z) where z[i] is the EOS before document i.

    Document i is d[z[i] + 1 : z[i + 1] + 1], EOS included. z[0] = -1. The
    index is cached by realpath, length and mtime, like the live loader.
    """
    d = np.memmap(path, dtype=np.uint16, mode="r")
    cache_dir = cache_dir or os.environ.get("C2K_DOCIDX") or os.environ.get(
        "TRAINER_CORE_DOCIDX") or os.path.join(tempfile.gettempdir(), "docidx")
    key = hashlib.sha1(f"{os.path.realpath(path)}:{len(d)}:{int(os.path.getmtime(path))}"
                       .encode()).hexdigest()[:16]
    f = os.path.join(cache_dir, f"docidx-{key}.npy")
    if not os.path.exists(f):
        chunk = 1 << 26
        zeros = [np.flatnonzero(d[i:i + chunk] == 0) + i for i in range(0, len(d), chunk)]
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f + ".tmp.npy"
        np.save(tmp, np.concatenate([[-1], np.concatenate(zeros)]).astype(np.int64))
        os.replace(tmp, f)
    return d, np.load(f)


class WholeDocMix:
    """Per-row source choice plus per-source document packing (see module doc)."""

    POOL = 48          # documents per source waiting for a row they fit in
    STATE_VERSION = 1

    def __init__(self, mix, ctx: int, batch: int, seed: int = 0, *,
                 cache_dir: str | None = None, pin: bool = False):
        self.ctx, self.bsz, self.seed, self.pin = int(ctx), int(batch), int(seed), bool(pin)
        w = np.array([float(m["weight"]) for m in mix])
        self.w = w / w.sum()
        self.mix = mix
        self.data, self.z = zip(*[doc_index(m["path"], cache_dir) for m in mix])
        self.n = [len(z) - 1 for z in self.z]
        if any(n < 1 for n in self.n):
            raise ValueError("whole-document sampler needs at least one EOS-terminated "
                             "document per source")
        self.stride = []
        for n in self.n:
            s = max(1, int(n * 0.6180339887))
            while math.gcd(s, n) != 1:
                s += 1
            self.stride.append(s)
        self._pos = [0] * len(mix)
        self.pool: list[list[tuple[int, int]]] = [[] for _ in mix]
        self.tail: list[tuple[int, int] | None] = [None] * len(mix)
        self.rows = 0
        self.off = 12345  # the golden-ratio permutation starts at this offset

    # -- positions ----------------------------------------------------------
    @property
    def pos(self):
        """Effective next-document ordinals: documents still in the pool or a
        tail are re-read on a resume, so they do not count as consumed."""
        return [max(0, p - len(q) - (t is not None))
                for p, q, t in zip(self._pos, self.pool, self.tail)]

    @pos.setter
    def pos(self, v):
        self._pos = [int(x) for x in v]
        self.pool = [[] for _ in v]
        self.tail = [None] * len(v)
        self.rows = int(sum(v))

    def from_tokens(self, v):
        """Translate contiguous-loader token offsets (tokens already consumed)
        into the first whole document not completely behind that offset.

        The audit's fixture: an offset exactly at a document start must name
        that untouched document, not skip it. Counting documents whose EOS is
        strictly before `p` has that property at every boundary.
        """
        self.pos = [int(np.searchsorted(z[1:], p - 1, side="right")) for z, p in zip(self.z, v)]

    # -- sampling -----------------------------------------------------------
    def _draw(self, i: int):
        while len(self.pool[i]) < self.POOL:
            k = (self._pos[i] * self.stride[i] + self.off) % self.n[i]
            self._pos[i] += 1
            a, b = int(self.z[i][k]) + 1, int(self.z[i][k + 1]) + 1
            if b - a > 1:
                self.pool[i].append((a, b))

    def _row(self, i: int):
        L = self.ctx + 1
        row = np.zeros(L, np.int64)
        fill = 0
        if self.tail[i] is not None:  # continue a document longer than a row
            a, b = self.tail[i]
            self.tail[i] = None
            m = min(L, b - a)
            row[:m] = self.data[i][a:a + m]
            fill = m
            if b - a > L:
                self.tail[i] = (a + self.ctx, b)  # one shared token predicts each token once
        while fill < L:
            self._draw(i)
            p = self.pool[i]
            if fill == 0:
                a, b = p.pop(0)  # oldest first, so nothing waits forever
                m = min(L, b - a)
                row[:m] = self.data[i][a:a + m]
                fill = m
                if b - a > L:
                    self.tail[i] = (a + self.ctx, b)
                continue
            best = max((j for j, (a, b) in enumerate(p) if b - a <= L - fill),
                       key=lambda j: p[j][1] - p[j][0], default=None)
            if best is None:
                break
            a, b = p.pop(best)
            row[fill:fill + b - a] = self.data[i][a:b]
            fill += b - a
        y = row[1:].copy()
        y[max(0, fill - 1):] = -100
        return row[:-1], y

    def next_batch(self):
        src = np.random.default_rng([self.seed, self.rows]).choice(
            len(self.data), size=self.bsz, p=self.w)
        self.rows += self.bsz
        xs, ys = zip(*[self._row(int(i)) for i in src])
        x, y = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))
        return (x.pin_memory(), y.pin_memory()) if self.pin else (x, y)

    # -- exact resume state -------------------------------------------------
    def state(self) -> dict:
        return {
            "version": self.STATE_VERSION,
            "sampler": "wholedoc",
            "ctx": self.ctx,
            "batch": self.bsz,
            "pool_size": self.POOL,
            "seed": self.seed,
            "rows": self.rows,
            "cursor": [int(x) for x in self._pos],
            "pool": [[[int(a), int(b)] for a, b in q] for q in self.pool],
            "tail": [[int(t[0]), int(t[1])] if t is not None else None for t in self.tail],
            "sources": [{"n": int(n), "bytes": int(os.path.getsize(m["path"]))}
                        for m, n in zip(self.mix, self.n)],
        }

    def load_state(self, s: dict):
        if not isinstance(s, dict):
            raise ValueError(f"whole-document sampler state must be a dict, got {type(s).__name__}")
        if s.get("version") != self.STATE_VERSION or s.get("sampler") != "wholedoc":
            raise ValueError(f"unknown whole-document sampler state {s.get('sampler')!r} "
                             f"version {s.get('version')!r}")
        sources = s.get("sources") or []
        want = [{"n": int(n), "bytes": int(os.path.getsize(m["path"]))}
                for m, n in zip(self.mix, self.n)]
        if [{"n": int(x.get("n", -1)), "bytes": int(x.get("bytes", -1))} for x in sources] != want:
            raise ValueError("whole-document state source fingerprint mismatch (corpus changed)")
        if int(s.get("seed", -1)) != self.seed:
            raise ValueError(f"whole-document state seed {s.get('seed')!r}, this run {self.seed}")
        if int(s.get("ctx", -1)) != self.ctx or int(s.get("batch", -1)) != self.bsz:
            raise ValueError("whole-document state ctx/batch does not match this run")
        self._pos = [int(x) for x in s["cursor"]]
        self.pool = [[(int(a), int(b)) for a, b in q] for q in s["pool"]]
        self.tail = [tuple(int(x) for x in t) if t is not None else None for t in s["tail"]]
        self.rows = int(s["rows"])
