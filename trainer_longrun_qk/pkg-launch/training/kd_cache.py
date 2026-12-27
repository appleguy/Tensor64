"""Teacher cache: writer, loader and alignment validation.

Reuses the earlier n1kd-cache-v1 arrays (top-k int16 ids, float32 probabilities, float32 lumped tail,
manifest pinned by sha256) and adds sharding, a per-row alignment digest and a stricter header.
Matched KLM stores the selected probabilities in fp16 and keeps fp32 for the lumped tail.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from .identity import sha256_file
from .kd_loss import check_partition
from .kd_packing import MATCHED
from .kd_packing import (check_packing_chunked, CONTEXT_POLICIES, CONTRACTS, CONVENTION, LEGACY, N1DATA, policies_for, MASK, POS, SEG, X, Y, check_packing, classify,  # noqa: F401
                     convention_ok, convention_probe, policy_planes, row_digests)

FORMAT = "n1kd-cache-v3"     # v2 plus an explicit per-position teacher mask
ARRAYS = ("topk_idx", "topk_prob", "tail_prob", "row_digest", "teacher_mask")


def top_partition(logits: torch.Tensor, k: int):
    """Exact teacher partition from full logits (rows, T, V): top-k ids, probs, lumped tail mass."""
    p = torch.softmax(logits.double(), -1)
    top = p.topk(k, -1)
    tail = p.scatter(-1, top.indices, 0.0).sum(-1)    # exact, no 1 - sum cancellation
    return top.indices.to(torch.int16), top.values.float(), tail.float()


CHECK_ROWS = 2048      # rows validated at a time; matches the production shard size


def check_topk_ids(ids, valid, vocab, unique=True):
    """Top-k ids must lie in [0, vocab) and (when unique) be distinct per valid position. Vectorized."""
    ids = np.asarray(ids)
    if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= vocab):
        raise ValueError(f"teacher top-k ids outside [0, {vocab})")
    if unique and ids.shape[-1] > 1:
        s = np.sort(ids, axis=-1)
        if bool((np.asarray(valid, bool) & (s[..., 1:] == s[..., :-1]).any(-1)).any()):
            raise ValueError("teacher top-k ids are not unique at a valid position")


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _clear_dir(path):
    """Remove a flat cache directory (files only), never recursing."""
    for entry in Path(path).iterdir():
        if entry.is_dir():
            raise ValueError(f"unexpected directory {entry} inside a cache directory")
        entry.unlink()
    Path(path).rmdir()


def write_cache(folder, *, rows, logits_fn, k, teacher, tokenizer_sha256, data_manifest_sha256,
                data_train_sha256, global_rows, vocab, teacher_checkpoint, context_policy=None,
                packing_contract=LEGACY, shard_rows=None, batch=8, teacher_mask=None, replace=False):
    """Write a cache for `rows` (n, 5, T). `logits_fn(x, seg, pos) -> (b, T, V)` is the teacher.

    teacher = dict(model_id=..., progress=...); its sha256 is computed here from the bytes of `teacher_checkpoint`
    (a caller-supplied `sha256` must agree). `logits_fn` receives the segment and position planes of
    `context_policy` (see packing.policy_planes), recorded in the header. Convention: position t predicts y[t];
    the write fails if a probe shows the teacher aligned better with y[t-1] or y[t+1]. Positions with mask 0 are zeroed so the cache holds
    nothing the loss cannot use. Returns the sha256 of the manifest, which the training run must pin.

    Device: `logits_fn` takes CPU x, seg, pos and may return a CUDA tensor of shape exactly (b, context, vocab).
    The finite check and `top_partition` run on the logits' own device; only the compact top-k ids, probabilities
    and tail mass are moved to the host (`.cpu()`), where the host-side masks apply. The full logits never reach the host.

    Atomic output: everything is written to a partial sibling directory holding an
    `INCOMPLETE` marker (fsynced files, then the manifest, then the marker is removed and the directory fsynced)
    and renamed into place. An existing complete cache is refused unless replace=True; then the old cache is renamed
    aside, the new one renamed in, and the old removed (two renames; the old one is restored if the second fails).
    An interrupted build leaves the old cache untouched and a partial directory marked INCOMPLETE.
    """
    final = Path(folder)
    if (final / "cache-manifest.json").exists():
        if not replace:
            raise FileExistsError(f"{final} holds a complete cache; pass replace=True to swap it atomically")
    elif final.exists() and any(final.iterdir()) and not replace:
        raise FileExistsError(f"{final} exists, is not empty and holds no complete cache")
    matched = packing_contract == MATCHED
    prob_type = np.float16 if matched else np.float32
    folder = final.parent / f"{'' if matched else '.'}{final.name}.partial-{os.getpid()}"
    if folder.exists():
        _clear_dir(folder)
    folder.mkdir(parents=True)
    (folder / "INCOMPLETE").write_text("cache build in progress or interrupted; do not use\n")
    rows = rows if isinstance(rows, np.ndarray) else np.asarray(rows)      # a memory map stays a memory map
    if packing_contract not in CONTRACTS:
        raise ValueError(f"unknown packing contract {packing_contract!r}")
    counts = check_packing_chunked(rows, packing_contract, CHECK_ROWS)
    context_policy = context_policy or policies_for(packing_contract)[0]
    if context_policy not in policies_for(packing_contract):
        raise ValueError(f"unknown context policy {context_policy!r}")
    teacher = dict(teacher)
    ck = (subprocess.check_output(["zhash", "-"], input=teacher_checkpoint).decode().split()[0]
          if isinstance(teacher_checkpoint, bytes) else sha256_file(teacher_checkpoint))
    if teacher.get("sha256", ck) != ck:
        raise ValueError("teacher sha256 differs from the checkpoint bytes")
    teacher["sha256"], teacher["convention"] = ck, CONVENTION
    n, _, context = rows.shape
    if teacher_mask is not None and not isinstance(teacher_mask, np.ndarray):
        teacher_mask = np.asarray(teacher_mask)
    if teacher_mask is not None and (teacher_mask.dtype.kind not in "biuf" or teacher_mask.shape != (n, context)):
        raise ValueError("teacher_mask must be a numeric or bool (rows, context) array")

    def tm(a, b):
        """Rows [a, b) of the teacher mask as uint8, validated as 0/1 before any cast (NaN fails both tests)."""
        if teacher_mask is None:
            return np.ones((b - a, context), np.uint8)
        raw = np.asarray(teacher_mask[a:b])
        if not bool(((raw == 0) | (raw == 1)).all()):
            raise ValueError("teacher_mask must contain only 0/1 (or False/True); no other value, NaN included")
        return np.ascontiguousarray(raw.astype(np.uint8))
    for a in range(0, n, CHECK_ROWS):                    # reject a bad mask before any teacher pass
        tm(a, min(a + CHECK_ROWS, n))
    if n % global_rows:
        raise ValueError("rows must be whole updates")
    if k < 1 or k > vocab or vocab > 32767:
        raise ValueError("bad top-k or vocabulary for int16 ids")
    shard_rows = shard_rows or n
    if shard_rows % global_rows and shard_rows != n:
        raise ValueError("shards must hold whole updates")
    shards, mass_sum, mass_n, mass_min = [], 0.0, 0, float("inf")
    probe_sum = {}
    for s, first in enumerate(range(0, n, shard_rows)):
        stop = min(first + shard_rows, n)
        part = np.ascontiguousarray(rows[first:stop], dtype="<i4")
        pmask = tm(first, stop)
        idx = np.zeros((len(part), context, k), np.int16)
        prob = np.zeros((len(part), context, k), prob_type)
        tail = np.zeros((len(part), context), np.float32)
        for b in range(0, len(part), batch):
            c = torch.as_tensor(part[b:b + batch], dtype=torch.long)
            seg_b, pos_b = policy_planes(part[b:b + batch], context_policy)
            with torch.no_grad():
                lg = logits_fn(c[:, X], torch.as_tensor(seg_b, dtype=torch.long), torch.as_tensor(pos_b, dtype=torch.long))
            if tuple(lg.shape) != (len(c), context, vocab):
                raise ValueError(f"teacher logits shape {tuple(lg.shape)} != {(len(c), context, vocab)}")
            if not bool(torch.isfinite(lg).all()):
                raise ValueError("teacher logits are not finite")
            # The KLM teacher and student suppress PAD and BOS. Exclude them
            # before top-k even if a very peaked distribution underflows.
            offset = 2 if matched else 0
            i, p, t = (a.cpu() for a in top_partition(lg[..., offset:], k))
            i += offset
            del lg
            check_topk_ids(i.numpy(), (part[b:b + batch, MASK] != 0) & (pmask[b:b + batch] != 0), vocab)
            keep = torch.as_tensor((part[b:b + batch, MASK] != 0) & (pmask[b:b + batch] != 0))
            idx[b:b + batch] = (i * keep[..., None]).numpy()
            prob[b:b + batch] = (p * keep[..., None]).numpy()
            tail[b:b + batch] = (t * keep).numpy()
            m = p.sum(-1)[keep].double()
            if m.numel():
                mass_sum, mass_n, mass_min = mass_sum + float(m.sum()), mass_n + m.numel(), min(mass_min, float(m.min()))
        kd_valid = (part[:, MASK] != 0) & (pmask != 0)
        check_partition(torch.from_numpy(prob), torch.from_numpy(tail), torch.from_numpy(kd_valid.astype(np.int64)))
        for kk, vv in convention_probe(idx, part, kd_valid).items():
            probe_sum.setdefault(kk, []).append((vv, int(kd_valid.sum())))
        files = {}
        for name, array in (("topk_idx", idx), ("topk_prob", prob), ("tail_prob", tail),
                            ("row_digest", row_digests(part)), ("teacher_mask", pmask)):
            fname = f"shard-{s:04d}-{name}.npy"
            tmp = folder / ("." + fname + ".tmp")
            with tmp.open("wb") as f:
                np.save(f, array)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, folder / fname)
            files[name] = dict(file=fname, bytes=(folder / fname).stat().st_size, sha256=sha256_file(folder / fname))
        shards.append(dict(first_row=first, rows=stop - first, files=files))
        if matched:
            print(json.dumps(dict(cached_rows=stop, total_rows=n, valid_targets=mass_n)), flush=True)
    probe = {kk: float(sum(v * w for v, w in vs) / max(sum(w for _, w in vs), 1)) for kk, vs in probe_sum.items()}
    if k < vocab and not convention_ok(probe):      # a full-vocabulary top-k hits everywhere: no signal
        raise ValueError(f"teacher is not aligned with 'position t predicts y[t]': top-k hit rate by shift {probe}")
    manifest = dict(
        format=FORMAT, teacher=teacher, context_policy=context_policy, convention_probe=probe,
        tokenizer_sha256=tokenizer_sha256,
        data_manifest_sha256=data_manifest_sha256, data_train_sha256=data_train_sha256,
        context=context, rows=n, global_rows=global_rows, updates=n // global_rows, topk=k, vocab=vocab,
        dtypes=dict(topk_idx="int16", topk_prob=np.dtype(prob_type).name, tail_prob="float32", row_digest="uint8[32]", teacher_mask="uint8"),
        temperature=1.0, alignment="row i of the cache is row i of train.npy; row_digest = sha256(int32 LE planes "
                                   "x,y,seg,pos,mask); masked positions hold zeros",
        packing=dict(contract=packing_contract,
                     source=("pack_bestfit_c512.py sha256 804d28c0f8ddee4af760fdc7df2e53bda3812fe6c61ed3db39b7114287b0c047"
                             if packing_contract == LEGACY else
                             "n1data.matched.MatchedRows klm4k" if matched else "n1data.pack_rows at stack commit 65d0ff4"),
                     valid_rule=("input > 0 and target >= 0" if packing_contract == LEGACY
                                 else "the packer supervision plane (explicit; no label inference)"), counts=counts),
        stats=dict(topk_mass_mean=mass_sum / mass_n if mass_n else 0.0, topk_mass_min=mass_min if mass_n else 0.0),
        shards=shards)
    raw = (json.dumps(manifest, sort_keys=True, indent=1) + "\n").encode()
    tmp = folder / ".cache-manifest.json.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, folder / "cache-manifest.json")
    (folder / "INCOMPLETE").unlink()
    _fsync_dir(folder)
    backup = None
    if final.exists():
        backup = final.parent / f".{final.name}.old-{os.getpid()}"
        os.replace(final, backup)
    try:
        os.replace(folder, final)
    except BaseException:
        if backup is not None:
            os.replace(backup, final)
        raise
    _fsync_dir(final.parent)
    if backup is not None:
        _clear_dir(backup)
    return hashlib.sha256(raw).hexdigest()


class TeacherCache:
    """Validated, memory-mapped cache. Every mismatch raises ValueError at load or at `chunk`."""

    def __init__(self, folder, *, manifest_sha256, expected_context, expected_data_manifest, expected_train_sha,
                 expected_tokenizer_sha, expected_global_rows, expected_vocab, min_rows, expected_teacher_sha256,
                 expected_context_policy, expected_packing_contract=LEGACY, teacher_checkpoint=None, verify_files=True):
        self.dir = Path(folder)
        raw = (self.dir / "cache-manifest.json").read_bytes()
        digest = sha256_file(self.dir / "cache-manifest.json")
        if digest != manifest_sha256:
            raise ValueError(f"cache manifest digest differs: {digest} != {manifest_sha256}")
        m = json.loads(raw)
        if m.get("format") != FORMAT:
            raise ValueError("unknown cache format")
        for name, got, want in (("context", m["context"], expected_context),
                                ("data manifest", m["data_manifest_sha256"], expected_data_manifest),
                                ("training data", m["data_train_sha256"], expected_train_sha),
                                ("tokenizer", m["tokenizer_sha256"], expected_tokenizer_sha),
                                ("global_rows", m["global_rows"], expected_global_rows),
                                ("vocabulary", m["vocab"], expected_vocab),
                                ("teacher checkpoint sha256", m["teacher"].get("sha256"), expected_teacher_sha256),
                                ("teacher convention", m["teacher"].get("convention"), CONVENTION),
                                ("context policy", m.get("context_policy"), expected_context_policy),
                                ("packing contract", m.get("packing", {}).get("contract"), expected_packing_contract)):
            if got != want:
                raise ValueError(f"cache {name} differs: {got!r} != {want!r}")
        if m["updates"] * m["global_rows"] != m["rows"] or m["rows"] < min_rows:
            raise ValueError("cache rows do not cover the requested updates")
        for key in ("model_id", "sha256"):
            if not m["teacher"].get(key):
                raise ValueError(f"cache header missing teacher {key}")
        if teacher_checkpoint is not None and sha256_file(teacher_checkpoint) != m["teacher"]["sha256"]:
            raise ValueError("teacher checkpoint bytes differ from the cache header")
        if m["topk"] < m["vocab"] and not convention_ok(m.get("convention_probe") or {"0": 0.0, "-1": 1.0, "1": 1.0}):
            raise ValueError("cache header probe shows a shifted teacher")
        self.manifest, self.manifest_sha256 = m, digest
        self.rows, self.context, self.topk, self.vocab = m["rows"], m["context"], m["topk"], m["vocab"]
        self._shards = []
        expect_first = 0
        for sh in m["shards"]:
            if sh["first_row"] != expect_first or set(sh["files"]) != set(ARRAYS):
                raise ValueError("cache shards are not contiguous or miss arrays")
            arrays = {}
            for name, meta in sh["files"].items():
                p = self.dir / meta["file"]
                if not p.exists() or p.stat().st_size != meta["bytes"]:
                    raise ValueError(f"cache file missing or wrong size: {meta['file']}")
                if verify_files and sha256_file(p) != meta["sha256"]:
                    raise ValueError(f"cache file sha256 differs: {meta['file']}")
                arrays[name] = np.load(p, mmap_mode="r")
            r = sh["rows"]
            want = dict(topk_idx=((r, self.context, self.topk), np.int16),
                        topk_prob=((r, self.context, self.topk), np.float16 if expected_packing_contract == MATCHED else np.float32),
                        tail_prob=((r, self.context), np.float32), row_digest=((r, 32), np.uint8),
                        teacher_mask=((r, self.context), np.uint8))
            for name, (shape, dtype) in want.items():
                if arrays[name].shape != shape or arrays[name].dtype != dtype:
                    raise ValueError(f"cache array shape or dtype mismatch: {name}")
            self._shards.append((sh["first_row"], sh["rows"], arrays))
            expect_first += r
        if expect_first != self.rows:
            raise ValueError("cache shards do not add up to rows")

    def accept(self, data, sample=256):
        """Once, at start or resume: check a fixed representative sample (evenly spaced rows, always including the
        first and last) for alignment with the training rows, valid unique top-k ids, the partition and the
        convention (position t predicts y[t]). Raises ValueError. Not repeated per minibatch."""
        n = min(self.rows, len(data))
        picks = np.unique(np.linspace(0, n - 1, min(sample, n)).astype(np.int64))
        total = {}
        for r in picks:
            rows = np.array(data[r:r + 1])
            check_packing(rows, self.manifest["packing"]["contract"])
            if not np.array_equal(row_digests(rows), self._take("row_digest", int(r), 1)):
                raise ValueError(f"cache row {int(r)} does not match the training rows (alignment)")
            ids = self._take("topk_idx", int(r), 1)
            tmask = self._take("teacher_mask", int(r), 1)
            valid = (rows[:, MASK] != 0) & (tmask != 0)
            check_topk_ids(ids, valid, self.vocab)
            check_partition(torch.from_numpy(self._take("topk_prob", int(r), 1)), torch.from_numpy(self._take("tail_prob", int(r), 1)),
                            torch.from_numpy(valid.astype(np.int64)))
            if self.topk < self.vocab:
                for kk, vv in convention_probe(ids, rows, valid).items():
                    total.setdefault(kk, []).append((vv, int(valid.sum())))
        if total:
            probe = {kk: sum(v * w for v, w in vs) / max(sum(w for _, w in vs), 1) for kk, vs in total.items()}
            if not convention_ok(probe, margin=0.0):
                raise ValueError(f"cached teacher is shifted against the training rows: hit rate by shift {probe}")
        return dict(sample_rows=len(picks), first=int(picks[0]), last=int(picks[-1]))

    def _take(self, name, row0, rows):
        out = []
        for first, count, arrays in self._shards:
            lo, hi = max(row0, first), min(row0 + rows, first + count)
            if lo < hi:
                out.append(np.array(arrays[name][lo - first:hi - first]))
        return np.concatenate(out) if out else None

    def chunk(self, row0, batch_rows, device="cpu"):
        """Teacher partition for training rows [row0, row0+n). `batch_rows` is the (n,5,T) training slice.

        The slice's digests must equal the cache's: any change in token, segment, position or mask raises.
        """
        n = len(batch_rows)
        if row0 < 0 or row0 + n > self.rows:
            raise ValueError(f"cache row slice [{row0}, {row0 + n}) outside [0, {self.rows})")
        if batch_rows.shape[1:] != (5, self.context):
            raise ValueError("training rows have another context than the cache")
        check_packing(batch_rows, self.manifest["packing"]["contract"])
        if not np.array_equal(row_digests(batch_rows), self._take("row_digest", row0, n)):
            raise ValueError(f"cache rows [{row0}, {row0 + n}) do not match the training rows (alignment)")
        ids = self._take("topk_idx", row0, n)
        tmask = self._take("teacher_mask", row0, n)
        kd_valid = (np.asarray(batch_rows)[:, MASK] != 0) & (tmask != 0)
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.vocab):      # cheap per-step bound only
            raise ValueError("cached top-k ids outside the vocabulary")
        if self.manifest["packing"]["contract"] == MATCHED:
            if not tmask.all() or np.any(ids[kd_valid] < 2):
                raise ValueError("KLM requires all supervised positions and no PAD or BOS in top-k")
        idx = torch.from_numpy(ids.astype(np.int64))
        q = torch.from_numpy(self._take("topk_prob", row0, n))
        tail = torch.from_numpy(self._take("tail_prob", row0, n))
        check_partition(q, tail, torch.from_numpy(kd_valid.astype(np.int64)))
        return idx.to(device), q.to(device), tail.to(device), torch.from_numpy(tmask.astype(np.int64)).to(device)

    def identity(self, weight, temperature, renorm_topk):
        m = self.manifest
        return dict(weight=weight, temperature=temperature, renorm_topk=renorm_topk, topk=self.topk,
                    cache_manifest_sha256=self.manifest_sha256, context_policy=m["context_policy"], packing_contract=m["packing"]["contract"], cache_rows=self.rows, teacher=m["teacher"],
                    tokenizer_sha256=m["tokenizer_sha256"], data_train_sha256=m["data_train_sha256"])
