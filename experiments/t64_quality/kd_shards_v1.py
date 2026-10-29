"""HOST / UNCLEAN: immutable sparse t64_cache_hf chunks over a frozen train replay.

The manifest is a snapshot, never a live directory glob. Missing rows/draws are
CE-only. A new shard requires a new manifest and a new run, not a resume mutation.
Micro ranges are half-open and relative to record_meta.start_step. Only one
chunk is resident. This validates serialization/replay, not teacher quality.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.t64_quality.kd_loss_v1 import micro_sha

SCHEMA = "t64-kd-shards-v1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_file(root, pin):
    path = root / pin["path"]
    if sha256_file(path) != pin["sha256"]:
        raise ValueError(f"KD file hash mismatch: {path}")
    return path


class KDShardCache:
    def __init__(self, manifest, batch_size, seq_len):
        self.path = Path(manifest)
        self.root = self.path.parent
        self.manifest_sha256 = sha256_file(self.path)
        self.meta = json.loads(self.path.read_text())
        m = self.meta
        if m.get("schema") != SCHEMA or m.get("role") != "train":
            raise ValueError("KD shards require schema t64-kd-shards-v1 and role train")
        if m.get("label") != "UNCLEAN" or not m.get("residuals"):
            raise ValueError("KD shard manifest requires UNCLEAN and residuals")
        for key in ("weights_sha256", "tokenizer_sha256", "student_tokenizer_sha256", "projection_sha256"):
            value = m["teacher"].get(key, "")
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"KD requires teacher {key} pin")
        if (m["B"], m["S"]) != (batch_size, seq_len):
            raise ValueError("KD shard shape differs from trainer")
        self.n_micro, self.k = m["n_micro"], m["K"]
        if not 0 < self.k <= m["student_vocab"] or self.n_micro <= 0:
            raise ValueError("invalid KD dimensions")
        rec = m["record_meta"]
        if not np.isfinite(m["mass_floor"]) or not 0 < m["mass_floor"] <= 1:
            raise ValueError("invalid KD mass floor")
        if json.loads(checked_file(self.root, m["record_meta_pin"]).read_text()) != rec:
            raise ValueError("KD record metadata pin mismatch")
        if rec["B"] != batch_size or rec["S"] != seq_len or rec["n_micro"] != self.n_micro:
            raise ValueError("KD record metadata shape mismatch")
        self.sha = np.load(checked_file(self.root, m["replay_sha"]), mmap_mode="r", allow_pickle=False)
        if self.sha.shape != (self.n_micro, 8) or self.sha.dtype != np.uint8:
            raise ValueError("invalid KD replay hashes")
        self.shards = m["shards"]
        self.starts = []
        end = 0
        for entry in self.shards:
            lo, hi = entry["micro_lo"], entry["micro_hi"]
            if not end <= lo < hi <= self.n_micro:
                raise ValueError("overlapping, unsorted or out-of-range KD shards")
            self.starts.append(lo)
            end = hi
            path = checked_file(self.root, entry["meta"])
            meta = json.loads(path.read_text())
            if meta.get("schema") != "t64-cache-chunk-v1" or meta.get("kind") != "chunk" or meta.get("run", {}).get("smoke"):
                raise ValueError("KD requires complete production chunks")
            for key in ("projection_sha256", "projection_policy"):
                if meta.get(key) != m["teacher"][key]:
                    raise ValueError(f"KD teacher {key} mismatch")
            if meta.get("engine") != m["teacher"]["engine"]:
                raise ValueError("KD teacher engine mismatch")
            if (meta["micro_lo"], meta["micro_hi"], meta["top_k"]) != (lo, hi, self.k):
                raise ValueError("KD chunk metadata dimensions mismatch")
            if meta["npz_sha256"] != entry["payload"]["sha256"]:
                raise ValueError("KD chunk payload pin mismatch")
            verify = meta["verify"]
            if (verify["rows_checked"] <= 0 or verify["top1_mismatch"] or verify["id_set_mismatch"]
                    or not np.isfinite(verify["max_abs_value_diff"]) or not np.isfinite(verify["max_mass_rel_diff"])
                    or verify["max_abs_value_diff"] > verify["value_tol"]
                    or verify["max_mass_rel_diff"] > verify["mass_rtol"]):
                raise ValueError("KD chunk independent verification failed")
            # Verify every payload before the first optimizer update, including later shards.
            checked_file(self.root, entry["payload"])
        self._loaded, self._arrays = None, None

    def state_at(self, next_draw):
        if not 0 <= next_draw <= self.n_micro:
            raise ValueError("KD resume draw outside frozen replay")
        pos = bisect.bisect_right(self.starts, next_draw) - 1
        entry = self.shards[pos] if pos >= 0 and next_draw < self.shards[pos]["micro_hi"] else None
        return {"manifest_sha256": self.manifest_sha256, "next_draw": next_draw,
                "shard": entry["payload"]["sha256"] if entry else None,
                "draw_in_shard": next_draw - entry["micro_lo"] if entry else None}

    def _load(self, entry):
        key = entry["payload"]["sha256"]
        if self._loaded == key:
            return
        with np.load(checked_file(self.root, entry["payload"]), allow_pickle=False) as z:
            a = {k: z[k] for k in ("micro", "b", "s", "ids", "vals", "mass", "tail")}
        n = len(a["micro"])
        if not n or any(a[k].shape != (n,) for k in ("micro", "b", "s", "mass", "tail")):
            raise ValueError("KD sparse row dimensions mismatch")
        if any(a[k].dtype.kind not in "iu" for k in ("micro", "b", "s", "ids")):
            raise ValueError("KD row coordinates/ids must be integers")
        if a["ids"].shape != (n, self.k) or a["vals"].shape != (n, self.k):
            raise ValueError("KD top-k shape mismatch")
        meta = json.loads(checked_file(self.root, entry["meta"]).read_text())
        if meta["rows"] != n:
            raise ValueError("KD chunk row count mismatch")
        if (np.any(a["micro"] < entry["micro_lo"]) or np.any(a["micro"] >= entry["micro_hi"])
                or np.any(a["b"] < 0) or np.any(a["b"] >= self.meta["B"])
                or np.any(a["s"] < 0) or np.any(a["s"] >= self.meta["S"])
                or np.any(a["ids"] < 0) or np.any(a["ids"] >= self.meta["student_vocab"])):
            raise ValueError("KD coordinates/ids out of range")
        keys = (a["micro"].astype(np.int64) * self.meta["B"] + a["b"]) * self.meta["S"] + a["s"]
        if len(np.unique(keys)) != n or np.any(np.diff(np.sort(a["ids"], axis=1), axis=1) == 0):
            raise ValueError("duplicate KD position or top-k id")
        q, tail, mass = a["vals"], a["tail"], a["mass"]
        if (not all(np.isfinite(v).all() for v in (q, tail, mass)) or np.any(q < 0)
                or np.any(np.diff(q, axis=1) > 1e-7) or np.any(tail < 0) or np.any(tail > 1)
                or np.any(mass <= 0) or np.any(mass > 1.0001)
                or not np.allclose(q.astype(np.float64).sum(-1) + tail, 1, atol=2e-6, rtol=0)):
            raise ValueError("invalid KD probability/mass closure")
        # Below-floor rows are CE-only; mass is provenance, never an objective weight.
        a["valid"] = mass >= self.meta["mass_floor"]
        order = np.argsort(a["micro"], kind="stable")
        self._arrays = {k: v[order] for k, v in a.items()}
        self._loaded = key

    def validate_all(self):
        """Bounded-memory full validation, also used by the manifest builder."""
        valid = rows = 0
        for entry in self.shards:
            self._load(entry)
            rows += len(self._arrays["valid"])
            valid += int(self._arrays["valid"].sum())
        self._loaded, self._arrays = None, None
        return {"stored_rows": rows, "valid_rows": valid,
                "stream_positions": self.n_micro * self.meta["B"] * self.meta["S"]}

    def get(self, idx, x):
        if not 0 <= idx < self.n_micro:
            raise IndexError("KD draw outside frozen replay")
        if micro_sha(x.detach().cpu().numpy()) != bytes(self.sha[idx]):
            raise ValueError(f"KD cache replay mismatch at micro-batch {idx}")
        b, s = self.meta["B"], self.meta["S"]
        ids = np.zeros((b, s, self.k), np.int64)
        q = np.zeros((b, s, self.k), np.float32)
        tail = np.zeros((b, s), np.float32)
        valid = np.zeros((b, s), bool)
        pos = bisect.bisect_right(self.starts, idx) - 1
        if pos >= 0 and idx < self.shards[pos]["micro_hi"]:
            self._load(self.shards[pos])
            a = self._arrays
            lo, hi = np.searchsorted(a["micro"], [idx, idx + 1])
            take = slice(lo, hi)
            row, col = a["b"][take], a["s"][take]
            ids[row, col], q[row, col] = a["ids"][take], a["vals"][take]
            tail[row, col], valid[row, col] = a["tail"][take], a["valid"][take]
        return tuple(torch.from_numpy(v).to(x.device) for v in (ids, q, tail, valid))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--chunks", type=Path, nargs="+", required=True, help="complete .meta.json files")
    ap.add_argument("--teacher", type=Path, required=True, help="JSON pins, including engine and projection")
    ap.add_argument("--residuals", type=Path, required=True, help="JSON residual list")
    ap.add_argument("--student-vocab", type=int, required=True)
    ap.add_argument("--mass-floor", type=float, default=1e-3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError("immutable KD manifest already exists")
    rec = json.loads((args.record / "record_meta.json").read_text())
    def pin(path):
        return {"path": os.path.relpath(path.resolve(), args.out.parent.resolve()), "sha256": sha256_file(path)}
    entries = []
    for path in args.chunks:
        meta = json.loads(path.read_text())
        entries.append({"micro_lo": meta["micro_lo"], "micro_hi": meta["micro_hi"],
                        "meta": pin(path), "payload": pin(path.with_name(meta["chunk_id"] + ".npz"))})
    m = {"schema": SCHEMA, "label": "UNCLEAN", "evidence": "HOST", "role": "train",
         "residuals": json.loads(args.residuals.read_text()), "record_meta": rec,
         "B": rec["B"], "S": rec["S"], "n_micro": rec["n_micro"],
         "K": json.loads(args.chunks[0].read_text())["top_k"], "student_vocab": args.student_vocab,
         "mass_floor": args.mass_floor, "teacher": json.loads(args.teacher.read_text()),
         "record_meta_pin": pin(args.record / "record_meta.json"), "replay_sha": pin(args.record / "sha.npy"),
         "shards": sorted(entries, key=lambda e: e["micro_lo"])}
    # Validate a sibling candidate before exclusive publication; never overwrite an existing snapshot.
    tmp = args.out.with_suffix(args.out.suffix + ".validating")
    with tmp.open("x") as f:
        json.dump(m, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        cache = KDShardCache(tmp, rec["B"], rec["S"])
        stats = cache.validate_all()
        os.link(tmp, args.out)  # atomic no-clobber publication of the validated bytes
    finally:
        tmp.unlink()
    print(json.dumps({"label": "UNCLEAN", "evidence": "HOST", "sha256": sha256_file(args.out), **stats}))


if __name__ == "__main__":
    main()
