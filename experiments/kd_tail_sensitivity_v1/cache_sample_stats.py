"""T-73 (HOST): bounded deterministic sample + per-chunk statistics over the pinned LFM2.5
top32+tail KD cache chunks (attempt02). Read-only. No lockbox access.

Pins: every chunk npz is re-hashed and must match BOTH its own meta npz_sha256 and the
manifest (QUALIFIED_PARTIAL_000_003.json) payload pin; every meta file is re-hashed and
must match the manifest meta pin. On any mismatch the script preserves evidence (writes
what it did check), stops using that chunk, and names the failed prerequisite.

Outputs (private dir, passed via --out):
  cache_stats_T-73.json    per-chunk + aggregate statistics, pins, seed, row counts
  sampled_rows_T-73.json   10,000 stored rows (2,500 per chunk) with coordinates + per-row values
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED = 20261106
PER_CHUNK = 2500
QUANTILES = (1, 5, 25, 50, 75, 95, 99)
MASS_FLOOR = 0.001


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def quantiles(arr: np.ndarray) -> dict:
    qs = np.percentile(arr, list(QUANTILES))
    return {f"p{q}": float(v) for q, v in zip(QUANTILES, qs)} | {"min": float(arr.min()), "max": float(arr.max())}


def bucket_entropy(vals: np.ndarray, tail: np.ndarray) -> np.ndarray:
    """33-way bucket entropy (32 cached ids + tail bucket) of the cached target, nats, 0log0=0."""
    x = np.concatenate([vals.astype(np.float64), tail.astype(np.float64)[..., None]], axis=1)
    return -(x * np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), 0.0)).sum(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-root", type=Path,
                    default=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/"
                                 "lfm25_distillation_sco139_v1/attempt02"))
    ap.add_argument("--manifest", type=Path, default=None,
                    help="defaults to <cache-root>/QUALIFIED_PARTIAL_000_003.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = args.manifest or (args.cache_root / "QUALIFIED_PARTIAL_000_003.json")
    args.out.mkdir(parents=True, exist_ok=True)

    m = json.loads(manifest.read_text())
    # manifest paths were written with backslash separators; normalize for this filesystem
    for e in m["shards"]:
        for k in ("payload", "meta"):
            e[k]["path"] = e[k]["path"].replace("\\", "/")
    entries = {e["micro_lo"]: e for e in m["shards"]}
    rng = np.random.default_rng(SEED)
    chunks_out, sample_rows, failures = {}, [], []
    ok = True

    def resolve(rel: str) -> Path:
        # manifest paths are relative to the Windows production dir (cache8_v2/);
        # the import flattened chunks into cache_root. Try as-written, then stripped.
        cands = [args.cache_root / rel]
        if rel.startswith("cache8_v2/"):
            cands.append(args.cache_root / rel[len("cache8_v2/"):])
        for c in cands:
            if c.is_file():
                return c
        raise FileNotFoundError(rel)

    for entry in sorted(entries.values(), key=lambda e: e["micro_lo"]):
        meta_path = resolve(entry["meta"]["path"])
        npz_path = resolve(entry["payload"]["path"])
        checks = {"meta_resolved": str(meta_path), "npz_resolved": str(npz_path)}
        try:
            meta_sha = sha256_file(meta_path)
            checks["meta_sha256"] = meta_sha
            checks["meta_sha_match_manifest"] = meta_sha == entry["meta"]["sha256"]
            meta = json.loads(meta_path.read_text())
            npz_sha = sha256_file(npz_path)
            checks["npz_sha256"] = npz_sha
            checks["npz_sha_match_manifest"] = npz_sha == entry["payload"]["sha256"]
            checks["npz_sha_match_meta"] = npz_sha == meta.get("npz_sha256")
            if not (checks["meta_sha_match_manifest"] and checks["npz_sha_match_manifest"]
                    and checks["npz_sha_match_meta"]):
                raise ValueError("pin mismatch")
        except Exception as exc:  # preserve evidence, stop using this chunk
            failures.append({"micro_lo": entry["micro_lo"], "checks": checks, "error": str(exc)})
            ok = False
            continue

        with np.load(npz_path, allow_pickle=False, mmap_mode="r") as z:
            micro = np.asarray(z["micro"])
            b = np.asarray(z["b"])
            s = np.asarray(z["s"])
            ids = np.asarray(z["ids"])
            vals = np.asarray(z["vals"], dtype=np.float64)
            tail = np.asarray(z["tail"], dtype=np.float64)
            mass = np.asarray(z["mass"], dtype=np.float64)
        n = len(mass)
        if n != meta["rows"]:
            failures.append({"micro_lo": entry["micro_lo"], "checks": checks,
                             "error": f"row count {n} != meta rows {meta['rows']}"})
            ok = False
            continue

        closure = vals.sum(axis=1) + tail - 1.0
        m32 = vals.sum(axis=1)
        ent = bucket_entropy(vals, tail)
        valid = mass >= MASS_FLOOR
        cid = meta["chunk_id"]
        chunks_out[cid] = {
            "micro_range": [meta["micro_lo"], meta["micro_hi"]],
            "stored_rows": n,
            "pin_checks": checks,
            "closure_max_abs_all_rows": float(np.abs(closure).max()),
            "top32_mass": quantiles(m32),
            "tail_mass": quantiles(tail),
            "bucket_entropy_33way_nats": quantiles(ent),
            "projectable_mass": quantiles(mass) | {"valid_fraction": float(valid.mean()),
                                                    "valid_rows": int(valid.sum())},
            "tail_exactly_zero_rows": int((tail == 0.0).sum()),
        }
        idx = np.sort(rng.choice(n, PER_CHUNK, replace=False))
        for i in idx:
            sample_rows.append({
                "chunk": cid, "file_row": int(i),
                "micro": int(micro[i]), "b": int(b[i]), "s": int(s[i]),
                "ids": [int(v) for v in ids[i]],
                "top32_mass": float(m32[i]), "tail_mass": float(tail[i]),
                "projectable_mass": float(mass[i]),
                "bucket_entropy_nats": float(ent[i]),
                "valid": bool(valid[i]),
            })

    stats = {
        "task": "T-73", "evidence": "HOST", "label": "UNCLEAN",
        "cache_root": str(args.cache_root), "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "seed": SEED, "per_chunk_sample": PER_CHUNK, "stored_sample_rows": len(sample_rows),
        "mass_floor": MASS_FLOOR, "quantiles_percent": list(QUANTILES),
        "chunks": chunks_out, "failed_chunks": failures, "pins_ok": ok,
        "residuals": [
            "33-way bucket entropy excludes the within-tail conditional distribution (truncated by design)",
            "stats describe the cached target only; no teacher-quality or KD-quality claim",
        ],
    }
    (args.out / "cache_stats_T-73.json").write_text(json.dumps(stats, indent=2) + "\n")
    (args.out / "sampled_rows_T-73.json").write_text(json.dumps(
        {"seed": SEED, "rows": sample_rows}, indent=1) + "\n")
    print(json.dumps({"pins_ok": ok, "chunks": list(chunks_out), "stored_sample_rows": len(sample_rows),
                      "failed": failures}, indent=2))
    if not ok:
        print("PREREQUISITE FAILURE: pin/row-count check failed; affected chunks excluded from stats", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
