#!/usr/bin/env python3
"""CPU-only Engram row occupancy, aliasing, sample-update proxy and row health.

All source data/checkpoints are read-only. No training, consoles, or GPU.
Training-sample projections are estimates, NOT a reconstruction of optimizer steps.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

from experiments.t64_quality.engram_v2 import (
    engram_v2_indices, hash_multipliers,
)

VOCAB_WITH_SENTINEL = 16385
PAD = 3
U32 = np.uint64(0xffffffff)
ORDER_ROWS = {2: 1179649, 3: 1966123}
HEADS = 4
BATCH_TOKENS = 16 * 256 * 32
STEPS = 21900


def load_sample(path: Path) -> list[np.ndarray]:
    raw = path.read_bytes()
    mv = memoryview(raw)
    docs = []
    offset = 0
    while offset < len(raw):
        (count,) = struct.unpack_from("<I", mv, offset)
        offset += 4
        assert count and offset + count * 2 <= len(raw)
        docs.append(np.frombuffer(mv[offset:offset + count * 2], dtype="<u2"))
        offset += count * 2
    assert offset == len(raw)
    return docs


def pack_documents(docs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Two PAD left-context symbols per document, no cross-document n-grams."""
    n = sum(len(d) for d in docs)
    sequence = np.full(n + 2 * len(docs), PAD, dtype=np.uint32)
    positions = np.empty(n, dtype=np.int64)
    s = 0
    t = 0
    for doc in docs:
        s += 2
        k = len(doc)
        sequence[s:s + k] = doc
        positions[t:t + k] = np.arange(s, s + k, dtype=np.int64)
        s += k
        t += k
    assert s == len(sequence) and t == n
    return sequence, positions


def context(sequence: np.ndarray, pos: np.ndarray, n: int) -> list[np.ndarray]:
    return [sequence[pos - n + 1 + j] for j in range(n)]


def hash_numpy(tokens: list[np.ndarray], order: int, head: int, seed: int,
               rows: int) -> np.ndarray:
    multipliers = hash_multipliers(order, head, seed)
    h = np.zeros(len(tokens[0]), dtype=np.uint64)
    for tok, m in zip(tokens, multipliers):
        h ^= (tok.astype(np.uint64) * np.uint64(m)) & U32
    h = (h ^ (h >> np.uint64(15))) & U32
    h = (h * np.uint64(multipliers[order])) & U32
    h ^= h >> np.uint64(13)
    return (h % np.uint64(rows)).astype(np.uint32)


def unique_ngram_keys(tokens: list[np.ndarray]) -> np.ndarray:
    k = np.zeros(len(tokens[0]), dtype=np.uint64)
    for t in tokens:
        k = k * np.uint64(VOCAB_WITH_SENTINEL) + t.astype(np.uint64)
    return np.unique(k)


def unpack_ngram_keys(keys: np.ndarray, order: int) -> list[np.ndarray]:
    q = keys.copy()
    out = [None] * order
    for i in range(order - 1, -1, -1):
        out[i] = (q % np.uint64(VOCAB_WITH_SENTINEL)).astype(np.uint32)
        q //= np.uint64(VOCAB_WITH_SENTINEL)
    return out


def gini_counts(counts: np.ndarray) -> float:
    n = len(counts)
    total = int(counts.sum())
    if not total:
        return float("nan")
    s = np.sort(counts).astype(np.float64)
    return float(2.0 * (np.arange(1, n + 1, dtype=np.float64) @ s) / (n * total) - (n + 1) / n)


def histogram(counts: np.ndarray) -> dict:
    return {
        "0": int(np.count_nonzero(counts == 0)),
        "1": int(np.count_nonzero(counts == 1)),
        "2-3": int(np.count_nonzero((counts >= 2) & (counts <= 3))),
        "4-15": int(np.count_nonzero((counts >= 4) & (counts <= 15))),
        "16-63": int(np.count_nonzero((counts >= 16) & (counts <= 63))),
        "64-255": int(np.count_nonzero((counts >= 64) & (counts <= 255))),
        "256+": int(np.count_nonzero(counts >= 256)),
    }


def row_health(tensor: torch.Tensor, counts: np.ndarray, steps: int, sample_tokens: int) -> dict:
    norms = np.empty(len(counts), dtype=np.float32)
    weights = tensor.detach().numpy()
    for start in range(0, len(counts), 131072):
        w = weights[start:start + 131072]
        norms[start:start + len(w)] = np.sqrt(np.sum(w * w, axis=1))
    assert np.isfinite(norms).all()
    mask = counts > 0
    bins = {}
    for label, test in (
        ("0_sample_hits", counts == 0),
        ("1", counts == 1),
        ("2-3", (counts >= 2) & (counts <= 3)),
        ("4-15", (counts >= 4) & (counts <= 15)),
        ("16-63", (counts >= 16) & (counts <= 63)),
        ("64+", counts >= 64),
    ):
        x = norms[test]
        bins[label] = dict(n=int(len(x)), mean_norm=float(x.mean()) if len(x) else None,
                           median_norm=float(np.median(x)) if len(x) else None)
    p = counts[mask].astype(np.float64) / sample_tokens
    # Approximation: randomized sampling of 131072 tokens/update from the sample distribution;
    # the actual replay sampler is correlated and the sample misses many rare keys.
    expected_steps = steps * (-np.expm1(-BATCH_TOKENS * p))
    return {
        "norm_mean": float(norms.mean()),
        "norm_median": float(np.median(norms)),
        "norm_p05": float(np.percentile(norms, 5)),
        "norm_p95": float(np.percentile(norms, 95)),
        "norm_ratio_to_init_mean": float(norms.mean() / (0.02 * math.sqrt(64))),
        "corr_log1p_sample_row_hits_norm": float(np.corrcoef(np.log1p(counts), norms)[0, 1]),
        "bin_norms": bins,
        "sample_hit_rows_expected_updates_if_iid": {
            "p10": float(np.percentile(expected_steps, 10)),
            "median": float(np.median(expected_steps)),
            "p90": float(np.percentile(expected_steps, 90)),
            "max": float(expected_steps.max()),
            "unobserved_rows": int((~mask).sum()),
            "unobserved_rows_update_count": "UNKNOWN, not zero",
            "assumptions": "IID model of 16*256*32 positions per optimizer update, distribution estimated from 4096 uniformly sampled TRAIN documents; does not reconstruct replay.",
        },
    }


def hash_parity_check(docs: list[np.ndarray]) -> None:
    x = np.asarray(docs[0][:96], dtype=np.int64)
    assert len(x) > 3
    tor = engram_v2_indices(torch.tensor(x[None, :], dtype=torch.long),
                            (2, 3), HEADS, [ORDER_ROWS[2], ORDER_ROWS[3]],
                            16384, left_ctx=torch.full((1, 2), PAD, dtype=torch.long))
    seq, pos = pack_documents([x.astype(np.uint32)])
    for oi, n in enumerate((2, 3)):
        t = context(seq, pos, n)
        for head in range(HEADS):
            got = hash_numpy(t, n, head, 0, ORDER_ROWS[n])
            want = tor[oi][head].numpy()[0]
            assert np.array_equal(got, want), (n, head, got[:8], want[:8])
    print("NumPy hash matches production PyTorch: 8/8 order/head cases", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("prepared", "train-sample", "checkpoint", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    prep = json.loads(a.prepared.read_text())
    datasets = {
        "train_4096_docs": load_sample(a.train_sample),
        "heldout200": [np.asarray(r["ids"], dtype=np.uint32) for r in prep["heldout200"]],
        "dclm_dev_240": [np.asarray(r["ids"], dtype=np.uint32) for r in prep["dclm_dev_rows"]],
    }
    hash_parity_check(datasets["train_4096_docs"])
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    assert ck["step"] == STEPS and ck["tokens_seen"] == 2870476800
    result = dict(schema="engram-redteam-row-v1", checkpoint_step=ck["step"],
                  checkpoint_tokens=ck["tokens_seen"], global_batch_tokens=BATCH_TOKENS,
                  checkpoint_has_optimizer=False, source_sample_documents=4096,
                  datasets={}, tables=[])
    source_counts = {}
    for name, docs in datasets.items():
        t1 = time.monotonic()
        sequence, pos = pack_documents(docs)
        npos = len(pos)
        print(f"{name}: {len(docs)} docs {npos:,} token-positions", flush=True)
        out = dict(documents=len(docs), token_positions=npos, orders={})
        for n in (2, 3):
            toks = context(sequence, pos, n)
            unique = unique_ngram_keys(toks)
            distinct = unpack_ngram_keys(unique, n)
            per_head = []
            tuples = []
            for head in range(HEADS):
                ix = hash_numpy(toks, n, head, 0, ORDER_ROWS[n])
                ux = hash_numpy(distinct, n, head, 0, ORDER_ROWS[n])
                counts = np.bincount(ix, minlength=ORDER_ROWS[n])
                types_per_slot = np.bincount(ux, minlength=ORDER_ROWS[n])
                ever = int(np.count_nonzero(counts))
                h = dict(rows=ORDER_ROWS[n], hits=npos, occupied=ever,
                         occupied_fraction=ever / ORDER_ROWS[n],
                         sampled_hit_histogram=histogram(counts),
                         gini_including_unhit=gini_counts(counts),
                         avg_hits_per_occupied_row=npos / max(ever, 1),
                         unique_ngram_types=int(len(unique)),
                         distinct_rows_for_unique_types=int(np.count_nonzero(types_per_slot)),
                         distinct_type_alias_fraction=float(1 - np.count_nonzero(types_per_slot) / len(unique)),
                         token_hit_alias_fraction=float((types_per_slot[ix] > 1).mean()))
                per_head.append(h)
                tuples.append(ux)
                if name == "train_4096_docs":
                    source_counts[(n, head)] = counts
                print(f"  n={n} h={head}: occ={h['occupied_fraction']:.5f} gini={h['gini_including_unhit']:.4f} "
                      f"type-alias={h['distinct_type_alias_fraction']:.4f} event-alias={h['token_hit_alias_fraction']:.4f}", flush=True)
            matrix = np.ascontiguousarray(np.stack(tuples, axis=1))
            combined = matrix.view(np.dtype((np.void, matrix.dtype.itemsize * HEADS))).ravel()
            joint_unique = int(len(np.unique(combined)))
            out["orders"][str(n)] = dict(unique_types=int(len(unique)), heads=per_head,
                                         all_head_tuple_alias_fraction=float(1 - joint_unique / len(unique)))
            print(f"  n={n}: 4-head-composite alias={1 - joint_unique / len(unique):.8f}", flush=True)
        out["elapsed_seconds"] = round(time.monotonic() - t1, 3)
        result["datasets"][name] = out
        del sequence, pos
    state = ck["model_state_dict"]
    for oi, n in enumerate((2, 3)):
        for head in range(HEADS):
            i = oi * HEADS + head
            counts = source_counts[(n, head)]
            h = row_health(state[f"engram.tables.{i}"], counts, STEPS, result["datasets"]["train_4096_docs"]["token_positions"])
            row = dict(order=n, head=head, **h)
            result["tables"].append(row)
            print(f"health n={n} h={head}: norm={h['norm_mean']:.4f} "
                  f"init×={h['norm_ratio_to_init_mean']:.2f} corr={h['corr_log1p_sample_row_hits_norm']:+.4f} "
                  f"updates-proxy-med={h['sample_hit_rows_expected_updates_if_iid']['median']:.0f}", flush=True)
    for k in ("engram.k_proj.weight", "engram.v_proj.weight", "engram.h_norm.weight",
              "engram.k_norm.weight"):
        if k in state:
            w = state[k]
            result[k] = dict(shape=list(w.shape), l2=float(torch.linalg.vector_norm(w).item()),
                             rms=float(w.float().square().mean().sqrt().item()))
    result["runtime_seconds"] = round(time.monotonic() - t0, 3)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"RESULT {a.output}: {result['runtime_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
