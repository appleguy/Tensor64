#!/usr/bin/env python3
"""Blind correctness screen scoring harness, unblinding, and paired bootstrap analyzer."""
import re, json, random
from pathlib import Path
import numpy as np

def extract_answer(raw_text: str, is_reasoning_only: bool = False) -> str:
    """Final answer only: think blocks (closed, or unclosed to end of text) are always removed.

    A response that is only thinking yields "". is_reasoning_only is kept for callers and no
    longer returns the private thought.
    """
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    text = re.sub(r"<think>.*\Z", "", text, flags=re.DOTALL)
    text = re.sub(r"^(Assistant:|assistant\n)", "", text.strip())
    return text.strip()

MAX_TOKENS = 64
TARGET_MIN_TOKENS = 24  # D11: a conversational target, not a failure bound

def validate_response(text: str, p16_tok=None, finished_eot: bool = False) -> dict:
    """ASCII, native EOT receipt and P16 token bound (<=64). Fails closed.

    finished_eot must come from the generator's native finish reason (EOT/stop), not text shape.
    Without a tokenizer the count is unverified and the response is not valid. Tokenizer errors
    propagate; there is no word-count fallback. Under 24 tokens is reported (below_target), not failed.
    """
    is_ascii = all(ord(c) < 128 for c in text)
    token_count = None if p16_tok is None else len(p16_tok.encode(text).ids)
    counted = token_count is not None
    fits_max = counted and token_count <= MAX_TOKENS
    valid = bool(is_ascii and finished_eot and len(text) > 0 and fits_max)
    return {
        "is_ascii": is_ascii,
        "token_count": token_count,
        "count_verified": counted,
        "fits_token_bounds": bool(fits_max and token_count >= TARGET_MIN_TOKENS),
        "below_target": bool(counted and token_count < TARGET_MIN_TOKENS),
        "has_stop": bool(finished_eot),
        "valid": valid,
    }

def create_blind_bundle(records: list, seed: int = 20261111) -> tuple:
    """Strips teacher identity, shuffles order with recorded seed, returns blind bundle + unblinding key."""
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    blind_bundle = []
    unblinding_key = {}
    for idx, r in enumerate(shuffled):
        blind_id = f"blind_{idx+1:04d}"
        teacher_id = r.get("teacher_id", "unknown")
        unblinding_key[blind_id] = {
            "teacher_id": teacher_id,
            "prompt_id": r.get("prompt_id"),
            "cluster_id": r.get("cluster_id")
        }
        blind_record = dict(r)
        blind_record["blind_id"] = blind_id
        blind_record.pop("teacher_id", None)
        blind_bundle.append(blind_record)
    return blind_bundle, unblinding_key

def paired_cluster_bootstrap(ratings_a: dict, ratings_b: dict, clusters: dict,
                             n_bootstrap: int = 2000, seed: int = 42) -> dict:
    """Paired source-cluster bootstrap of mean(a - b).

    ratings_a/ratings_b map prompt_id -> rating; clusters maps prompt_id -> cluster id. The key sets
    must be identical (no silent broadcast or truncation). Whole clusters are resampled with
    replacement; p is the two-sided bootstrap-sign p (<= 1.0).
    """
    ids = sorted(ratings_a)
    if set(ids) != set(ratings_b):
        raise ValueError("ratings_a and ratings_b must cover identical prompt ids")
    if not ids:
        raise ValueError("no pairs")
    missing = [i for i in ids if i not in clusters]
    if missing:
        raise ValueError(f"no cluster for prompt ids: {missing[:3]}")
    by_cluster = {}
    for i in ids:
        by_cluster.setdefault(clusters[i], []).append(float(ratings_a[i]) - float(ratings_b[i]))
    sums = np.array([sum(v) for v in by_cluster.values()])
    cnts = np.array([len(v) for v in by_cluster.values()], dtype=float)
    g = len(sums)
    mean_diff = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_bootstrap, g))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
    return {
        "mean_diff": round(mean_diff, 4),
        "ci_95": (round(float(lo), 4), round(float(hi), 4)),
        "p_value_two_sided": p,
        "n_pairs": len(ids),
        "n_clusters": g,
    }
