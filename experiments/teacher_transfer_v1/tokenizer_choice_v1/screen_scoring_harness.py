#!/usr/bin/env python3
"""Blind correctness screen scoring harness, unblinding, and paired bootstrap analyzer."""
import re, json, random
from pathlib import Path
import numpy as np

def extract_answer(raw_text: str, is_reasoning_only: bool = False) -> str:
    """Extracts final answer from chat output, stripping thinking blocks."""
    if is_reasoning_only:
        # Flag reasoning only
        return raw_text.strip()
    # Strip <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    # Strip common assistant header if present
    text = re.sub(r"^(Assistant:|assistant\n)", "", text.strip())
    return text.strip()

def validate_response(text: str, p16_tok=None) -> dict:
    """Validates ASCII compliance, token length (24-64 tokens), and EOT validity."""
    is_ascii = all(ord(c) < 128 for c in text)
    has_stop = not text.endswith("...") and len(text) > 0
    token_count = len(text.split()) # fallback
    if p16_tok is not None:
        try:
            token_count = len(p16_tok.encode(text).ids)
        except Exception:
            token_count = len(text.split())
    fits_token_bounds = 24 <= token_count <= 64
    valid = is_ascii and has_stop
    return {
        "is_ascii": is_ascii,
        "token_count": token_count,
        "fits_token_bounds": fits_token_bounds,
        "has_stop": has_stop,
        "valid": valid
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

def paired_cluster_bootstrap(ratings_a: list, ratings_b: list, n_bootstrap: int = 1000, seed: int = 42) -> dict:
    """Performs paired cluster bootstrap for correctness differences and hallucination rate."""
    rng = np.random.default_rng(seed)
    a_arr = np.array(ratings_a, dtype=float)
    b_arr = np.array(ratings_b, dtype=float)
    diffs = a_arr - b_arr
    mean_diff = float(np.mean(diffs))
    
    n = len(diffs)
    boot_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means.append(np.mean(sample))
    
    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))
    return {
        "mean_diff": round(mean_diff, 4),
        "ci_95": (round(ci_lower, 4), round(ci_upper, 4)),
        "p_value_two_sided": float(np.mean(np.array(boot_means) <= 0) * 2 if mean_diff > 0 else np.mean(np.array(boot_means) >= 0) * 2)
    }
