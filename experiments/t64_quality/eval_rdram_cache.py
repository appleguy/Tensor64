#!/usr/bin/env python3
"""Evaluate RDRAM row cache policies (LRU, Frequency, Hybrid) for Engram v2 tables.

Evaluates cache hit rates on held-out text stream (Wikitext-103) under
RDRAM memory budgets <= 256 KiB.
"""

from __future__ import annotations

import collections
import json
import time
from pathlib import Path
import numpy as np

# Table parameters for Engram v2 (L110)
NUM_ROWS_PER_TABLE = 131072  # 2^17
NUM_HEADS = 4
ORDERS = [2, 3]
ROW_BYTES = 66  # 64 INT8 + 2 FP16 scale

# RDRAM cache budgets
CACHE_BUDGETS = {
    "64KB": 64 * 1024 // ROW_BYTES,    # 993 rows
    "128KB": 128 * 1024 // ROW_BYTES,  # 1985 rows
    "192KB": 192 * 1024 // ROW_BYTES,  # 2978 rows
    "256KB": 256 * 1024 // ROW_BYTES,  # 3971 rows
}

def engram_hash(tokens: list[int] | tuple[int, ...], order: int, head_idx: int, num_rows: int) -> int:
    ngram = tokens[-order:]
    h = 0x811C9DC5
    for tok in ngram:
        b0 = tok & 0xFF
        b1 = (tok >> 8) & 0xFF
        h = ((h ^ b0) * 0x01000193) & 0xFFFFFFFF
        h = ((h ^ b1) * 0x01000193) & 0xFFFFFFFF
    h = (h ^ (head_idx * 0x9E3779B9 & 0xFFFFFFFF)) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return h % num_rows

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = collections.OrderedDict()

    def get(self, key) -> bool:
        if key in self.cache:
            self.cache.move_to_end(key)
            return True
        return False

    def put(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[key] = True

def simulate_cache(token_ids: np.ndarray, num_tokens: int = 50000):
    print(f"Simulating cache on {num_tokens} tokens ({num_tokens * 8} total row lookups)...")
    
    # 1. First pass: count frequencies of all lookups
    freq = collections.Counter()
    t0 = time.time()
    
    # Pre-generate lookup keys for fast simulation
    all_keys = []
    for i in range(2, num_tokens):
        ctx = (int(token_ids[i-2]), int(token_ids[i-1]), int(token_ids[i]))
        token_keys = []
        for order in ORDERS:
            for head in range(NUM_HEADS):
                r = engram_hash(ctx, order, head, NUM_ROWS_PER_TABLE)
                key = (order, head, r)
                token_keys.append(key)
                freq[key] += 1
        all_keys.append(token_keys)
        
    print(f"Generated lookups in {time.time()-t0:.2f}s. Unique rows accessed: {len(freq)}")
    
    results = {}
    
    # Evaluate LRU for each budget
    for name, cap in CACHE_BUDGETS.items():
        lru = LRUCache(cap)
        hits = 0
        total = 0
        token_full_hits = 0
        token_half_hits = 0
        hits_per_token_sum = 0
        
        for token_keys in all_keys:
            tok_hits = 0
            for k in token_keys:
                if lru.get(k):
                    hits += 1
                    tok_hits += 1
                else:
                    lru.put(k)
                total += 1
            if tok_hits == 8:
                token_full_hits += 1
            if tok_hits >= 4:
                token_half_hits += 1
            hits_per_token_sum += tok_hits
            
        row_hit_rate = hits / total
        num_toks = len(all_keys)
        avg_hits_per_tok = hits_per_token_sum / num_toks
        results[f"LRU_{name}"] = {
            "capacity_rows": cap,
            "budget_bytes": cap * ROW_BYTES,
            "row_hit_rate": row_hit_rate,
            "avg_hits_per_token": avg_hits_per_tok,
            "all_8_hit_rate": token_full_hits / num_toks,
            "ge_4_hit_rate": token_half_hits / num_toks,
            "bandwidth_saved_bytes_per_token": avg_hits_per_tok * ROW_BYTES,
            "pi_latency_saved_us": avg_hits_per_tok * (36.8 / 8.0)
        }
        print(f"LRU {name:6s} ({cap:4d} rows): Hit Rate = {row_hit_rate*100:.2f}%, Avg Hits/Tok = {avg_hits_per_tok:.2f}/8, Latency Saved = {avg_hits_per_tok*(36.8/8.0):.2f} us")

    # Evaluate Static Frequency (Top-K) Cache
    top_rows_all = [k for k, _ in freq.most_common()]
    for name, cap in CACHE_BUDGETS.items():
        top_set = set(top_rows_all[:cap])
        hits = 0
        total = 0
        token_full_hits = 0
        token_half_hits = 0
        hits_per_token_sum = 0
        
        for token_keys in all_keys:
            tok_hits = sum(1 for k in token_keys if k in top_set)
            hits += tok_hits
            total += len(token_keys)
            if tok_hits == 8:
                token_full_hits += 1
            if tok_hits >= 4:
                token_half_hits += 1
            hits_per_token_sum += tok_hits
            
        row_hit_rate = hits / total
        num_toks = len(all_keys)
        avg_hits_per_tok = hits_per_token_sum / num_toks
        results[f"StaticTopK_{name}"] = {
            "capacity_rows": cap,
            "budget_bytes": cap * ROW_BYTES,
            "row_hit_rate": row_hit_rate,
            "avg_hits_per_token": avg_hits_per_tok,
            "all_8_hit_rate": token_full_hits / num_toks,
            "ge_4_hit_rate": token_half_hits / num_toks,
            "bandwidth_saved_bytes_per_token": avg_hits_per_tok * ROW_BYTES,
            "pi_latency_saved_us": avg_hits_per_tok * (36.8 / 8.0)
        }
        print(f"Static {name:6s} ({cap:4d} rows): Hit Rate = {row_hit_rate*100:.2f}%, Avg Hits/Tok = {avg_hits_per_tok:.2f}/8, Latency Saved = {avg_hits_per_tok*(36.8/8.0):.2f} us")

    # Evaluate Hybrid: Half Static Top-K + Half LRU
    for name, cap in [("128KB", CACHE_BUDGETS["128KB"]), ("256KB", CACHE_BUDGETS["256KB"])]:
        half_cap = cap // 2
        static_set = set(top_rows_all[:half_cap])
        lru = LRUCache(cap - half_cap)
        hits = 0
        total = 0
        hits_per_token_sum = 0
        
        for token_keys in all_keys:
            tok_hits = 0
            for k in token_keys:
                if k in static_set:
                    hits += 1
                    tok_hits += 1
                elif lru.get(k):
                    hits += 1
                    tok_hits += 1
                else:
                    lru.put(k)
                total += 1
            hits_per_token_sum += tok_hits
            
        row_hit_rate = hits / total
        num_toks = len(all_keys)
        avg_hits_per_tok = hits_per_token_sum / num_toks
        results[f"Hybrid_{name}"] = {
            "capacity_rows": cap,
            "static_rows": half_cap,
            "lru_rows": cap - half_cap,
            "row_hit_rate": row_hit_rate,
            "avg_hits_per_token": avg_hits_per_tok,
            "pi_latency_saved_us": avg_hits_per_tok * (36.8 / 8.0)
        }
        print(f"Hybrid {name:6s} (Static {half_cap} + LRU {cap - half_cap}): Hit Rate = {row_hit_rate*100:.2f}%, Latency Saved = {avg_hits_per_tok*(36.8/8.0):.2f} us")

    return results

if __name__ == "__main__":
    ids_path = Path("data/miniature/data/wikitext103-test-8192.ids.npy")
    token_ids = np.load(ids_path)
    res = simulate_cache(token_ids, num_tokens=100000)
    out_path = Path("docs/research_notes/2026-10-14_rdram_cache_eval_results.json")
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved results to {out_path}")
