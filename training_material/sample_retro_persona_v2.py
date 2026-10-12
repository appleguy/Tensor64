#!/usr/bin/env python3
"""Deterministic retro-persona sampling v2; does not alter legacy generator.

The original sample_retro_pairs() creates random paraphrases before seeding
global random, making the persona training data depend on prior process state.
This v2 is opt-in and NEVER silently replaces historical train_persona.bin.
Data source rights and factual review still gate training admission.
"""
from __future__ import annotations
import hashlib, random
from typing import Iterator, Tuple

from training_material.synthesize_retro_persona import ALL_CATEGORIES

PREFIXES=("", "Hello! ", "Hi assistant, ", "Quick question: ", "Can you help me? ")
SUFFIXES=("", " Thanks!", " Thank you in advance.", " Any advice?")

def sample_retro_pairs_v2(
    target_count: int = 10000, *, seed: int = 1996, variation_count: int = 4
) -> Iterator[Tuple[str,str,str]]:
    if target_count < 0 or target_count > 2_000_000:
        raise ValueError("invalid target_count")
    if not 0 <= variation_count <= 32:
        raise ValueError("invalid variation_count")
    rng=random.Random(seed)
    pool=[]
    for domain,pairs in ALL_CATEGORIES:
        for q,a in pairs:
            pool.append((domain,q,a))
            for _ in range(variation_count):
                prompt=f"{rng.choice(PREFIXES)}{q}{rng.choice(SUFFIXES)}".strip()
                pool.append((domain,prompt,a))
    if not pool:
        raise ValueError("empty source pool")
    for _ in range(target_count):
        yield rng.choice(pool)

def fingerprint_records(n: int = 256, seed: int = 1996)->str:
    h=hashlib.sha256()
    for domain,question,answer in sample_retro_pairs_v2(n,seed=seed):
        for field in (domain,question,answer):
            encoded=field.encode("utf-8")
            h.update(len(encoded).to_bytes(8,"little"))
            h.update(encoded)
    return h.hexdigest()
