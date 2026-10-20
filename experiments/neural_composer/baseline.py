"""Deterministic, instrument-independent second-order Markov baseline."""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import math
import random
from pathlib import Path
from .score import validate

SCHEMA = "t64composer-markov2-v1"


def _key(v, x, y):
    return f"{v}:{x}:{y}"


def fit(songs):
    pairs, one, counts = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    n = 0
    for rows in songs:
        validate(rows)
        for v in range(4):
            for t in range(2, len(rows)):
                a, b, c = rows[t - 2][v], rows[t - 1][v], rows[t][v]
                pairs[_key(v, a, b)][c] += 1
                one[f"{v}:{b}"][c] += 1
                counts[str(v)][c] += 1
                n += 1
    if not n:
        raise ValueError("need at least one three-step training song")
    return {"schema": SCHEMA, "observations": n,
            "pairs": {k: dict(v) for k, v in sorted(pairs.items())},
            "one": {k: dict(v) for k, v in sorted(one.items())},
            "counts": {k: dict(v) for k, v in sorted(counts.items())}}


def _distribution(model, v, a, b):
    for bank, key in (("pairs", _key(v, a, b)), ("one", f"{v}:{b}"), ("counts", str(v))):
        weights = model[bank].get(key)
        if weights:
            return {int(n): int(c) for n, c in weights.items()}
    return {0: 1}


def sample(model, context, steps: int, seed: int = 1996):
    if model.get("schema") != SCHEMA:
        raise ValueError("unknown baseline format")
    validate(context)
    if not 0 < steps <= 24000:
        raise ValueError("invalid requested continuation")
    rng = random.Random(seed)
    result = [tuple(r) for r in context[-2:]]
    while len(result) < steps + min(len(context), 2):
        a, b = result[-2:] if len(result) > 1 else (result[-1], result[-1])
        row = []
        for v in range(4):
            dist = _distribution(model, v, a[v], b[v])
            notes = sorted(dist)
            row.append(rng.choices(notes, weights=[dist[k] for k in notes], k=1)[0])
        result.append(tuple(row))
    return result[-steps:]


def score(model, rows):
    validate(rows)
    nll, correct, n = 0.0, 0, 0
    for t in range(2, len(rows)):
        for v in range(4):
            dist = _distribution(model, v, rows[t - 2][v], rows[t - 1][v])
            target = rows[t][v]
            # Additive smoothing over the fixed 128-symbol voice vocabulary.
            p = (dist.get(target, 0) + 0.1) / (sum(dist.values()) + 12.8)
            nll -= math.log(p)
            correct += target == max(sorted(dist), key=lambda k: dist[k])
            n += 1
    return {"tokens": n, "nll_nats": nll / n, "perplexity": math.exp(nll / n),
            "top1_accuracy": correct / n} if n else {"tokens": 0}


def save(path, model):
    Path(path).write_text(json.dumps(model, sort_keys=True) + "\n")


def load(path):
    m = json.loads(Path(path).read_text())
    if m.get("schema") != SCHEMA:
        raise ValueError("not a Markov2 baseline")
    return m
