"""Experimental scalar GQA attention; host comparison, not an ABI oracle."""
import math


def attention(q, k, v, query_positions, key_positions):
    """Inputs are [head][position][channel]; KV heads repeat consecutively."""
    h, hk = len(q), len(k)
    if not h or not hk or h % hk or len(v) != hk:
        raise ValueError("invalid head counts")
    nq, nk = len(query_positions), len(key_positions)
    if not nq or not nk or any(a >= b for a, b in zip(key_positions, key_positions[1:])):
        raise ValueError("invalid positions")
    d = len(q[0][0]) if q[0] else 0
    if not d or any(len(head) != nq or any(len(row) != d for row in head) for head in q):
        raise ValueError("invalid queries")
    if any(len(head) != nk or any(len(row) != d for row in head) for bank in (k, v) for head in bank):
        raise ValueError("invalid keys or values")
    if any(not math.isfinite(x) for bank in (q, k, v) for head in bank for row in head for x in row):
        raise ValueError("nonfinite input")
    result = []
    for hi, head in enumerate(q):
        ki = hi // (h // hk)
        rows = []
        for qi, query in enumerate(head):
            indices = [j for j, pos in enumerate(key_positions) if pos <= query_positions[qi]]
            if not indices:
                raise ValueError("query has no visible key")
            scores = [sum(a * b for a, b in zip(query, k[ki][j])) / math.sqrt(d) for j in indices]
            if any(not math.isfinite(s) for s in scores):
                raise ValueError("nonfinite attention score")
            weights = [math.exp(s - max(scores)) for s in scores]
            denom = sum(weights)
            output = [sum(w * v[ki][j][c] for w, j in zip(weights, indices)) / denom for c in range(d)]
            if any(not math.isfinite(x) for x in output):
                raise ValueError("nonfinite attention output")
            rows.append(output)
        result.append(rows)
    return result
