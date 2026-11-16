"""CPU-only top-k byte-prefix marginalization utilities.

This is an experimental alternative to build_records.span_rows, not a change to
that production rule. Callers decode each teacher top-k candidate to bytes and
encode those bytes with the selected student tokenizer to supply candidate
student-id paths. Probabilities remain unconditional teacher probabilities;
the returned transferred_mass therefore includes top-k truncation rather than
renormalizing it away.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence


@dataclass(frozen=True)
class PrefixTarget:
    ids: tuple[int, ...]
    probs: tuple[float, ...]
    transferred_mass: float
    listed_mass: float
    entropy_nats: float


def prefix_marginalize(
    candidate_paths: Sequence[Sequence[int]],
    probabilities: Sequence[float],
    observed_path: Sequence[int],
    offset: int,
) -> PrefixTarget:
    """Condition top-k teacher candidates on an observed student-token prefix.

    At ``offset`` in the actual teacher token's student-tokenization, aggregate
    probabilities of candidate paths sharing the already observed prefix by
    their next student ID. Paths that end at/before ``offset`` cannot supervise
    that next student token and are excluded. The returned distribution is
    normalized over compatible *listed* candidates; ``transferred_mass`` is the
    compatible unconditional probability mass (not an estimate of omitted
    teacher tail mass).

    Candidate paths must already reflect correct special-token and byte-decoding
    policy. This cannot recover teacher probability omitted from top-k, nor the
    teacher's true conditional distribution after consuming a student-only
    prefix; it is a top-k prefix approximation for measurement.
    """
    if len(candidate_paths) != len(probabilities):
        raise ValueError("candidate path/probability length mismatch")
    if offset < 0 or offset >= len(observed_path):
        raise ValueError("offset must select a student token in observed_path")
    if any(not math.isfinite(p) or p < 0 for p in probabilities):
        raise ValueError("probabilities must be finite and nonnegative")
    mass_by_id: dict[int, float] = {}
    for path, probability in zip(candidate_paths, probabilities):
        if len(path) > offset and tuple(path[:offset]) == tuple(observed_path[:offset]):
            sid = int(path[offset])
            mass_by_id[sid] = mass_by_id.get(sid, 0.0) + float(probability)

    transferred = math.fsum(mass_by_id.values())
    if transferred <= 0:
        return PrefixTarget((), (), 0.0, math.fsum(probabilities), 0.0)
    ordered = sorted(mass_by_id.items(), key=lambda item: (-item[1], item[0]))
    ids = tuple(sid for sid, _ in ordered)
    probs = tuple(mass / transferred for _, mass in ordered)
    entropy = -math.fsum(p * math.log(p) for p in probs if p > 0)
    return PrefixTarget(ids, probs, transferred, math.fsum(probabilities), entropy)
