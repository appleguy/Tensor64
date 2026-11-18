"""Compare blinded D640 general-task correctness without trading losses for wins."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from .eval_tinystories_continuation import PARENT

FAMILIES = ("extraction", "following_constraints", "grounded_qa",
            "quantitative", "rewrite", "structured_output")
N_PER_FAMILY = 20
ARMS = ("parent", "control", "story")
TAIL = 0.025  # Bonferroni: two one-sided comparisons within one training seed.
MARGIN = 0.05  # Proposed maximum risk among anchor-correct responses.


def read_pinned(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    def unique_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"duplicate JSON key in {path.name}")
        return result

    return json.loads(data, object_pairs_hook=unique_pairs)


def exact_upper(lost, eligible):
    """Clopper-Pearson upper bound on a binomial rate; no support means unknown."""
    if not 0 <= lost <= eligible:
        raise ValueError("invalid paired counts")
    if not eligible:
        return None
    if lost == eligible:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(55):
        p = (lo + hi) / 2
        if sum(comb(eligible, k) * p**k * (1-p)**(eligible-k) for k in range(lost+1)) > TAIL:
            lo = p
        else:
            hi = p
    return hi


def compare(triples, anchor):
    losses = sum(x[anchor] and not x["story"] for x in triples)
    gains = sum(not x[anchor] and x["story"] for x in triples)
    support = sum(x[anchor] for x in triples)
    upper = exact_upper(losses, support)
    families = {}
    for family in FAMILIES:
        group = [x for x in triples if x["family"] == family]
        families[family] = {
            "anchor_correct": sum(x[anchor] for x in group),
            "story_correct": sum(x["story"] for x in group),
            "lost_anchor_correct": sum(x[anchor] and not x["story"] for x in group),
            "gained_anchor_incorrect": sum(not x[anchor] and x["story"] for x in group),
        }
    return {"lost_anchor_correct": losses, "gained_anchor_incorrect": gains,
            "anchor_correct": support, "upper_97_5_loss_fraction": upper,
            "within_proposed_margin": upper is not None and upper <= MARGIN,
            "families_descriptive_only": families}


def audit(frozen, ratings, frozen_pin):
    if ratings["assignment_sha256"] != frozen_pin:
        raise ValueError("ratings do not bind to frozen assignments")
    if type(frozen["training_seed"]) is not int or frozen["training_seed"] < 0:
        raise ValueError("expected a single declared training seed")
    if set(frozen["checkpoint_sha256"]) != set(ARMS) or len(set(frozen["checkpoint_sha256"].values())) != 3:
        raise ValueError("expected three distinct checkpoint pins")
    if frozen["checkpoint_sha256"]["parent"] != PARENT:
        raise ValueError("wrong CE incumbent")
    pins = [frozen["panel_sha256"], frozen["sampler_receipt_sha256"], *frozen["checkpoint_sha256"].values()]
    if any(type(h) is not str or len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in pins):
        raise ValueError("missing or malformed digest metadata")
    by_id = ratings["ratings"]
    triples, counts, seen = [], Counter(), set()
    for row in frozen["items"]:
        rid, family, order = row["id"], row["family"], row["order"]
        if not isinstance(rid, str) or not rid or rid in seen or family not in FAMILIES or sorted(order) != sorted(ARMS):
            raise ValueError("invalid item, family, or blind assignment")
        values = by_id.get(rid)
        if not isinstance(values, dict) or values.keys() != {"A", "B", "C"} or any(
                type(v) is not bool for v in values.values()):
            raise ValueError("expected complete independent yes/no ratings by slot")
        triples.append(dict(zip(order, (values[k] for k in "ABC")), family=family))
        counts[family] += 1
        seen.add(rid)
    if set(by_id) != seen or counts != {f: N_PER_FAMILY for f in FAMILIES}:
        raise ValueError("missing, extra, or unbalanced retention items")
    results = {arm: compare(triples, arm) for arm in ("parent", "control")}
    return {"items": len(triples), "declared_training_seed": frozen["training_seed"], "comparisons": results,
            "proposed_conditional_loss_margin": MARGIN,
            "passes_proposed_aggregate_margin": all(r["within_proposed_margin"] for r in results.values()),
            "scope": ("One training seed; prespecified general-task panel only. Exact binomial bounds "
                      "assume independent items; no family-wide guarantee or cross-seed pooling."),
            "source_disjointness_or_independence_verified": False,
            "model_provenance_or_promotion_verified": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assignments", "ratings"):
        p.add_argument(name, type=Path)
        p.add_argument(f"{name}_sha256")
    a = p.parse_args()
    report = audit(read_pinned(a.assignments, a.assignments_sha256),
                   read_pinned(a.ratings, a.ratings_sha256), a.assignments_sha256)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
