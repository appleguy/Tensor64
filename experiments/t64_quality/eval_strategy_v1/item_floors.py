"""Item-count noise floors for public multiple-choice / minimal-pair evals (ANALYTIC).

For a paired comparison of two models on the same n items, the difference in accuracy has
variance about p_d / n, where p_d is the share of items on which the two models disagree
(McNemar). The minimum detectable difference (two-sided alpha 0.05, power 0.80) is
(z_{1-alpha/2} + z_{power}) * sqrt(p_d / n). This is a floor from item sampling only: seed
noise and clustering (BLiMP paradigms share templates) come on top, so every number is a lower bound.
Sizes marked `pinned` were read from the pinned item sets (`eval_instrument_v1/public_sets_manifest_v1.json`, built
2026-10-25: each is one raw file at a hub revision whose sha256 equals the hub LFS id); MMLU, WinoGrande and BoolQ
stay recalled, UNVERIFIED until they are pinned.
"""
import json
import math
import sys

Z_ALPHA = 1.959963984540054  # two-sided 0.05
Z_POWER = 0.8416212335729143  # power 0.80

# name: (items, chance accuracy, size status)
EVALS = {
    "BLiMP (67 paradigms x 1,000 pairs)": (67000, 0.50, "verified: arXiv 1912.00582"),
    "ARC-Easy test": (2376, 0.25, "pinned"),
    "ARC-Challenge test": (1172, 0.25, "pinned"),
    "HellaSwag validation": (10042, 0.25, "pinned"),
    "PIQA validation": (1838, 0.50, "pinned"),
    "SciQ test": (1000, 0.25, "pinned (closed-book)"),
    "CommonsenseQA validation": (1221, 0.20, "pinned; 5 choices"),
    "LAMBADA test": (5153, 0.0, "pinned; last-word exact match, no multiple-choice chance level"),
    "WinoGrande dev": (1267, 0.50, "recalled"),
    "BoolQ validation": (3270, 0.62, "recalled; majority class 0.62"),
    "MMLU test": (14042, 0.25, "recalled"),
}


def mdd(n: int, p_disagree: float) -> float:
    return (Z_ALPHA + Z_POWER) * math.sqrt(p_disagree / n)


def table(p_values=(0.1, 0.2, 0.4)):
    rows = []
    for name, (n, chance, status) in EVALS.items():
        row = {"eval": name, "items": n, "chance": chance, "size_status": status,
               "se_at_chance_points": 100 * math.sqrt(chance * (1 - chance) / n)}
        for p in p_values:
            row[f"mdd_points_pd_{p}"] = 100 * mdd(n, p)
        rows.append(row)
    return rows


def items_needed(delta_points: float, p_disagree: float) -> int:
    d = delta_points / 100.0
    return math.ceil(((Z_ALPHA + Z_POWER) ** 2) * p_disagree / d ** 2)


if __name__ == "__main__":
    out = {"rows": table(),
           "items_needed": {f"delta_{d}pt_pd_{p}": items_needed(d, p)
                            for d in (0.5, 1.0, 2.0) for p in (0.1, 0.2, 0.4)}}
    json.dump(out, sys.stdout, indent=1)
    print()
