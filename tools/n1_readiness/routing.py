"""Recompute N1 32x3 load and usage gates from per-site counts."""

import json
import math
import sys
from pathlib import Path


def validate(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(row):
    hist = row["hist"]
    draws = row[
        "tokens"
    ]  # gate5 logs the number of expert assignments, not token positions
    validate(
        len(hist) == 256 and type(draws) is int and draws > 0 and draws % 32 == 0,
        "routing shape",
    )
    tokens = draws // 32
    validate(
        all(type(v) is int and 0 <= v <= tokens for v in hist) and sum(hist) == draws,
        "invalid histogram",
    )
    dead = hist.count(0)
    pressure = max(hist) * 256 / draws
    entropy = -math.fsum((v / draws) * math.log(v / draws) for v in hist if v)
    validate(
        row["dead_experts"] == dead
        and math.isclose(row["max_over_mean"], pressure, rel_tol=1e-6),
        "stale summary",
    )
    margin = row["margin_logit"]["mean"]
    validate(math.isfinite(margin) and margin >= 0, "invalid margin")
    return {
        "site": row["site"],
        "tokens": tokens,
        "dead": dead,
        "max_over_mean": pressure,
        "at_least_90pct": sum(v * 10 >= tokens * 9 for v in hist),
        "effective": math.exp(entropy),
        "entropy": entropy,
        "mean_margin": margin,
        "passed": dead * 20 <= 256 and pressure < 4,
    }


def evaluate(data):
    sets = {}
    mismatches = []
    p = data["doc128_float"]
    validate(
        len(p["progress"]) == 4
        and all(type(i) is int and i >= 0 for i in p["progress"]),
        "progress",
    )
    for width in (128, 512):
        for mode in ("float", "w8"):
            key = f"doc{width}_{mode}"
            x = data[key]
            g = x["geometry"]
            validate(
                [g[i] for i in ("experts", "topk", "passes", "sites", "expert_hidden")]
                == [256, 32, 3, 15, 64],
                "wrong N1 shape",
            )
            validate(
                x["width"] == width
                and x["mode"] == mode
                and x["ckpt_sha256"] == p["ckpt_sha256"]
                and x["progress"] == p["progress"],
                "wrong checkpoint or mode",
            )
            validate(
                x["set_sha256"] == data[f"doc{width}_float"]["set_sha256"],
                "panel mismatch",
            )
            rows = x["sites"]
            validate(
                [r["site"] for r in rows] == list(range(15))
                and all(r["visit"] == r["site"] // 5 for r in rows),
                "missing, duplicate or reordered sites",
            )
            sites = [metrics(r) for r in rows]
            if mode == "w8":
                validate(
                    x["rows"] == data[f"doc{width}_float"]["rows"]
                    and sites[0]["tokens"]
                    == sets[f"doc{width}_float"]["sites"][0]["tokens"],
                    "different panel sizes",
                )
            validate(
                len({s["tokens"] for s in sites}) == 1
                and sites[0]["tokens"] <= x["rows"] * width,
                "site counts",
            )
            if mode == "w8":
                mismatches.extend(
                    [
                        key + "/" + str(i)
                        for i, row in enumerate(rows)
                        if row["hist"] != data[f"doc{width}_float"]["sites"][i]["hist"]
                    ]
                )
            sets[key] = {
                "sites": sites,
                "flagged": [s["site"] for s in sites if not s["passed"]],
            }
    return {
        "checkpoint": p["ckpt_sha256"],
        "step": p["progress"][1],
        "sets": sets,
        "histogram_mismatches": mismatches,
        "required": ["doc128_float", "doc128_w8"],
        "passed": not (sets["doc128_float"]["flagged"] or sets["doc128_w8"]["flagged"]),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            indent=2,
            allow_nan=False,
        )
    )
