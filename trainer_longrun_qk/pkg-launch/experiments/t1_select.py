"""Select the T1 step 256 lineage from the two matched continuations."""
import argparse
import json
import math
from pathlib import Path

DOMAINS = ("fineweb", "dclm", "cosmopedia", "finephrase")


def summarize(held):
    counts = held["routes"]
    targets = held["targets"]
    if (targets != 65536 or len(counts) != 12 or
            any(len(r) != 24 or sum(r) != 4 * targets or min(r) < 0 or max(r) > targets for r in counts)):
        raise ValueError("Invalid T1 held routing totals")
    domains = {k: held["by_domain"][k] for k in DOMAINS}
    ce = held["ce"]
    if not math.isfinite(ce) or not math.isclose(ce, sum(domains.values()) / 4, abs_tol=2e-6):
        raise ValueError("Invalid T1 equal-domain mean")
    return dict(ce=ce, domains=domains,
                top4_share=sum(sum(sorted(r)[-4:]) for r in counts) / (12 * 4 * targets),
                below_one_pct=sum(v * 100 < targets for r in counts for v in r),
                zero=sum(v == 0 for r in counts for v in r))


def better_balance(x, y):
    return (y["top4_share"] - x["top4_share"] >= 0.05 and
            x["below_one_pct"] < y["below_one_pct"] and x["zero"] <= y["zero"])


def largest_regression(x, y):
    return max(x["domains"][k] - y["domains"][k] for k in DOMAINS)


def choose(pooled, layer):
    """Local decision margins in nats and shares, not statistical tests."""
    delta = layer["ce"] - pooled["ce"]
    close = (abs(delta) <= 0.005 and better_balance(layer, pooled)
             and largest_regression(layer, pooled) <= 0.01)
    winner = "layer" if close or delta < 0 else "pooled"
    other = "pooled" if winner == "layer" else "layer"
    arms = {"pooled": pooled, "layer": layer}
    a, b = arms[winner], arms[other]
    conflict = better_balance(b, a) or largest_regression(a, b) > 0.01
    return dict(main=winner, secondary=other if conflict else winner,
                secondary_mix="compass" if conflict else "wiki16",
                layer_minus_pooled=delta, close_balance=close, conflict=conflict, arms=arms)


def load(root, study):
    def read(name):
        return json.loads((root / name).read_text())

    config = read("config.json")
    if config["recipe"]["study"] != study:
        raise ValueError(f"Unexpected T1 study at {root}")
    before = read("reload-000016.json")
    after = read("held-000256.json")
    if (before["step"] != 16 or after["step"] != 256 or before["held_sha256"] != after["held_sha256"]
            or after["held_sha256"] != config["held_sha256"] or not (root / "step-000256.pt").is_file()):
        raise ValueError(f"Incomplete T1 checkpoint at {root}")
    rows = [json.loads(line) for line in (root / "steps-000016-000256.jsonl").read_text().splitlines()]
    if [r["step"] for r in rows] != list(range(17, 257)):
        raise ValueError(f"Incomplete T1 trace at {root}")
    match = [(r["batch_sha256"], r["cursor"], r["lr"], r["targets"]) for r in rows]
    return before, summarize(after), match, rows[0]


def select(pooled, layer):
    before_a, a, trace_a, first_a = load(pooled, "t1.pretraining.base")
    before_b, b, trace_b, first_b = load(layer, "t1.pretraining.layer-aux")
    if before_a != before_b or trace_a != trace_b:
        raise ValueError("Different held start, data order, cursor, LR or target count")
    result = choose(a, b)
    roots = {"pooled": str(pooled), "layer": str(layer)}
    result.update(main_root=roots[result["main"]], secondary_root=roots[result["secondary"]],
                  paired_steps=len(trace_a), held_sha256=before_a["held_sha256"],
                  step17=dict(parent_aux=first_a["aux"], child_aux=first_b["aux"],
                              hf_pooled_aux=first_b["hf_pooled_aux"], fp32_pooled_aux=first_b["fp32_pooled_aux"],
                              hf_aux_dtype=first_b["hf_aux_dtype"], layer_aux_dtype=first_b["layer_aux_dtype"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooled", type=Path, required=True)
    parser.add_argument("--layer", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(select(args.pooled, args.layer), allow_nan=False, sort_keys=True))
