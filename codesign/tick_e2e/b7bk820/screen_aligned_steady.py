"""Screen unchanged r10 pricing against every steady index of retained ABBA."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .replay_aligned_pair import COUNT, TRACE_INDEX, align, existing_model, load_runs

BANDS = {"steady_early": (1, 16), "middle": (56, 72), "late": (112, 128),
         "all_steady": (1, COUNT)}


def summarize(rows, model):
    values = [(r["index"], r["plain_ms"], model[r["index"]]) for r in rows]
    measured, predicted = mean(p for _, p, _ in values), mean(m for _, _, m in values)
    errors = [(i, 100 * (p - m) / p) for i, p, m in values]
    worst = max(errors, key=lambda err: abs(err[1]))
    return {"positions": len(values), "plain_mean_ms": measured, "model_mean_ms": predicted,
            "mean_residual_pct": 100 * (measured - predicted) / measured,
            "overruns_gt_2pct": sum(err < -2 for _, err in errors),
            "underruns_gt_2pct": sum(err > 2 for _, err in errors),
            "worst_index": worst[0], "worst_residual_pct": worst[1]}


def screen(root):
    runs, hashes = load_runs(root)
    first, *rows = align(runs, range(COUNT))
    assert first["index"] == 0  # startup PI switch; not scored by a steady profile
    profiles = {}
    for profile in ("lower", "upper"):
        model = {r["index"]: existing_model(r["kv_count"], profile) for r in rows}
        profiles[profile] = {name: summarize([r for r in rows if a <= r["index"] < b], model)
                             for name, (a, b) in BANDS.items()}
        profiles[profile]["exact_traced_token"] = summarize(
            [r for r in rows if r["index"] == TRACE_INDEX], model)
    return {"scope": "offline physical elapsed screen vs the repeated plain ROM; not fit, per-token trace, or certification",
            "artifact_sha256": hashes, "excluded_startup_index": first["index"],
            "index_ranges_half_open": BANDS, "profiles": profiles,
            "elapsed_target": "mean of both plain ROM arms at each exact runtime KV; no extrapolation",
            "qualification": "only index 63 is stamped in both trace arms; other rows cannot identify causes"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
