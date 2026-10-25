#!/usr/bin/env python3
"""Calibration runner: does an evaluation have signal at this model size? (eval strategy note section 5)

Input: per-item dumps (`nll_dump.py` items.jsonl) of a ladder of existing student checkpoints, listed in a spec:
  {"ladder": [{"label", "tokens", "run"?, "items": {eval_name: path}} ...],   # SAME recipe, increasing training tokens
   "seeds":  [{"label", "items": {eval_name: path}} ...],                     # IDENTICAL recipe + token budget, other seeds
   "evals": [names]?, "chance": {eval_name: p}?}
Every (eval, form) is judged by three tests; it enters the decision set only if all pass, else it is reported as
"no signal at this size" (kept as a description). Forms: `bpb` (gold-answer bits per byte, lower is better) and `acc`
(accuracy, higher is better), taken from the row fields.
  1 Positive control: along the ladder (ordered by tokens) EVERY consecutive pair improves with a paired 95% bootstrap
    interval that excludes zero, AND the ladder spread (first to last) is at least 3 x the SD across the seeds
    (signal exceeds noise; the same 3 x SD rule as paired_stats).
  2 Negative control: the seeds must not look like a real difference: leave-one-out, no seed is ACCEPTed by the
    paired_stats rule against the others (needs >= 3 seeds), and the largest pairwise seed difference is below 1/3 of
    the ladder spread. Two seeds give only the second half (PARTIAL); fewer are UNDEFINED.
  3 Floor check (accuracy form): accuracy of the strongest checkpoint within 2 standard errors of chance (null
    binomial SE) is "floor": the form is dropped and only bits per byte is used.
Rows carrying a `view` field are filtered to --view (default calibration; the locked view stays closed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.eval_instrument_v1 import paired_stats as P

SNR_MIN = 3.0           # ladder spread over seed SD (the 3 x SD rule of paired_stats)
NEG_RATIO_MAX = 1 / 3   # largest seed-pair difference over ladder spread
FLOOR_SE = 2.0          # accuracy must clear chance by this many null standard errors


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def forms_for(rows: dict) -> dict[str, str]:
    """form -> paired_stats metric, from the fields the dump rows carry."""
    r = next(iter(rows.values()))
    f = {}
    if "span_nll" in r:
        f["bpb"] = "span_bpb"
    elif "nll" in r and "n_bytes" in r:
        f["bpb"] = "bpb"
    if "correct" in r:
        f["acc"] = "acc"
    return f


def load_entry(entry: dict, name: str, view: str) -> tuple[dict, dict]:
    hdr, rows = P.load(Path(entry["items"][name]))
    if view != "all":
        rows = {k: r for k, r in rows.items() if r.get("view", view) == view}
    if not rows:
        raise ValueError(f"{entry['label']}/{name}: no rows in view {view!r}")
    return hdr, rows


def _rank(x) -> np.ndarray:
    return np.argsort(np.argsort(np.asarray(x)))


def _improves(delta: float, lower_better: bool) -> bool:
    return delta < 0 if lower_better else delta > 0


def positive_control(num, den, scale, lower_better, ladder_idx, labels, tokens, vals, noise_sd, reps, seed) -> dict:
    pairs = []
    for a, b in zip(ladder_idx[:-1], ladder_idx[1:]):
        bt = P.paired_bootstrap(num[a], den[a], num[b], den[b], scale, reps, seed)
        lo, hi = bt["ci95"]
        pairs.append({"from": labels[a], "to": labels[b], "delta": bt["delta"], "ci95": bt["ci95"],
                      "improves": _improves(bt["delta"], lower_better),
                      "ci_excludes_zero_improving": bool(hi < 0 if lower_better else lo > 0)})
    ladder_vals = [vals[i] for i in ladder_idx]
    spread = abs(ladder_vals[-1] - ladder_vals[0])
    sign = -1.0 if lower_better else 1.0
    rho = float(np.corrcoef(_rank(tokens), _rank([sign * v for v in ladder_vals]))[0, 1]) if len(ladder_idx) > 2 else None
    ordered = all(p["improves"] and p["ci_excludes_zero_improving"] for p in pairs)
    snr = None if not noise_sd else spread / noise_sd
    if not ordered:
        status = "FAIL"
    elif snr is None:
        status = "ORDER_OK_NOISE_UNDEFINED"
    else:
        status = "PASS" if snr >= SNR_MIN else "FAIL"
    return {"status": status, "pairs": pairs, "all_pairs_improve_with_ci": bool(ordered), "spearman_vs_tokens": rho,
            "ladder_spread": float(spread), "seed_sd": noise_sd, "snr": None if snr is None else float(snr),
            "snr_min": SNR_MIN}


def negative_control(num, den, scale, runs, seed_idx, labels, metric, positive_spread, reps, seed) -> dict:
    k = len(seed_idx)
    if k < 2:
        return {"status": "UNDEFINED", "note": "needs >= 2 seeds (>= 3 for the leave-one-out half)", "seeds": k}
    vals = P.point(num[seed_idx], den[seed_idx], scale)
    pair_rows = []
    for x in range(k):
        for y in range(x + 1, k):
            bt = P.paired_bootstrap(num[seed_idx[x]], den[seed_idx[x]], num[seed_idx[y]], den[seed_idx[y]], scale, reps, seed)
            pair_rows.append({"a": labels[seed_idx[x]], "b": labels[seed_idx[y]], "delta": bt["delta"],
                              "ci95": bt["ci95"], "ci_excludes_zero": bt["excludes_zero"]})
    max_abs = max(abs(p["delta"]) for p in pair_rows)
    ratio = math.inf if positive_spread <= 0 else max_abs / positive_spread
    out = {"seeds": k, "seed_values": {labels[i]: float(v) for i, v in zip(seed_idx, vals)},
           "seed_sd": float(vals.std(ddof=1)), "pairs": pair_rows, "max_abs_pair_delta": float(max_abs),
           "ratio_to_ladder_spread": float(ratio), "ratio_max": NEG_RATIO_MAX}
    ratio_ok = bool(ratio < NEG_RATIO_MAX)
    if k < 3:
        out.update(status="PARTIAL_2_SEEDS" if ratio_ok else "FAIL", ratio_ok=ratio_ok,
                   note="leave-one-out acceptance needs >= 3 seeds; ratio test only")
        return out
    false_accepts, loo = 0, []
    for j in range(k):
        base = [runs[seed_idx[i]] for i in range(k) if i != j]
        res = P.evaluate(base, runs[seed_idx[j]], metric, reps, seed)
        false_accepts += int(bool(res["ACCEPT"]))
        loo.append({"candidate": labels[seed_idx[j]], "ACCEPT": res["ACCEPT"], "delta": res["delta_vs_baseline_mean"],
                    "snr": res["snr"]})
    out.update(leave_one_out=loo, false_accepts=false_accepts, ratio_ok=ratio_ok,
               status="PASS" if false_accepts == 0 and ratio_ok else "FAIL")
    return out


def floor_check(entry_rows: list[dict], chance_override: float | None) -> dict:
    """Accuracy of the strongest checkpoint (highest accuracy) against chance, null binomial SE."""
    best = None
    for label, rows in entry_rows:
        acc = float(np.mean([r["correct"] for r in rows.values()]))
        if best is None or acc > best[1]:
            best = (label, acc, rows)
    label, acc, rows = best
    n = len(rows)
    if chance_override is not None:
        chance = chance_override
    elif all("n_choices" in r for r in rows.values()):
        chance = float(np.mean([1 / r["n_choices"] for r in rows.values()]))
    elif all("margin" in r for r in rows.values()):
        chance = 0.5  # pair scorer (BLiMP)
    else:
        return {"status": "UNDEFINED", "note": "chance level unknown; give it in the spec", "strongest": label, "acc": acc}
    se = math.sqrt(chance * (1 - chance) / n)
    z = (acc - chance) / se
    return {"status": "PASS" if z >= FLOOR_SE else "FLOOR", "strongest": label, "acc": acc, "n_items": n,
            "chance": float(chance), "null_se": float(se), "z_above_chance": float(z), "z_min": FLOOR_SE}


def verdict(form: str, t1: dict, t2: dict, t3: dict | None) -> dict:
    reasons = []
    if t3 is not None and t3["status"] == "FLOOR":
        return {"decision": "FLOOR_USE_BPB_ONLY", "reasons": [f"accuracy {t3['acc']:.4f} is {t3['z_above_chance']:.2f} "
                                                              f"null SE above chance {t3['chance']:.4f} (< {FLOOR_SE})"]}
    if t1["status"] == "FAIL":
        reasons.append("positive control failed (ladder not ordered with intervals, or spread < "
                       f"{SNR_MIN} x seed SD)")
    if t2["status"] == "FAIL":
        reasons.append("negative control failed (identical-recipe seeds look like a real difference)")
    if reasons:
        return {"decision": "NO_SIGNAL_AT_THIS_SIZE", "reasons": reasons}
    if t1["status"] != "PASS" or t2["status"] != "PASS" or (t3 is not None and t3["status"] != "PASS"):
        return {"decision": "NOT_EVALUABLE", "reasons": [f"positive {t1['status']}, negative {t2['status']}"
                                                         + (f", floor {t3['status']}" if t3 else "")
                                                         + " (needs >= 3 seeds and a known chance level)"]}
    return {"decision": "ENTERS_DECISION_SET", "reasons": []}


def calibrate(spec: dict, view: str = "calibration", reps: int = 10000, seed: int = 0) -> dict:
    ladder, seeds = spec["ladder"], spec.get("seeds", [])
    entries = ladder + seeds
    labels = [e["label"] for e in entries]
    if len(set(labels)) != len(labels):
        raise ValueError("entry labels must be unique")
    if len(ladder) < 2:
        raise ValueError("the ladder needs at least 2 checkpoints")
    tokens = [e["tokens"] for e in ladder]
    if any(b <= a for a, b in zip(tokens[:-1], tokens[1:])):
        raise ValueError("ladder tokens must be strictly increasing")
    names = spec.get("evals") or sorted(set.intersection(*[set(e["items"]) for e in entries]))
    ladder_idx, seed_idx = list(range(len(ladder))), list(range(len(ladder), len(entries)))
    report = {"kind": "t64-calibration-v1", "view": view, "reps": reps, "bootstrap_seed": seed,
              "thresholds": {"snr_min": SNR_MIN, "neg_ratio_max": NEG_RATIO_MAX, "floor_se": FLOOR_SE},
              "ladder": [{"label": e["label"], "tokens": e["tokens"], "run": e.get("run")} for e in ladder],
              "seeds": [e["label"] for e in seeds],
              "inputs_sha256": {e["label"]: {n: file_sha256(Path(e["items"][n])) for n in names} for e in entries},
              "evals": {}, "decision_set": [], "dropped": {}}
    for name in names:
        runs = [load_entry(e, name, view) for e in entries]
        forms = forms_for(runs[0][1])
        rep = {"items": len(runs[0][1]), "forms": {}}
        for form, metric in forms.items():
            _, _, scale, lower = P.METRICS[metric]
            num, den = P.aligned_arrays(runs, metric)
            vals = P.point(num, den, scale)
            noise_sd = float(vals[seed_idx].std(ddof=1)) if len(seed_idx) >= 2 else None
            t1 = positive_control(num, den, scale, lower, ladder_idx, labels, tokens, vals, noise_sd, reps, seed)
            t2 = negative_control(num, den, scale, runs, seed_idx, labels, metric, t1["ladder_spread"], reps, seed)
            t3 = floor_check([(labels[i], runs[i][1]) for i in range(len(runs))], spec.get("chance", {}).get(name)) \
                if form == "acc" else None
            v = verdict(form, t1, t2, t3)
            rep["forms"][form] = {"metric": metric, "lower_is_better": lower,
                                  "values": {labels[i]: float(vals[i]) for i in range(len(entries))},
                                  "positive_control": t1, "negative_control": t2, "floor_check": t3, "verdict": v}
            key = f"{name}:{form}"
            if v["decision"] == "ENTERS_DECISION_SET":
                report["decision_set"].append(key)
            else:
                report["dropped"][key] = v
        report["evals"][name] = rep
    return report


def render(report: dict) -> str:
    lines = [f"calibration (view {report['view']}, {report['reps']} bootstrap resamples)",
             f"{'eval:form':28s} {'decision':24s} {'positive':26s} {'negative':16s} floor"]
    for name, e in report["evals"].items():
        for form, f in e["forms"].items():
            t1, t2, t3 = f["positive_control"], f["negative_control"], f["floor_check"]
            snr = "n/a" if t1["snr"] is None else f"{t1['snr']:.1f}"
            lines.append(f"{name + ':' + form:28s} {f['verdict']['decision']:24s} {t1['status'] + ' snr ' + snr:26s} "
                         f"{t2['status']:16s} {t3['status'] if t3 else '-'}")
    lines.append("decision set: " + (", ".join(report["decision_set"]) or "(none)"))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--view", default="calibration", help="calibration | locked | all (default calibration)")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    report = calibrate(json.loads(a.spec.read_text(encoding="utf-8")), a.view, a.reps, a.seed)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(report))


if __name__ == "__main__":
    main()
