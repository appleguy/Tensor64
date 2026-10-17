#!/usr/bin/env python3
"""Four-dimension scorecard for matched SFT arms (never blended): factuality / instruction following / response efficiency
(/ N64 performance is measured separately on the console and is NOT computed here).

Reads, for each queue job id, T:\\z-scratch\\t64q1\\evals\\longq_<id>_48x128_20261013 (standard), ..._48x128_sampled_..., the
factual_likelihood_v1 json, and runs\\longq_<id>_20261013\\receipt.json.  Instruction following = (a) IFEval-lite-120 (eval_ifeval_lite_v1.py; strict/loose, prompt/instruction level) and (b) deterministic checks of the 6
locked `instruction_following` items (EF128-031..036), n=6 INDICATIVE ONLY.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from experiments.t64_quality.eval_response_efficiency_v1 import load, summarize

ROOT = Path(r"T:\z-scratch\t64q1")
DATE = "20261013"
WILSON_Z_95 = 1.959963984540054


def wilson_ci95(successes: int, total: int) -> dict[str, float]:
    """Return a two-sided 95% Wilson score interval for a binomial proportion."""
    if total <= 0 or successes < 0 or successes > total:
        raise ValueError(f"invalid binomial counts: successes={successes}, total={total}")
    n = float(total)
    p = successes / n
    z2 = WILSON_Z_95 * WILSON_Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = WILSON_Z_95 * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)) ** 0.5) / denom
    return {"low": round(max(0.0, center - half), 6),
            "high": round(min(1.0, center + half), 6)}


def sentences(t: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def if_checks(gen: dict) -> dict:
    t = gen["continuation"].strip()
    i = gen["id"]
    if i == "EF128-031":
        return {"one_sentence": len(sentences(t)) == 1}
    if i == "EF128-032":
        parts = [p for p in t.split(";") if p.strip()]
        return {"three_semicolon_items": len(parts) == 3 and "\n" not in t.strip()}
    if i == "EF128-033":
        return {"only_blue": re.fullmatch(r"[\W]*blue[\W]*", t, re.I) is not None}
    if i == "EF128-034":
        low = t.lower()
        return {"labeled_pros_cons": "pro" in low and "con" in low}
    if i == "EF128-035":
        return {"no_moon": "moon" not in t.lower()}
    if i == "EF128-036":
        return {"two_sentences": len(sentences(t)) == 2}
    return {}


def run(job: str, root: Path = ROOT) -> dict:
    out: dict = {"job": job}
    rc = root / "runs" / f"longq_{job}_{DATE}" / "receipt.json"
    if rc.is_file():
        r = json.loads(rc.read_text())
        out["training"] = {k: r.get(k) for k in ("steps", "final_heldout_assistant_nll", "baseline_heldout_assistant_nll",
                                                 "context_positions_seen", "supervised_tokens_seen", "sft_data_manifest_sha256",
                                                 "checkpoint_sha256")}
    for tag, d in (("standard", f"longq_{job}_48x128_{DATE}"), ("sampled", f"longq_{job}_48x128_sampled_{DATE}")):
        p = root / "evals" / d / "full_generations.jsonl"
        if p.is_file():
            rows = load(p)
            eff = summarize(rows)
            n = len(rows)
            eos = sum(r["stop_reason"] != "length" for r in rows)
            eff["clean_eos_rate_ci95"] = wilson_ci95(eos, n)
            eff["cap_hit_rate_ci95"] = wilson_ci95(n - eos, n)
            for budget in (16, 32, 64):
                successes = sum(r["stop_reason"] != "length" and int(r["tokens_generated"]) <= budget
                                for r in rows)
                eff[f"early_eos_le_{budget}_ci95"] = wilson_ci95(successes, n)
            chk = [c for r in rows for c in if_checks(r).items()]
            out[tag] = {"efficiency": {k: eff[k] for k in ("median_tokens", "mean_tokens", "clean_eos_rate", "cap_hit_rate",
                                                         "early_eos_le_16", "early_eos_le_32", "early_eos_le_64",
                                                         "clean_eos_rate_ci95", "cap_hit_rate_ci95", "early_eos_le_16_ci95",
                                                         "early_eos_le_32_ci95", "early_eos_le_64_ci95")},
                        "instruction_following_6items": {"passed": sum(v for _, v in chk), "of": len(chk)},
                        "mean_three_gram_repetition": round(sum(r.get("three_gram_repetition_fraction", 0) for r in rows) / len(rows), 4)}
    ife = root / "evals" / f"longq_{job}_ifeval_lite_v1_{DATE}" / "receipt.json"
    if ife.is_file():
        r = json.loads(ife.read_text())
        result = r["result"]
        ifeval = {k: result[k] for k in ("prompt_strict", "prompt_loose", "instruction_strict", "instruction_loose")}
        for metric in ("prompt_strict", "prompt_loose"):
            successes = round(result[metric] * result["n_prompts"])
            ifeval[metric + "_ci95"] = wilson_ci95(successes, result["n_prompts"])
        for metric in ("instruction_strict", "instruction_loose"):
            successes = round(result[metric] * result["n_instructions"])
            ifeval[metric + "_ci95"] = wilson_ci95(successes, result["n_instructions"])
        out["instruction_following_ifeval_lite_120"] = ifeval
        out["instruction_following_ifeval_lite_120"]["efficiency"] = r["efficiency"]
    for f in (root / "evals").glob(f"longq_{job}_factual_likelihood_v1_{DATE}/factual_likelihood_v1.json"):
        d = json.loads(f.read_text())
        if "mc" not in d:
            continue
        chat_mc = d["mc"]["chat"]["all"]
        plain_mc = d["mc"]["plain"]["all"]
        chat_freeform = d["freeform"]["chat"]
        out["factuality"] = {"mc600_chat_acc_norm": round(chat_mc["acc_norm"], 4),
                             "mc600_chat_acc_norm_ci95": wilson_ci95(round(chat_mc["acc_norm"] * chat_mc["n"]), chat_mc["n"]),
                             "mc600_plain_acc_norm": round(plain_mc["acc_norm"], 4),
                             "mc600_plain_acc_norm_ci95": wilson_ci95(round(plain_mc["acc_norm"] * plain_mc["n"]), plain_mc["n"]),
                             "chance": round(d["mc"]["chat"]["all"]["chance"], 4),
                             "freeform_chat_ref_beats_borrowed": round(chat_freeform["ref_beats_borrowed_answer"], 4),
                             "freeform_chat_ref_beats_borrowed_ci95": wilson_ci95(
                                 round(chat_freeform["ref_beats_borrowed_answer"] * chat_freeform["pairs"]),
                                 chat_freeform["pairs"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", action="append", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rep = {"schema": "t64-matched-sft-scorecard-v1", "jobs": [run(j) for j in a.job]}
    txt = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
