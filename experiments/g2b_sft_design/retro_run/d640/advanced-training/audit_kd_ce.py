#!/usr/bin/env python3
"""Audit saved D640 KD/CE score receipts; stdlib only, no models or file writes."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

CONDITIONS = ("own", "mis", "empty")


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def read_source(path):
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    return data.decode("utf-8"), {
        "path": str(path), "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def parse_json(text):
    return json.loads(text, object_pairs_hook=unique_object)


def number(value, label, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label}: expected a finite nonnegative number")
    if integer and (not isinstance(value, int) or value <= 0):
        raise ValueError(f"{label}: expected a positive integer")
    return value


def read_arm(root, panel, *, score_subdir="score"):
    folder = Path(root) / score_subdir / ("score_" + panel)
    raw, row_source = read_source(folder / "heldout_rows.jsonl")
    rows = {}
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        row = parse_json(line)
        if not isinstance(row, dict):
            raise ValueError(f"{row_source['path']}:{line_number}: expected a JSON object")
        key = row.get("id")
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError(f"{row_source['path']}:{line_number}: invalid/duplicate id")
        if not isinstance(row.get("mismatch_id"), str):
            raise ValueError(f"{key}: missing mismatch_id")
        for condition in CONDITIONS:
            item = row.get(condition)
            if not isinstance(item, dict):
                raise ValueError(f"{key}: missing condition {condition}")
            number(item.get("n"), f"{key}/{condition}/n", integer=True)
            for field in ("ans_nats", "eos_nats"):
                number(item.get(field), f"{key}/{condition}/{field}")
        rows[key] = row
    if not rows:
        raise ValueError("empty score rows")
    for key, row in rows.items():
        if row["mismatch_id"] not in rows or row["mismatch_id"] == key:
            raise ValueError(f"{key}: invalid mismatched-question identity")

    raw, summary_source = read_source(folder / "summary.json")
    summary = parse_json(raw)
    heldout = summary["heldout"]
    if number(heldout["items"], "summary/items", integer=True) != len(rows):
        raise ValueError("summary item count disagrees with rows")
    for condition in CONDITIONS:
        mean = sum(r[condition]["ans_nats"] / r[condition]["n"]
                   for r in rows.values()) / len(rows)
        eos = sum(r[condition]["eos_nats"] for r in rows.values()) / len(rows)
        saved = heldout["nll_" + condition]
        for field in ("mean", "lo", "hi"):
            number(saved[field], f"summary/nll_{condition}/{field}")
        if saved["lo"] > saved["hi"]:
            raise ValueError("reversed stored confidence interval")
        saved_eos = number(heldout["eos_" + condition], "summary/eos_" + condition)
        if not math.isclose(mean, saved["mean"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"summary nll_{condition} disagrees with rows")
        if not math.isclose(eos, saved_eos, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"summary eos_{condition} disagrees with rows")
    return rows, summary, {"rows": row_source, "summary": summary_source}


def bootstrap(xs, reps=2000, seed=0):
    """Match scorer boot(): item percentile CI, indexes floor(.025*r), floor(.975*r)-1."""
    if reps < 40:
        raise ValueError("bootstrap reps must be at least 40")
    rng = random.Random(seed)
    n = len(xs)
    draws = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(reps))
    return {"mean": sum(xs) / n,
            "lo": draws[int(.025 * reps)],
            "hi": draws[int(.975 * reps) - 1]}


def caveats(scorer_source=None, sft_source=None, kd_builder_source=None,
            kd_build_log=None):
    result, sources = {}, {}
    texts = {}
    for key, path in (("scorer", scorer_source), ("sft_source", sft_source),
                      ("kd_builder", kd_builder_source), ("kd_build_log", kd_build_log)):
        if path is not None:
            texts[key], sources[key] = read_source(path)
    result["evaluation_context"] = {"status": "not established from score fields"}
    if "scorer" in texts and "sft_source" in texts:
        tree = ast.parse(texts["sft_source"])
        constants = [n.value.value for n in tree.body
                     if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                     and any(isinstance(t, ast.Name) and t.id == "SEQ" for t in n.targets)]
        scorer_tree = ast.parse(texts["scorer"])
        imports_seq = any(isinstance(n, ast.ImportFrom) and
                          (n.module or "").endswith("sft_open") and
                          any(a.name == "SEQ" and a.asname in (None, "SEQ") for a in n.names)
                          for n in scorer_tree.body)
        truncates = any(isinstance(n, ast.FunctionDef) and n.name == "build_ids"
                        and any(isinstance(x, ast.Name) and x.id == "SEQ" for x in ast.walk(n))
                        for n in scorer_tree.body)
        if len(constants) == 1 and isinstance(constants[0], int) and imports_seq and truncates:
            result["evaluation_context"] = {
                "status": "separately inspected source snapshot",
                "source_context_tokens": constants[0],
                "definition": "Scorer imports SEQ from sft_open and build_ids truncates to it.",
                "limitation": "Current source snapshot; saved score fields alone do not prove historical context.",
            }
    result["projection_coverage"] = {"status": "not established from score fields"}
    if "kd_build_log" in texts:
        stats = [parse_json(l) for l in texts["kd_build_log"].splitlines() if l.strip()]
        stats = [s for s in stats if isinstance(s, dict) and "cand" in s and "proj" in s]
        if not stats:
            raise ValueError("build log lacks candidate/projection counts")
        stats = stats[-1]
        cand = number(stats["cand"], "build/cand", integer=True)
        proj = number(stats["proj"], "build/proj")
        if not isinstance(proj, int) or proj > cand:
            raise ValueError("invalid projected candidate-entry count")
        result["projection_coverage"] = {
            "status": "separate build-log receipt",
            "teacher_candidate_entries": cand, "projected_student_entries": proj,
            "entry_count_ratio": proj / cand,
            "probability_mass_coverage": None,
            "definition": "Entry-count ratio, not retained teacher probability mass.",
        }
        if "teacher_pos" in stats and "aligned_pos" in stats:
            total = number(stats["teacher_pos"], "build/teacher_pos", integer=True)
            aligned = number(stats["aligned_pos"], "build/aligned_pos")
            if not isinstance(aligned, int) or aligned > total:
                raise ValueError("invalid aligned-position count")
            result["projection_coverage"].update({
                "teacher_positions": total, "aligned_teacher_positions": aligned,
                "aligned_teacher_position_fraction": aligned / total,
                "alignment_limitation": "Denominator is teacher positions, not all student labels.",
            })
    for key in ("scorer", "sft_source", "kd_builder"):
        if key in texts:
            patterns = ("SEQ =", "import SEQ", "eos_nats", "x[:n_ans]", "x[n_ans:",
                        "stats['cand']", "stats['proj']", "math.exp(float(lp))")
            sources[key]["definition_lines"] = [
                {"line": i, "text": line.strip()}
                for i, line in enumerate(texts[key].splitlines(), 1)
                if any(pattern in line for pattern in patterns)
            ][:14]
    result["interpretation"] = [
        "EOS is teacher-forced EOS NLL after the reference answer, not a generated natural-stop rate.",
        "Separate-arm confidence-interval overlap is not a paired comparison or equivalence test.",
        "Item-bootstrap intervals describe these items and this checkpoint pair, not training-seed variability.",
        "No weights are loaded, no packed-C/N64 numerical equivalence is established, and no generation is run.",
    ]
    return result, sources


def require_paired(kd, ce, panel):
    if kd.keys() != ce.keys():
        raise ValueError(f"{panel}: unequal item ID sets")
    for key, row in kd.items():
        if row["mismatch_id"] != ce[key]["mismatch_id"]:
            raise ValueError(f"{panel}/{key}: mismatched question pairing differs")
        for condition in CONDITIONS:
            if row[condition]["n"] != ce[key][condition]["n"]:
                raise ValueError(f"{panel}/{key}/{condition}: token counts differ")


def audit(kd_root, ce_root, panels=("panel391", "heldout200"), reps=2000, seed=0, **context):
    if reps < 40:
        raise ValueError("bootstrap reps must be at least 40")
    if not panels or len(set(panels)) != len(panels):
        raise ValueError("provide distinct nonempty panel names")
    output = {
        "schema": "d640-kd-ce-paired-audit-v1",
        "bootstrap": {"reps": reps, "seed": seed, "confidence": .95,
                      "method": "paired item percentile", "item_order": "KD row-file order"},
        "definitions": {
            "nll_own": "Equal-item mean of answer-token NLL in nats/token; excludes EOS.",
            "eos_own": "Equal-item mean of reference-terminal EOS NLL in nats; lower is better.",
            "delta": "KD minus CE; positive means KD is worse on this loss.",
        },
        "panels": [],
    }
    for panel in panels:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", panel):
            raise ValueError("invalid panel name")
        kd, ks, kp = read_arm(kd_root, panel)
        ce, cs, cp = read_arm(ce_root, panel)
        require_paired(kd, ce, panel)
        nll = [r["own"]["ans_nats"] / r["own"]["n"]
               - ce[k]["own"]["ans_nats"] / ce[k]["own"]["n"] for k, r in kd.items()]
        eos = [r["own"]["eos_nats"] - ce[k]["own"]["eos_nats"] for k, r in kd.items()]
        arms = {}
        for name, rows, summary, provenance in (("kd", kd, ks, kp), ("ce", ce, cs, cp)):
            arms[name] = {
                "checkpoint": summary["ckpt"], "sources": provenance,
                "nll_own_stored": summary["heldout"]["nll_own"],
                "eos_own": summary["heldout"]["eos_own"],
                "token_weighted_answer_nll": sum(r["own"]["ans_nats"] for r in rows.values())
                                             / sum(r["own"]["n"] for r in rows.values()),
            }
        output["panels"].append({
            "panel": panel, "items": len(kd),
            "answer_tokens": sum(r["own"]["n"] for r in kd.values()),
            "eos_positions": len(kd), "arms": arms,
            "paired_delta": {"nll_own": bootstrap(nll, reps, seed),
                             "eos_own": bootstrap(eos, reps, seed)},
            "kd_worse_items": {"nll_own": sum(x > 0 for x in nll),
                               "eos_own": sum(x > 0 for x in eos)},
        })
    output["caveats"], output["context_sources"] = caveats(**context)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kd-root", required=True, type=Path, help="KD run directory containing score/")
    parser.add_argument("--ce-root", required=True, type=Path, help="CE run directory containing score/")
    parser.add_argument("--panels", nargs="+", default=["panel391", "heldout200"])
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    for name in ("scorer-source", "sft-source", "kd-builder-source", "kd-build-log"):
        parser.add_argument("--" + name, type=Path)
    try:
        result = audit(**vars(parser.parse_args()))
        json.dump(result, sys.stdout, indent=2, sort_keys=True, allow_nan=False)
        print()
    except (ValueError, KeyError, TypeError, OSError, SyntaxError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
