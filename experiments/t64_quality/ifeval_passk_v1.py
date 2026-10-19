#!/usr/bin/env python3
"""Pass@k diagnostic from existing IFEval-lite/ext generations (no new sampling)."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import ifeval_bootstrap_ci_v1 as grader
from experiments.t64_quality import ifeval_lite_v1 as L

PRIVATE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_ci_20261019")
ARMS = ("L97g", "L97i", "L97j", "L97k", "L97l", "L231", "L255")
SEEDS = (1996, 1997, 1998, 1999, 2000)


def _load_scored(path: Path, fixture: dict[str, dict], fixture_shas: set[str], seed: int) -> dict[str, dict]:
    receipt_path = path.with_name("receipt.json")
    if not receipt_path.is_file():
        raise ValueError(f"missing receipt: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    records = grader.read_jsonl(path)
    if not records or int(receipt.get("seed", -1)) != seed:
        raise ValueError(f"empty generations or seed mismatch: {path}")
    if receipt.get("n_prompts") != len(records):
        raise ValueError(f"prompt count mismatch: {path}")
    ids, items, responses, result = [], [], [], {}
    for row in records:
        item_id = row.get("id")
        if item_id not in fixture or item_id in result:
            raise ValueError(f"unknown or duplicate prompt id {item_id!r}: {path}")
        item = fixture[item_id]
        if row.get("prompt") != item["prompt"] or row.get("instruction_id_list") != item["instruction_id_list"]:
            raise ValueError(f"fixture prompt/ids mismatch for {item_id}: {path}")
        response = row.get("continuation")
        if not isinstance(response, str):
            raise ValueError(f"missing continuation for {item_id}: {path}")
        scored = L.score(item, response)
        if "strict" in row and list(row["strict"]) != list(scored["strict"]):
            raise ValueError(f"stored strict scores mismatch for {item_id}: {path}")
        if "loose" in row and list(row["loose"]) != list(scored["loose"]):
            raise ValueError(f"stored loose scores mismatch for {item_id}: {path}")
        result[item_id] = {"prompt": all(scored["strict"]), "instructions": list(scored["strict"])}
        ids.append(item_id)
        items.append(item)
        responses.append(response)
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate generation ids: {path}")
    recomputed = L.summarize(items, responses)
    if recomputed != receipt.get("result"):
        raise ValueError(f"full receipt result mismatch: {path}")
    if receipt.get("fixture_sha256") not in fixture_shas:
        raise ValueError(f"fixture SHA mismatch in receipt: {path}")
    return result


def _bootstrap(prompts: list[str], p1: dict, p5: dict, i1: dict, i5: dict,
               instruction_counts: dict[str, int], reps: int, rng: random.Random) -> dict:
    draws = {name: [] for name in ("prompt_p1", "prompt_p5", "prompt_ratio", "instruction_p1", "instruction_p5", "instruction_ratio")}
    for _ in range(reps):
        chosen = [rng.choice(prompts) for _ in prompts]
        p1m = sum(p1[p] for p in chosen) / len(chosen)
        p5m = sum(p5[p] for p in chosen) / len(chosen)
        w = sum(instruction_counts[p] for p in chosen)
        i1m = sum(i1[p] for p in chosen) / w
        i5m = sum(i5[p] for p in chosen) / w
        draws["prompt_p1"].append(p1m)
        draws["prompt_p5"].append(p5m)
        draws["prompt_ratio"].append(p5m / p1m if p1m else float("inf"))
        draws["instruction_p1"].append(i1m)
        draws["instruction_p5"].append(i5m)
        draws["instruction_ratio"].append(i5m / i1m if i1m else float("inf"))
    return {key: grader._ci(values) for key, values in draws.items()}


def _analyze(name: str, merged: dict[str, list[dict]], fixture: dict[str, dict], reps: int,
             rng: random.Random) -> dict:
    seed_ids = sorted(merged)
    prompts = sorted(set.intersection(*(set(merged[s]) for s in seed_ids)))
    if any(set(merged[s]) != set(prompts) for s in seed_ids):
        raise ValueError(f"seed prompt coverage differs for {name}")
    if not prompts:
        raise ValueError(f"no prompts for {name}")
    p1 = {p: sum(merged[s][p]["prompt"] for s in seed_ids) / len(seed_ids) for p in prompts}
    p5 = {p: float(any(merged[s][p]["prompt"] for s in seed_ids)) for p in prompts}
    i1 = {p: sum(sum(merged[s][p]["instructions"]) for s in seed_ids) / len(seed_ids) for p in prompts}
    i5 = {p: sum(any(merged[s][p]["instructions"][j] for s in seed_ids)
                  for j in range(len(fixture[p]["instruction_id_list"]))) for p in prompts}
    counts = {p: len(fixture[p]["instruction_id_list"]) for p in prompts}
    total_inst = sum(counts.values())
    p1m, p5m = sum(p1.values()) / len(prompts), sum(p5.values()) / len(prompts)
    i1m, i5m = sum(i1.values()) / total_inst, sum(i5.values()) / total_inst
    cis = _bootstrap(prompts, p1, p5, i1, i5, counts, reps, rng)
    return {
        "arm": name, "n_seeds": len(seed_ids), "n_prompts": len(prompts),
        "prompt_p1": p1m, "prompt_p5": p5m if len(seed_ids) == 5 else None,
        "prompt_ratio": p5m / p1m if len(seed_ids) == 5 and p1m else None,
        "instruction_p1": i1m, "instruction_p5": i5m if len(seed_ids) == 5 else None,
        "instruction_ratio": i5m / i1m if len(seed_ids) == 5 and i1m else None,
        "ci95": cis if len(seed_ids) == 5 else {},
    }


def _fmt(value, ci=None):
    if value is None:
        return "n/a"
    body = f"{value:.4f}"
    if ci:
        body += f" [{ci[0]:.4f}, {ci[1]:.4f}]"
    return body


def run(root: Path = PRIVATE_ROOT, out: Path | None = None, reps: int = 10_000, seed: int = 20261019):
    lite_items, lite_fixture = grader.load_fixture(Path(__file__).with_name("ifeval_en_lite_120_v1.jsonl"))
    ext_items, ext_fixture = grader.load_fixture(Path(__file__).with_name("ifeval_en_ext_v1.jsonl"))
    lite_sha = grader.fixture_sha256_variants(Path(__file__).with_name("ifeval_en_lite_120_v1.jsonl"))
    ext_sha = grader.fixture_sha256_variants(Path(__file__).with_name("ifeval_en_ext_v1.jsonl"))
    pooled_fixture = {**lite_fixture, **ext_fixture}
    if set(lite_fixture) & set(ext_fixture):
        raise ValueError("lite/ext fixture ids overlap")
    rng = random.Random(seed)
    results = []
    for arm in ARMS:
        per_fixture = {}
        seed_map = {}
        for s in SEEDS:
            lp = root / arm / f"seed{s}" / "generations.jsonl"
            ep = root / arm / "ext" / f"seed{s}" / "generations.jsonl"
            if not lp.is_file():
                continue
            seed_map[s] = {"lite": _load_scored(lp, lite_fixture, lite_sha, s)}
            if ep.is_file():
                seed_map[s]["ext"] = _load_scored(ep, ext_fixture, ext_sha, s)
        for fixture_name in ("lite", "ext", "pooled"):
            merged = {}
            for s, parts in seed_map.items():
                if fixture_name == "lite":
                    merged[s] = parts["lite"]
                elif fixture_name == "ext":
                    if "ext" in parts:
                        merged[s] = parts["ext"]
                else:
                    merged[s] = {**parts["lite"], **parts.get("ext", {})}
            if merged:
                fix = lite_fixture if fixture_name == "lite" else ext_fixture if fixture_name == "ext" else pooled_fixture
                per_fixture[fixture_name] = _analyze(arm, merged, fix, reps, rng)
        for fname, result in per_fixture.items():
            results.append({"fixture": fname, **result})

    lines = ["| Fixture | Arm | Seeds | Prompts | Prompt pass@1 | Prompt pass@5 | Ratio | Instruction pass@1 | Instruction pass@5 | Ratio |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        ci = row["ci95"]
        lines.append("| {fixture} | {arm} | {n_seeds} | {n_prompts} | {p1} | {p5} | {pr} | {i1} | {i5} | {ir} |".format(
            fixture=row["fixture"], arm=row["arm"], n_seeds=row["n_seeds"], n_prompts=row["n_prompts"],
            p1=_fmt(row["prompt_p1"], ci.get("prompt_p1")),
            p5=_fmt(row["prompt_p5"], ci.get("prompt_p5")),
            pr=_fmt(row["prompt_ratio"], ci.get("prompt_ratio")),
            i1=_fmt(row["instruction_p1"], ci.get("instruction_p1")),
            i5=_fmt(row["instruction_p5"], ci.get("instruction_p5")),
            ir=_fmt(row["instruction_ratio"], ci.get("instruction_ratio")),
        ))
    markdown = "\n".join(lines) + "\n"
    if out:
        out.write_text(markdown, encoding="utf-8")
    return results, markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=PRIVATE_ROOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "docs/research_notes/2026-10-19_ifeval_passk_v1.md")
    ap.add_argument("--reps", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20261019)
    args = ap.parse_args()
    _, markdown = run(args.root, args.out, args.reps, args.seed)
    print(markdown, end="")


if __name__ == "__main__":
    main()
