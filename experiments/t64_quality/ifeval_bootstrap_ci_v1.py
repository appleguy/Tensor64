#!/usr/bin/env python3
"""Prompt-cluster bootstrap CIs for IFEval-lite/ext generation receipts."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import ifeval_lite_v1 as L

DEFAULT_FIXTURE = Path(__file__).with_name("ifeval_en_lite_120_v1.jsonl")
DEFAULT_EXT_FIXTURE = Path(__file__).with_name("ifeval_en_ext_v1.jsonl")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_fixture(path: Path):
    items = read_jsonl(path)
    by_id = {item["id"]: item for item in items}
    if len(by_id) != len(items):
        raise ValueError(f"duplicate fixture ids in {path}")
    return items, by_id


def fixture_sha256_variants(path: Path):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {hashlib.sha256(data).hexdigest() for data in (raw, lf, crlf)}


@dataclass
class SeedScores:
    seed: int
    prompt_strict: dict[str, bool]
    instruction_pass: dict[str, int]
    instruction_total: dict[str, int]


def score_seed(generations_path: Path, fixture_by_id: dict[str, dict], fixture_sha_by_id=None):
    receipt_path = generations_path.with_name("receipt.json")
    if not receipt_path.is_file():
        raise ValueError(f"missing receipt: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    records = read_jsonl(generations_path)
    if not records:
        raise ValueError(f"empty generations file: {generations_path}")
    ids = [row.get("id") for row in records]
    if None in ids or len(set(ids)) != len(ids):
        raise ValueError(f"missing or duplicate generation ids: {generations_path}")
    unknown = sorted(set(ids) - set(fixture_by_id))
    if unknown:
        raise ValueError(f"generation ids missing from fixture {generations_path}: {unknown[:5]}")
    if fixture_sha_by_id is not None:
        expected_variants = {tuple(sorted(fixture_sha_by_id[row_id])) for row_id in ids}
        if len(expected_variants) != 1:
            raise ValueError(f"generations span multiple fixture files: {generations_path}")
        expected_shas = set(next(iter(expected_variants)))
        actual_sha = receipt.get("fixture_sha256", "").lower()
        if actual_sha not in expected_shas:
            raise ValueError(f"fixture SHA mismatch for {generations_path}: {actual_sha} not in {sorted(expected_shas)}")

    prompt_strict, instruction_pass, instruction_total = {}, {}, {}
    items, responses = [], []
    for row in records:
        item = fixture_by_id[row["id"]]
        if row.get("prompt") != item["prompt"]:
            raise ValueError(f"prompt mismatch for {row['id']} in {generations_path}")
        if row.get("instruction_id_list") != item["instruction_id_list"]:
            raise ValueError(f"instruction ids mismatch for {row['id']} in {generations_path}")
        response = row.get("continuation")
        if not isinstance(response, str):
            raise ValueError(f"missing continuation for {row['id']} in {generations_path}")
        scored = L.score(item, response)
        prompt_strict[row["id"]] = bool(scored["strict"]) and all(scored["strict"])
        instruction_pass[row["id"]] = sum(scored["strict"])
        instruction_total[row["id"]] = len(scored["strict"])
        items.append(item)
        responses.append(response)

    recomputed = L.summarize(items, responses)["prompt_strict"]
    expected = receipt.get("result", {}).get("prompt_strict")
    if expected is None or recomputed != float(expected):
        raise ValueError(f"prompt-strict receipt mismatch for {generations_path}: {recomputed} != {expected}")
    if receipt.get("n_prompts", len(records)) != len(records):
        raise ValueError(f"receipt prompt-count mismatch for {generations_path}")
    if "seed" not in receipt:
        raise ValueError(f"receipt is missing seed: {receipt_path}")
    return SeedScores(int(receipt["seed"]), prompt_strict, instruction_pass, instruction_total)


@dataclass
class ArmScores:
    name: str
    seeds: list[SeedScores]
    prompt_ids: list[str]
    prompt_means: dict[str, float]
    instruction_rates: dict[str, float]
    instruction_weights: dict[str, int]
    report: dict


def _percentile(values: list[float], p: float):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _ci(values: list[float]):
    return [_percentile(values, 0.025), _percentile(values, 0.975)]


def _bootstrap_arm(prompt_ids, prompt_means, instruction_pass, instruction_total, reps, rng):
    prompt_draws, instruction_draws = [], []
    for _ in range(reps):
        draw = [rng.choice(prompt_ids) for _ in prompt_ids]
        prompt_draws.append(sum(prompt_means[p] for p in draw) / len(draw))
        successes = sum(instruction_pass[p] for p in draw)
        total = sum(instruction_total[p] for p in draw)
        instruction_draws.append(successes / total)
    return _ci(prompt_draws), _ci(instruction_draws)


def analyze_arm(name: str, paths: list[Path], fixture_by_id: dict[str, dict], reps=10_000, rng=None,
                fixture_sha_by_id=None):
    if not paths:
        raise ValueError(f"arm {name} has no generation files")
    by_seed = {}
    for path in paths:
        part = score_seed(path, fixture_by_id, fixture_sha_by_id)
        current = by_seed.get(part.seed)
        if current is None:
            by_seed[part.seed] = part
            continue
        overlap = set(current.prompt_strict) & set(part.prompt_strict)
        if overlap:
            raise ValueError(f"arm {name} seed {part.seed} has duplicate prompts: {sorted(overlap)[:5]}")
        current.prompt_strict.update(part.prompt_strict)
        current.instruction_pass.update(part.instruction_pass)
        current.instruction_total.update(part.instruction_total)
    seeds = sorted(by_seed.values(), key=lambda x: x.seed)
    seed_ids = [item.seed for item in seeds]
    if len(set(seed_ids)) != len(seed_ids):
        raise ValueError(f"arm {name} has duplicate seed receipts: {seed_ids}")
    prompt_ids = sorted(seeds[0].prompt_strict)
    expected_ids = set(prompt_ids)
    for seed in seeds[1:]:
        if set(seed.prompt_strict) != expected_ids:
            raise ValueError(f"arm {name} seeds do not cover the same prompt ids")

    prompt_means = {p: sum(seed.prompt_strict[p] for seed in seeds) / len(seeds) for p in prompt_ids}
    instruction_pass = {p: sum(seed.instruction_pass[p] for seed in seeds) for p in prompt_ids}
    instruction_total = {p: sum(seed.instruction_total[p] for seed in seeds) for p in prompt_ids}
    instruction_rates = {p: instruction_pass[p] / instruction_total[p] for p in prompt_ids}
    instruction_weights = {p: len(fixture_by_id[p]["instruction_id_list"]) for p in prompt_ids}

    prompt_mean = sum(prompt_means.values()) / len(prompt_ids)
    instruction_mean = sum(instruction_pass.values()) / sum(instruction_total.values())
    if rng is None:
        rng = random.Random(20261019)
    prompt_ci, instruction_ci = _bootstrap_arm(
        prompt_ids, prompt_means, instruction_pass, instruction_total, reps, rng,
    )

    seed_prompt, seed_instruction = {}, {}
    for seed in seeds:
        seed_prompt[str(seed.seed)] = sum(seed.prompt_strict.values()) / len(prompt_ids)
        seed_instruction[str(seed.seed)] = sum(seed.instruction_pass.values()) / sum(seed.instruction_total.values())
    report = {
        "n_seeds": len(seeds), "seeds": seed_ids, "n_prompts": len(prompt_ids),
        "prompt_strict": {"mean": prompt_mean, "ci95": prompt_ci},
        "instruction_strict": {"mean": instruction_mean, "ci95": instruction_ci},
        "seed_spread": {
            "prompt_strict": {"min": min(seed_prompt.values()), "max": max(seed_prompt.values()), "by_seed": seed_prompt},
            "instruction_strict": {"min": min(seed_instruction.values()), "max": max(seed_instruction.values()), "by_seed": seed_instruction},
        },
    }
    return ArmScores(name, seeds, prompt_ids, prompt_means, instruction_rates, instruction_weights, report)


def analyze_pair(a: ArmScores, b: ArmScores, reps=10_000, rng=None):
    shared = sorted(set(a.prompt_ids) & set(b.prompt_ids))
    if not shared:
        raise ValueError(f"arms {a.name} and {b.name} have no shared prompts")
    if rng is None:
        rng = random.Random(20261019)
    prompt_delta = {p: a.prompt_means[p] - b.prompt_means[p] for p in shared}
    weights = {p: a.instruction_weights[p] for p in shared}
    if any(a.instruction_weights[p] != b.instruction_weights[p] for p in shared):
        raise ValueError(f"arms {a.name} and {b.name} have different instruction counts on shared prompts")
    instruction_delta = {p: a.instruction_rates[p] - b.instruction_rates[p] for p in shared}
    prompt_draws, instruction_draws = [], []
    for _ in range(reps):
        draw = [rng.choice(shared) for _ in shared]
        prompt_draws.append(sum(prompt_delta[p] for p in draw) / len(draw))
        denominator = sum(weights[p] for p in draw)
        instruction_draws.append(sum(weights[p] * instruction_delta[p] for p in draw) / denominator)
    prompt_point = sum(prompt_delta.values()) / len(shared)
    weight_total = sum(weights.values())
    instruction_point = sum(weights[p] * instruction_delta[p] for p in shared) / weight_total
    return {
        "a": a.name, "b": b.name, "n_shared_prompts": len(shared),
        "prompt_strict": {"mean_difference": prompt_point, "ci95": _ci(prompt_draws),
                           "p_difference_le_zero": sum(v <= 0 for v in prompt_draws) / reps},
        "instruction_strict": {"mean_difference": instruction_point, "ci95": _ci(instruction_draws),
                               "p_difference_le_zero": sum(v <= 0 for v in instruction_draws) / reps},
    }


def sample_variance(values: list[float]):
    if len(values) < 2:
        return 0.0
    mean = statistics.mean(values)
    return sum((x - mean) ** 2 for x in values) / (len(values) - 1)


def gate_thresholds(arms: list[ArmScores], n_lite: int, n_ext: int):
    five_seed = [arm for arm in arms if len(arm.seeds) == 5]
    if not five_seed:
        return {"status": "unavailable: no arm has five seeds"}
    variances = {arm.name: sample_variance(list(arm.prompt_means.values())) for arm in five_seed}
    variance = statistics.mean(variances.values())

    def minimum_mean(n):
        return 0.15 + 1.96 * (variance / n) ** 0.5

    return {
        "method": "normal lower-bound approximation, 0.15 + 1.96 * sqrt(pooled five-seed prompt variance / n)",
        "five_seed_arms_for_variance": [arm.name for arm in five_seed],
        "per_arm_prompt_variance": variances,
        "pooled_prompt_variance": variance,
        "n_lite": n_lite,
        "n_ext": n_ext,
        "n_lite_plus_ext": n_lite + n_ext,
        "minimum_true_prompt_strict_mean": {
            str(n_lite): minimum_mean(n_lite),
            str(n_lite + n_ext): minimum_mean(n_lite + n_ext),
        },
    }


def _arm_arg(value: str):
    if "=" not in value:
        raise argparse.ArgumentTypeError("arm must be ARM=GENERATIONS.jsonl[,GENERATIONS.jsonl...]")
    name, raw_paths = value.split("=", 1)
    paths = [Path(p) for p in raw_paths.split(",") if p]
    if not name or not paths:
        raise argparse.ArgumentTypeError("arm needs a name and at least one generations file")
    return name, paths


def run(groups, fixture_path: Path, ext_fixture_path: Path, output_path: Path, reps=10_000,
        rng_seed=20261019, pool_ext=False):
    fixture, fixture_by_id = load_fixture(fixture_path)
    fixture_shas = fixture_sha256_variants(fixture_path)
    fixture_sha = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    fixture_sha_by_id = {item_id: fixture_shas for item_id in fixture_by_id}
    fixtures = [{"path": str(fixture_path.resolve()), "sha256": fixture_sha,
                 "sha256_lf": hashlib.sha256(fixture_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                 "sha256_crlf": hashlib.sha256(fixture_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()}]
    if pool_ext:
        ext_fixture, ext_by_id = load_fixture(ext_fixture_path)
        overlap = set(fixture_by_id) & set(ext_by_id)
        if overlap:
            raise ValueError(f"fixture ids overlap: {sorted(overlap)[:5]}")
        ext_sha = hashlib.sha256(ext_fixture_path.read_bytes()).hexdigest()
        ext_shas = fixture_sha256_variants(ext_fixture_path)
        fixture_by_id.update(ext_by_id)
        fixture_sha_by_id.update({item_id: ext_shas for item_id in ext_by_id})
        ext_raw = ext_fixture_path.read_bytes()
        ext_lf = ext_raw.replace(b"\r\n", b"\n")
        fixtures.append({"path": str(ext_fixture_path.resolve()), "sha256": ext_sha,
                         "sha256_lf": hashlib.sha256(ext_lf).hexdigest(),
                         "sha256_crlf": hashlib.sha256(ext_lf.replace(b"\n", b"\r\n")).hexdigest()})
    rng = random.Random(rng_seed)
    arms = [analyze_arm(name, paths, fixture_by_id, reps, rng, fixture_sha_by_id) for name, paths in groups]
    pairs = [analyze_pair(a, b, reps, rng) for a, b in itertools.combinations(arms, 2)]
    ext_count = len(read_jsonl(ext_fixture_path)) if ext_fixture_path.is_file() else 0
    lite_count = len(read_jsonl(DEFAULT_FIXTURE)) if DEFAULT_FIXTURE.is_file() else 0
    result = {
        "schema": "t64-ifeval-prompt-bootstrap-ci-v1", "fixture_path": str(fixture_path.resolve()),
        "fixture_sha256": fixture_sha, "fixtures": fixtures, "pool_ext": pool_ext,
        "bootstrap_resamples": reps, "rng_seed": rng_seed,
        "arms": {arm.name: arm.report for arm in arms}, "paired_differences": pairs,
        "gate_thresholds": gate_thresholds(arms, lite_count, ext_count),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text(to_markdown(result), encoding="utf-8")
    return result, markdown_path


def _fmt(value):
    return f"{value:.4f}"


def to_markdown(result):
    lines = [
        "# IFEval prompt-bootstrap results",
        "",
        "Fixtures:",
    ]
    for fixture in result.get("fixtures", [{"path": result["fixture_path"], "sha256": result["fixture_sha256"]}]):
        lines.append(f"- `{fixture['path']}` (SHA-256 `{fixture['sha256']}`)")
    lines.extend([
        f"Bootstrap: {result['bootstrap_resamples']:,} prompt resamples; RNG seed {result['rng_seed']}",
        "",
        "| Arm | Seeds | Prompts | Prompt-strict mean (95% CI) | Instruction-strict mean (95% CI) | Seed prompt-strict min–max | Seed instruction-strict min–max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, arm in result["arms"].items():
        ps, ins, spread = arm["prompt_strict"], arm["instruction_strict"], arm["seed_spread"]
        lines.append(
            f"| {name} | {len(arm['seeds'])} | {arm['n_prompts']} | {_fmt(ps['mean'])} ({_fmt(ps['ci95'][0])}, {_fmt(ps['ci95'][1])}) "
            f"| {_fmt(ins['mean'])} ({_fmt(ins['ci95'][0])}, {_fmt(ins['ci95'][1])}) "
            f"| {_fmt(spread['prompt_strict']['min'])}–{_fmt(spread['prompt_strict']['max'])} "
            f"| {_fmt(spread['instruction_strict']['min'])}–{_fmt(spread['instruction_strict']['max'])} |"
        )
    lines.extend([
        "", "## Paired arm differences", "",
        "Positive differences favor A. `P(diff ≤ 0)` is the paired bootstrap probability.", "",
        "| A | B | Shared prompts | Prompt-strict A−B (95% CI) | P(diff ≤ 0) | Instruction-strict A−B (95% CI) | P(diff ≤ 0) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for pair in result["paired_differences"]:
        ps, ins = pair["prompt_strict"], pair["instruction_strict"]
        lines.append(
            f"| {pair['a']} | {pair['b']} | {pair['n_shared_prompts']} "
            f"| {_fmt(ps['mean_difference'])} ({_fmt(ps['ci95'][0])}, {_fmt(ps['ci95'][1])}) | {_fmt(ps['p_difference_le_zero'])} "
            f"| {_fmt(ins['mean_difference'])} ({_fmt(ins['ci95'][0])}, {_fmt(ins['ci95'][1])}) | {_fmt(ins['p_difference_le_zero'])} |"
        )
    gate = result["gate_thresholds"]
    lines.extend(["", "## Prompt-strict gate mean", ""])
    if "minimum_true_prompt_strict_mean" in gate:
        n120 = gate["minimum_true_prompt_strict_mean"][str(gate["n_lite"])]
        nall = gate["minimum_true_prompt_strict_mean"][str(gate["n_lite_plus_ext"])]
        lines.append(
            f"Using pooled five-seed prompt variance `{gate['pooled_prompt_variance']:.6f}`, the approximate true mean must be "
            f"{_fmt(n120)} at n={gate['n_lite']} and {_fmt(nall)} at n={gate['n_lite_plus_ext']} "
            f"(ext n={gate['n_ext']}) for the normal-approximation lower 95% bound to exceed 0.15."
        )
    else:
        lines.append(gate["status"])
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", type=_arm_arg, required=True,
                    metavar="ARM=GENERATIONS.jsonl[,GENERATIONS.jsonl...]")
    ap.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    ap.add_argument("--ext-fixture", type=Path, default=DEFAULT_EXT_FIXTURE)
    ap.add_argument("--pool-ext", action="store_true", help="pool --fixture prompts with --ext-fixture prompts")
    ap.add_argument("--output", type=Path, required=True,
                    help="JSON output path; a Markdown table is written beside it")
    ap.add_argument("--bootstrap-resamples", type=int, default=10_000)
    ap.add_argument("--rng-seed", type=int, default=20261019)
    args = ap.parse_args()
    if args.bootstrap_resamples <= 0:
        ap.error("--bootstrap-resamples must be positive")
    groups, seen = [], set()
    for name, paths in args.arm:
        if name in seen:
            ap.error(f"arm {name} specified more than once")
        seen.add(name)
        groups.append((name, paths))
    result, markdown_path = run(groups, args.fixture, args.ext_fixture, args.output,
                                args.bootstrap_resamples, args.rng_seed, pool_ext=args.pool_ext)
    print(json.dumps({"arms": list(result["arms"]), "paired_comparisons": len(result["paired_differences"]),
                      "json": str(args.output), "markdown": str(markdown_path)}))


if __name__ == "__main__":
    main()
