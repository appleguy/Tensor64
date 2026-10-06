#!/usr/bin/env python3
"""Validate and summarize a controlled Tensor64 training sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


MATCH_FIELDS = (
    "candidate_id",
    "fidelity",
    "quality_join_eligible",
    "data_manifest_sha256",
    "tokenizer_sha256",
    "training_tokens",
    "context",
    "numeric_mode",
    "eval_max_targets",
    "parameter_count",
    "learning_rate_peak",
    "warmup_steps",
)


class SweepSummaryError(ValueError):
    pass


def _final_validation(run_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matches = [
        row
        for row in rows
        if row.get("split") == "valid" and row.get("step") == summary["steps"]
    ]
    if len(matches) != 1:
        raise SweepSummaryError(
            f"{run_dir}: expected exactly one final validation row"
        )
    row = matches[0]
    if row.get("training_tokens_seen") != summary["training_tokens"]:
        raise SweepSummaryError(f"{run_dir}: final validation token budget mismatch")
    if row.get("tokens") != summary["eval_max_targets"]:
        raise SweepSummaryError(f"{run_dir}: final validation target budget mismatch")
    return row


def summarize(run_dirs: list[Path]) -> dict[str, Any]:
    if len(run_dirs) < 2:
        raise SweepSummaryError("controlled sweep requires at least two runs")
    summaries = [
        json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        for run_dir in run_dirs
    ]
    baseline = summaries[0]
    for field in MATCH_FIELDS:
        expected = baseline.get(field)
        for run_dir, summary in zip(run_dirs[1:], summaries[1:], strict=True):
            if summary.get(field) != expected:
                raise SweepSummaryError(
                    f"{run_dir}: sweep field {field!r} differs from first run"
                )
    seeds = [summary["seed"] for summary in summaries]
    if len(set(seeds)) != len(seeds):
        raise SweepSummaryError("controlled sweep requires distinct seeds")

    runs = []
    losses = []
    perplexities = []
    for run_dir, summary in zip(run_dirs, summaries, strict=True):
        final = _final_validation(run_dir, summary)
        loss = float(final["loss_nats_per_token"])
        perplexity = float(final["perplexity"])
        losses.append(loss)
        perplexities.append(perplexity)
        runs.append({
            "run_dir": str(run_dir),
            "experiment_id": summary["experiment_id"],
            "seed": summary["seed"],
            "git_revision": summary["git_revision"],
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "final_validation": final,
        })

    return {
        "artifact_kind": "tensor64_training_sweep_summary",
        "schema_version": 1,
        "candidate_id": baseline["candidate_id"],
        "fidelity": baseline["fidelity"],
        "quality_join_eligible": baseline["quality_join_eligible"],
        "data_manifest_sha256": baseline["data_manifest_sha256"],
        "tokenizer_sha256": baseline["tokenizer_sha256"],
        "training_tokens_per_run": baseline["training_tokens"],
        "context": baseline["context"],
        "numeric_mode": baseline.get("numeric_mode"),
        "eval_max_targets": baseline["eval_max_targets"],
        "parameter_count": baseline["parameter_count"],
        "run_count": len(runs),
        "seeds": seeds,
        "final_validation_loss_nats_per_token": {
            "mean": mean(losses),
            "population_stddev": pstdev(losses),
            "minimum": min(losses),
            "maximum": max(losses),
        },
        "final_validation_perplexity": {
            "mean": mean(perplexities),
            "population_stddev": pstdev(perplexities),
            "minimum": min(perplexities),
            "maximum": max(perplexities),
        },
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize([path.expanduser().resolve() for path in args.run_dir])
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output),
        "run_count": result["run_count"],
        "candidate_id": result["candidate_id"],
        "quality_join_eligible": result["quality_join_eligible"],
        "loss_mean": result["final_validation_loss_nats_per_token"]["mean"],
        "loss_population_stddev": (
            result["final_validation_loss_nats_per_token"]["population_stddev"]
        ),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
