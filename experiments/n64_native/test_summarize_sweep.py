from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from summarize_sweep import SweepSummaryError, summarize


def _run(
    root: Path,
    seed: int,
    loss: float,
    *,
    tokens: int = 8192,
    numeric_mode: str | None = "float",
) -> Path:
    path = root / f"seed-{seed}"
    path.mkdir()
    summary = {
        "candidate_id": "t64:model_candidate:v1:" + "a" * 24,
        "fidelity": "topology_faithful",
        "quality_join_eligible": False,
        "data_manifest_sha256": "b" * 64,
        "tokenizer_sha256": "c" * 64,
        "training_tokens": tokens,
        "context": 32,
        "numeric_mode": numeric_mode,
        "eval_max_targets": 512,
        "parameter_count": 54_044_032,
        "learning_rate_peak": 3e-4,
        "warmup_steps": 16,
        "steps": 256,
        "seed": seed,
        "experiment_id": f"t64:training_experiment:v1:{seed:024x}",
        "git_revision": "d" * 40,
        "checkpoint_sha256": f"{seed:064x}",
    }
    (path / "summary.json").write_text(json.dumps(summary))
    final = {
        "step": 256,
        "split": "valid",
        "training_tokens_seen": tokens,
        "tokens": 512,
        "loss_nats_per_token": loss,
        "perplexity": 1000.0,
    }
    (path / "history.jsonl").write_text(json.dumps(final) + "\n")
    return path


class SweepSummaryTests(unittest.TestCase):
    def test_summarizes_matched_seed_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = summarize([
                _run(root, 42, 6.8),
                _run(root, 43, 7.0),
                _run(root, 44, 6.9),
            ])
        self.assertEqual(result["run_count"], 3)
        self.assertAlmostEqual(
            result["final_validation_loss_nats_per_token"]["mean"], 6.9
        )
        self.assertFalse(result["quality_join_eligible"])


    def test_rejects_mismatched_numeric_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = _run(root, 42, 6.8, numeric_mode="float")
            second = _run(root, 43, 7.0, numeric_mode="recurrent_contract")
            with self.assertRaisesRegex(SweepSummaryError, "numeric_mode"):
                summarize([first, second])

    def test_rejects_mismatched_training_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = _run(root, 42, 6.8)
            second = _run(root, 43, 7.0, tokens=4096)
            with self.assertRaisesRegex(SweepSummaryError, "training_tokens"):
                summarize([first, second])


if __name__ == "__main__":
    unittest.main()
