from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from tensor64_codesign.training_experiment import (
    TrainingExperimentError,
    build_training_experiment,
)


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = json.loads(
    (ROOT / "codesign/candidates/n64-native-v1/f2/candidate.json").read_text()
)
DATASET = {
    "dataset_id": "tinystories-8k-v1",
    "manifest_sha256": "a" * 64,
}
IMPLEMENTATION = {
    "name": "mlx-f2-v1",
    "architecture_family": CANDIDATE["architecture"]["family"],
    "source_revision": "git:0123456789abcdef",
}
CANDIDATE_EXACT_IMPLEMENTATION = {
    **IMPLEMENTATION,
    "numeric_fidelity": "candidate_exact",
}


class TrainingExperimentTests(unittest.TestCase):
    def test_candidate_faithful_experiment_is_join_eligible(self):
        artifact = build_training_experiment(
            candidate=CANDIDATE,
            fidelity="candidate_faithful",
            implementation=CANDIDATE_EXACT_IMPLEMENTATION,
            dataset=DATASET,
            seed=42,
            training_tokens=1_000_000,
        )
        self.assertEqual(artifact["candidate_id"], CANDIDATE["candidate_id"])
        self.assertTrue(artifact["quality_join_eligible"])
        self.assertTrue(
            artifact["experiment_id"].startswith("t64:training_experiment:v1:")
        )


    def test_topology_faithful_can_name_candidate_but_is_not_quality_join_eligible(self):
        artifact = build_training_experiment(
            candidate=CANDIDATE,
            fidelity="topology_faithful",
            implementation=CANDIDATE_EXACT_IMPLEMENTATION,
            dataset=DATASET,
            seed=42,
            training_tokens=100_000,
        )
        self.assertEqual(artifact["candidate_id"], CANDIDATE["candidate_id"])
        self.assertFalse(artifact["quality_join_eligible"])

    def test_candidate_faithful_rejects_wrong_implementation_family(self):
        implementation = copy.deepcopy(CANDIDATE_EXACT_IMPLEMENTATION)
        implementation["architecture_family"] = "not-the-candidate"
        with self.assertRaisesRegex(
            TrainingExperimentError, "family does not match candidate"
        ):
            build_training_experiment(
                candidate=CANDIDATE,
                fidelity="candidate_faithful",
                implementation=implementation,
                dataset=DATASET,
                seed=42,
                training_tokens=1_000_000,
            )


    def test_candidate_faithful_rejects_topology_only_numerics(self):
        with self.assertRaisesRegex(
            TrainingExperimentError, "numeric_fidelity=candidate_exact"
        ):
            build_training_experiment(
                candidate=CANDIDATE,
                fidelity="candidate_faithful",
                implementation=IMPLEMENTATION,
                dataset=DATASET,
                seed=42,
                training_tokens=100_000,
            )

    def test_proxy_cannot_attach_candidate_identity(self):
        with self.assertRaisesRegex(
            TrainingExperimentError, "must not attach a candidate_id"
        ):
            build_training_experiment(
                candidate=CANDIDATE,
                fidelity="proxy_hypothesis",
                implementation=IMPLEMENTATION,
                dataset=DATASET,
                seed=42,
                training_tokens=100_000,
            )

    def test_proxy_is_not_quality_join_eligible(self):
        implementation = copy.deepcopy(IMPLEMENTATION)
        implementation["architecture_family"] = "miniature-shortconv-proxy"
        artifact = build_training_experiment(
            candidate=None,
            fidelity="proxy_hypothesis",
            implementation=implementation,
            dataset=DATASET,
            seed=7,
            training_tokens=100_000,
        )
        self.assertIsNone(artifact["candidate_id"])
        self.assertFalse(artifact["quality_join_eligible"])

    def test_experiment_id_changes_with_budget(self):
        first = build_training_experiment(
            candidate=CANDIDATE,
            fidelity="candidate_faithful",
            implementation=CANDIDATE_EXACT_IMPLEMENTATION,
            dataset=DATASET,
            seed=42,
            training_tokens=100_000,
        )
        second = build_training_experiment(
            candidate=CANDIDATE,
            fidelity="candidate_faithful",
            implementation=CANDIDATE_EXACT_IMPLEMENTATION,
            dataset=DATASET,
            seed=42,
            training_tokens=200_000,
        )
        self.assertNotEqual(first["experiment_id"], second["experiment_id"])


if __name__ == "__main__":
    unittest.main()
