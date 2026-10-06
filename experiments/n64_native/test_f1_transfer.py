from __future__ import annotations

import json
from pathlib import Path
import unittest

from f1_transfer import (
    F1TransferPlan,
    SOURCE_REVISION,
    TARGET_TO_SOURCE_LAYERS,
    build_topology_training_experiment,
    source_conv_channels,
    source_mamba_projection_rows,
    transfer_spec,
)


class F1TransferTests(unittest.TestCase):
    def test_depth_map_is_endpoint_preserving_and_deterministic(self):
        self.assertEqual(
            TARGET_TO_SOURCE_LAYERS,
            (0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23),
        )
        F1TransferPlan().validate()

    def test_mamba_projection_slice_matches_target_geometry(self):
        rows = source_mamba_projection_rows()
        self.assertEqual(len(rows), 1104)
        self.assertEqual(len(set(rows)), 1104)
        self.assertEqual(rows[:512], tuple(range(512)))
        self.assertEqual(rows[512:1024], tuple(range(768, 1280)))
        self.assertEqual(rows[-16:], tuple(range(1664, 1680)))

    def test_conv_slice_matches_x_b_c_partition(self):
        channels = source_conv_channels()
        self.assertEqual(len(channels), 576)
        self.assertEqual(channels[:512], tuple(range(512)))
        self.assertEqual(channels[512:544], tuple(range(768, 800)))
        self.assertEqual(channels[544:], tuple(range(832, 864)))

    def test_transfer_spec_is_fail_closed_for_quality(self):
        spec = transfer_spec()
        self.assertEqual(spec["source"]["revision"], SOURCE_REVISION)
        self.assertEqual(spec["target"]["head_rank"], 128)
        self.assertEqual(spec["numeric_fidelity"], "topology_float")
        self.assertFalse(spec["quality_join_eligible"])
        self.assertEqual(
            spec["output_head"]["method"],
            "truncated_svd_rank_128_of_tied_embedding",
        )

    def test_committed_transfer_spec_matches_executable_contract(self):
        root = Path(__file__).resolve().parents[2]
        committed = json.loads(
            (
                root
                / "codesign/candidates/n64-native-v1/f1/transfer_spec.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(committed, transfer_spec())

    def test_topology_training_provenance_is_not_quality_join_eligible(self):
        root = Path(__file__).resolve().parents[2]
        candidate = json.loads(
            (root / "codesign/candidates/n64-native-v1/f1/candidate.json").read_text(
                encoding="utf-8"
            )
        )
        artifact = build_topology_training_experiment(
            candidate=candidate,
            dataset={
                "dataset_id": "unit-test-dataset",
                "manifest_sha256": "a" * 64,
            },
            seed=42,
            training_tokens=1024,
            source_revision="git:deadbeef",
        )
        self.assertEqual(artifact["fidelity"], "topology_faithful")
        self.assertEqual(
            artifact["implementation"]["numeric_fidelity"], "topology_float"
        )
        self.assertFalse(artifact["quality_join_eligible"])
        self.assertEqual(artifact["candidate_id"], candidate["candidate_id"])


if __name__ == "__main__":
    unittest.main()
