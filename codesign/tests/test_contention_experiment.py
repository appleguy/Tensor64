from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.chakra_plan import build_chakra_plan
from tensor64_codesign.contention_experiment import (
    build_contention_experiment_plan,
    main as contention_main,
)
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


def pair_models() -> dict:
    return {
        "status": "partial_physical_pairwise",
        "fallback_policy": "serialize_unmeasured_or_partially_modeled_pairs",
        "pairs": {
            "cpu|pi_dma": {
                "resources": ["cpu", "pi_dma"],
                "evidence_status": "unmeasured",
                "policy": "conservative_serialize_unmeasured",
            },
            "cpu|sp_dma": {
                "resources": ["cpu", "sp_dma"],
                "evidence_status": "physical_measured",
                "policy": "physical_serialize",
                "level_count": 3,
            },
            "pi_dma|sp_dma": {
                "resources": ["pi_dma", "sp_dma"],
                "evidence_status": "physical_measured",
                "policy": "physical_concurrent_slowdown",
                "level_count": 2,
                "duration_multiplier_estimate": {
                    "pi_dma": {"numerator": 1, "denominator": 1},
                    "sp_dma": {"numerator": 1, "denominator": 1},
                },
                "duration_multiplier_upper": {
                    "pi_dma": {"numerator": 101, "denominator": 100},
                    "sp_dma": {"numerator": 103, "denominator": 100},
                },
            },
        },
    }


class ContentionExperimentPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        bundle = write_timeloop_bundle(pack_path=PACK, output_dir=root / "mapping")
        cls.plans = [
            build_chakra_plan(bundle, candidate["candidate_id"])
            for candidate in bundle["candidates"]
        ]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_current_candidates_require_only_cpu_pi_experiment(self):
        artifact = build_contention_experiment_plan(self.plans, pair_models())
        self.assertEqual(artifact["status"], "physical_experiment_required")
        self.assertEqual(len(artifact["recommended_experiments"]), 1)
        experiment = artifact["recommended_experiments"][0]
        self.assertEqual(experiment["pair_key"], "cpu|pi_dma")
        self.assertEqual(experiment["candidate_count"], 5)
        self.assertEqual(experiment["opportunity_count"], 5)
        self.assertEqual(
            artifact["higher_order_candidate_overlap"],
            {"count": 0, "cases": [], "experiment_required": False},
        )

        contract = experiment["measurement_contract"]
        self.assertEqual(
            contract["candidate_event_pair"],
            {
                "cpu": ["CPU_ACTIVATION_QUANTIZATION"],
                "pi_dma": ["PI_SLAB_FETCH"],
            },
        )
        self.assertEqual(
            contract["modes_per_level"],
            ["cpu_only", "pi_only", "cpu_plus_pi"],
        )
        self.assertEqual(contract["minimum_samples_per_mode"], 3)
        self.assertEqual(
            contract["required_normalized_measurements"]["cpu_plus_pi"],
            [
                "cpu_compute_observed_ticks",
                "pi_issue_to_observed_completion_ticks",
                "wall_ticks",
            ],
        )
        self.assertEqual(
            contract["production_levels"],
            [
                {
                    "level": 0,
                    "priority": "candidate_exact",
                    "cpu_feature_kind": "bytes_rw",
                    "cpu_feature_value": 3104,
                    "pi_bytes": 221184,
                    "pi_rdram_mod_16": 0,
                }
            ],
        )
        self.assertEqual(
            [row["pi_bytes"] for row in contract["optional_robustness_levels"]],
            [110592, 442368],
        )

    def test_resolved_cpu_pi_removes_physical_experiment_requirement(self):
        resolved = copy.deepcopy(pair_models())
        resolved["status"] = "physical_pairwise_complete"
        resolved["pairs"]["cpu|pi_dma"] = {
            "resources": ["cpu", "pi_dma"],
            "evidence_status": "physical_measured",
            "policy": "physical_concurrent_slowdown",
            "level_count": 1,
            "duration_multiplier_estimate": {
                "cpu": {"numerator": 1, "denominator": 1},
                "pi_dma": {"numerator": 1, "denominator": 1},
            },
            "duration_multiplier_upper": {
                "cpu": {"numerator": 1, "denominator": 1},
                "pi_dma": {"numerator": 1, "denominator": 1},
            },
        }
        artifact = build_contention_experiment_plan(self.plans, resolved)
        self.assertEqual(
            artifact["status"], "scheduler_contention_sufficient_for_candidates"
        )
        self.assertEqual(artifact["recommended_experiments"], [])

    def test_unresolved_pair_without_dag_overlap_is_not_promoted(self):
        models = copy.deepcopy(pair_models())
        models["pairs"]["cpu|sp_dma"] = {
            "resources": ["cpu", "sp_dma"],
            "evidence_status": "physical_measured",
            "policy": "conservative_serialize_partial_overlap_unmodeled",
            "level_count": 3,
        }
        artifact = build_contention_experiment_plan(self.plans, models)
        self.assertEqual(
            [row["pair_key"] for row in artifact["recommended_experiments"]],
            ["cpu|pi_dma"],
        )
        self.assertEqual(
            artifact["unresolved_pairs_without_candidate_overlap"],
            ["cpu|sp_dma"],
        )

    def test_cli_writes_same_candidate_relevance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_paths = []
            for index, plan in enumerate(self.plans):
                path = root / f"plan-{index}.json"
                path.write_text(json.dumps(plan), encoding="utf-8")
                plan_paths.append(path)
            models_path = root / "pair-models.json"
            models_path.write_text(
                json.dumps({"scheduler_pair_models": pair_models()}),
                encoding="utf-8",
            )
            output = root / "experiment.json"
            args = []
            for path in plan_paths:
                args.extend(["--plan", str(path)])
            args.extend(
                [
                    "--pair-models",
                    str(models_path),
                    "--output",
                    str(output),
                ]
            )
            with redirect_stdout(io.StringIO()):
                result = contention_main(args)
            artifact = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(
            [row["pair_key"] for row in artifact["recommended_experiments"]],
            ["cpu|pi_dma"],
        )


if __name__ == "__main__":
    unittest.main()
