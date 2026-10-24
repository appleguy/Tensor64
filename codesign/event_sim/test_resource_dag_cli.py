"""No-hardware, no-calibration tests for generic Tick resource CLI."""
import json
import tempfile
import unittest
from pathlib import Path

from .resource_dag_cli import evaluate_spec, main


class GenericCLI(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "schema": "tick.resource-dag.v1",
            "name": "tiny life scheduling proof",
            "evidence": "SIM-UNVALIDATED",
            "ticks_per_second": 46_875_000,
            "capacities": {"cpu": 1, "rsp": 1, "sp_dma": 1, "rdram": 1},
            "tasks": [
                {"name": "pack", "ticks": 40, "resources": ["cpu"]},
                {"name": "dma_in", "ticks": 15,
                 "resources": ["sp_dma", "rdram"], "depends_on": ["pack"]},
                {"name": "vec", "ticks": 100,
                 "resources": ["rsp"], "depends_on": ["dma_in"]},
                {"name": "dma_out", "ticks": 15,
                 "resources": ["sp_dma", "rdram"], "depends_on": ["vec"]},
                {"name": "scatter", "ticks": 30,
                 "resources": ["cpu"], "depends_on": ["dma_out"]},
            ],
            "assumptions": ["Synthetic timings for API proof. Not physical N64."],
        }

    def test_round_trip_and_metadata(self):
        summary, trace = evaluate_spec(self.spec)
        self.assertEqual(summary["makespan_ticks"], 200)
        self.assertEqual(summary["evidence"], "SIM-UNVALIDATED")
        self.assertEqual(summary["task_spans"][2]["start"], 55)
        self.assertEqual(summary["resource_busy_ticks"]["rdram"], 30)
        self.assertEqual(trace["metadata"]["provenance"], "SIM-UNVALIDATED")
        self.assertIn("Synthetic timings", summary["assumptions"][0])
        json.dumps(summary)
        json.dumps(trace)

    def test_spoofed_physical_evidence_rejected(self):
        self.spec["evidence"] = "MEASURED-PHYS"
        with self.assertRaises(ValueError):
            evaluate_spec(self.spec)

    def test_schema_rejected(self):
        self.spec["schema"] = "tick.legacy"
        with self.assertRaises(ValueError):
            evaluate_spec(self.spec)

    def test_json_cli_refuses_output_overwrite(self):
        import sys
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            src = p / "spec.json"
            out = p / "result"
            src.write_text(json.dumps(self.spec))
            old = sys.argv
            try:
                sys.argv = ["resource_dag_cli", "--spec", str(src),
                            "--out", str(out)]
                main()
                self.assertTrue((out / "schedule.json").exists())
                self.assertTrue((out / "trace.json").exists())
                with self.assertRaises(SystemExit):
                    main()
            finally:
                sys.argv = old


if __name__ == "__main__":
    unittest.main()
