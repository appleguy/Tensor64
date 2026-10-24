import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.cloud_probe.ops import q16_train_smoke_pod as pod


def gpu(gid, price, memory, cuda="12.8", available=True):
    return {"id": gid, "community": True, "availability": "AVAILABLE" if available else "NONE",
            "memory": memory, "price": {"community": price},
            "cudaVersions": [{"version": cuda, "available": True}]}


class PodDriverTests(unittest.TestCase):
    def test_authority_missing_exits(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "ledger.md"
            ledger.write_text("selector removed")
            with self.assertRaisesRegex(RuntimeError, "authority option text"):
                pod.check_authority(ledger, Path(td) / "spend.json")
            with patch.object(pod, "LEDGER", ledger), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pod.main(["--dry-run"]), 2)

    def test_budget_precheck_reserves_full_three_hours(self):
        self.assertTrue(pod.precreate_budget_ok(3.0, 1.0))
        self.assertFalse(pod.precreate_budget_ok(3.01, 1.0))
        self.assertFalse(pod.precreate_budget_ok(0.0, 1.01))

    def test_card_picker_filters_price_vram_cuda_and_used_card(self):
        cat = {"gpus": [gpu("cheap-low-vram", .10, 16), gpu("old-cuda", .11, 48, "12.4"),
                         gpu("too-expensive", 1.01, 48), gpu("used", .20, 24), gpu("good", .30, 24)]}
        self.assertEqual(pod.pick_card(cat, {"used"})[:2], ("good", .30))
        self.assertIsNone(pod.pick_card(cat, {"used", "good"}))

    def test_live_precreate_refuses_reusing_card_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            record = {"total_usd": 0, "used_gpu_ids": ["cardA"], "runs": [{"card_index": 1, "gpu_id": "cardA", "ok": True}]}
            class FakeApi:
                created = False
                def catalog(self):
                    return 200, {"gpus": [gpu("cardA", .20, 24)]}
                def call(self, *args):
                    self.created = True
                    raise AssertionError("pod create must not happen")
            api = FakeApi()
            with patch.object(pod, "load_spend", return_value=record), \
                 patch.object(pod, "build_bundle", return_value=(root / "bundle", {})), \
                 patch.object(pod, "build_data_manifest", return_value=({}, root / "tokenizer.json")):
                with self.assertRaisesRegex(RuntimeError, "no in-stock unused qualifying card"):
                    pod.run_live(2, api=api)
            self.assertFalse(api.created)

    def test_dry_run_never_constructs_api_or_creates_pod(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = {"train_0000.bin": {"path": "/fake/train", "sha256": "a", "bytes": 3}}
            with patch.object(pod, "build_bundle", return_value=(root / "bundle.tar", {"x.py": "abc"})), \
                 patch.object(pod, "build_data_manifest", return_value=(files, Path("/fake/tokenizer.json"))), \
                 patch.object(pod, "WORK", root), \
                 patch.object(pod, "load_spend", return_value={"total_usd": 0, "used_gpu_ids": [], "runs": []}), \
                 patch.object(pod.cw, "Api", side_effect=AssertionError("dry-run must not construct API client")):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    result = pod.dry_run()
            printed = json.loads(output.getvalue())
            self.assertTrue(result["nothing_created"] and printed["nothing_created"])
            self.assertIn("--log-every 10", printed["exact_remote_command"])

    def test_bundle_import_closure_includes_hybrid_imports(self):
        files = {p.name for p in pod.local_import_closure()}
        self.assertTrue({"train_t64cs.py", "t64cs_hybrid.py", "moe_lookahead.py", "model.py"} <= files)

    def test_delete_runs_when_post_create_probe_raises(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            results = root / "results"
            results.mkdir()
            (results / "README.md").write_text("Temporary fake-API deletion test output.\n")
            record = {"total_usd": 0, "used_gpu_ids": [], "runs": []}
            class FakeApi:
                deleted = False
                def catalog(self):
                    return 200, {"gpus": [gpu("cardA", .20, 24)]}
                def call(self, method, path, body=None):
                    self.assert_post = method == "POST"
                    return 201, {"id": "pod-1"}
                def pod(self, pid):
                    return 200, {"id": pid, "status": "RUNNING", "cudaVersion": "12.8", "ssh": {"direct": {"host": "host", "port": 22}}}
                def delete(self, pid):
                    self.deleted = True
                    return 200, {}
                def pods(self):
                    return 200, []
            api = FakeApi()
            with patch.object(pod, "load_spend", return_value=record), \
                 patch.object(pod, "build_bundle", return_value=(root / "bundle", {})), \
                 patch.object(pod, "build_data_manifest", return_value=({}, root / "tokenizer.json")), \
                 patch.object(pod, "add_spend"), patch.object(pod, "RESULTS", results), \
                 patch.object(pod.q9b, "host_identity", side_effect=RuntimeError("probe exploded")):
                with self.assertRaisesRegex(RuntimeError, "probe exploded"):
                    pod.run_live(1, api=api)
            self.assertTrue(api.deleted)
            report = next(results.glob("card1-*.json"))
            self.assertTrue(json.loads(report.read_text())["deleted_and_absent"])


if __name__ == "__main__":
    unittest.main()
