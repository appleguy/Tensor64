from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensor64_codesign.rev4_evidence import Rev4EvidenceError, build_rev4_evidence
from tensor64_codesign.scoped_union import REV4_SCOPE_ORDER


class Rev4EvidenceWorkflowTests(unittest.TestCase):
    def test_rejects_config_without_exact_scope_set(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "profile.json").write_text("{}\n", encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({
                "schema": "tensor64.rev4_accepted_scopes.v1",
                "profile_manifest": "profile.json",
                "scopes": {"pi_small": "capture"},
            }), encoding="utf-8")
            with self.assertRaisesRegex(Rev4EvidenceError, "must name exactly"):
                build_rev4_evidence(
                    repo_root=root,
                    config_path=config,
                    output_dir=root / "out",
                )

    @patch("tensor64_codesign.rev4_evidence.validate_rev4_scoped_union")
    @patch("tensor64_codesign.rev4_evidence.ingest_capture_bundle")
    def test_normalizes_each_configured_scope_before_union_validation(
        self, ingest_mock, validate_mock
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "codesign/configs/hardware").mkdir(parents=True)
            (root / "codesign/configs/hardware/physical-safe-template.json").write_text(
                "{}\n", encoding="utf-8"
            )
            scopes = {}
            for scope in REV4_SCOPE_ORDER:
                capture = root / "captures" / scope
                capture.mkdir(parents=True)
                (capture / "telemetry.txt").write_text(f"{scope}\n", encoding="utf-8")
                (capture / "metadata.json").write_text("{}\n", encoding="utf-8")
                scopes[scope] = f"captures/{scope}"
            config = root / "config.json"
            config.write_text(json.dumps({
                "schema": "tensor64.rev4_accepted_scopes.v1",
                "profile_manifest": "codesign/configs/hardware/physical-safe-template.json",
                "scopes": scopes,
            }), encoding="utf-8")

            calls = 0
            def fake_ingest(*args, output_path, **kwargs):
                nonlocal calls
                calls += 1
                Path(output_path).write_text("{}\n", encoding="utf-8")
                return [{"scope_index": calls}]

            ingest_mock.side_effect = fake_ingest
            validate_mock.return_value = {
                "records": [{"scope_index": i} for i in range(1, 6)],
                "manifest": {
                    "schema": "tensor64.rev4_scoped_evidence_union.v1",
                    "status": "validated_complete",
                    "row_count": 255,
                    "hardware_profile_id": "t64:hardware_profile:v1:" + "a" * 24,
                    "run_ids": ["run"] * 5,
                },
            }
            result = build_rev4_evidence(
                repo_root=root,
                config_path=config,
                output_dir=root / "out",
            )
            self.assertEqual(ingest_mock.call_count, 5)
            self.assertEqual(
                list(validate_mock.call_args.args[0]),
                list(REV4_SCOPE_ORDER),
            )
            self.assertTrue(result["union_path"].is_file())
            self.assertEqual(
                set(result["manifest"]["inputs"]),
                set(REV4_SCOPE_ORDER),
            )


if __name__ == "__main__":
    unittest.main()
