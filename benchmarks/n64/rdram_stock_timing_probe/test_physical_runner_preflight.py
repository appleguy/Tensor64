"""Host-only runner and preflight tests; no SC64 calls are allowed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import gen_cases  # noqa: E402
import run_rdram_probe_physical as runner  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_manifest() -> dict:
    return {
        "schema": "t64_rdram_stock_cases_v1",
        "seed": gen_cases.SEED,
        "reps": gen_cases.REPS,
        "slice_bytes": gen_cases.SLICE_BYTES,
        "regions": {
            "cpu": {"offset": 0x80000, "bytes": gen_cases.CPU_BYTES},
            "cpu_write": {"offset": 0x90000, "bytes": gen_cases.CPU_BYTES},
            "sp": {"offset": 0xA0000, "bytes": gen_cases.SP_BYTES},
            "pi": {"offset": 0x100000, "bytes": gen_cases.PI_BYTES},
        },
        "slices": gen_cases.SLICES,
        "families": list(gen_cases.FAMILIES),
        "cases": gen_cases.build_cases(),
    }


def frozen_prediction(manifest: dict) -> dict:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    case_hash = hashlib.sha256(canonical).hexdigest()
    case_predictions = {}
    for case in manifest["cases"]:
        case_predictions[case["name"]] = {
            "family": case["family"],
            "slice": case["slice"],
            "metric": runner.STOCK_CASE_METRICS[case["family"]],
            "low": 1.7,
            "median": 2.0,
            "high": 2.3,
        }
    return {
        "schema": "t64_frozen_predictions_v1",
        "probe": "rdram_stock_timing_probe_v1",
        "prediction_class": runner.STOCK_TICK_CLASS,
        "sim_tick": {"status": runner.STOCK_TICK_STATUS},
        "case_list_sha256": case_hash,
        "case_predictions": case_predictions,
    }


class StockRunnerPreflightTests(unittest.TestCase):
    def geometry_context(self, directory):
        # A historical private build cannot remain "current" after source edits.
        # Exercise provenance in a disposable committed fixture instead.
        repo, _, stock_receipt, receipt_path = self.context(directory, frozen_prediction(case_manifest()))
        rom_path = receipt_path.parent / "t64_rdram_geometry.z64"
        rom_path.write_bytes(runner.GEOMETRY_ROM_MARKER + b"\0geometry-test-build")
        receipt = {
            "schema": runner.GEOMETRY_BUILD_SCHEMA, "dirty": False,
            "git_commit": stock_receipt["source_commit_full"], "build_id": "geometry-test-build",
            "sources": {"seed.txt": sha256(repo / "seed.txt")},
            "source_hash_sha256": stock_receipt["source_sha256"],
            "rom": {"path": str(rom_path), "sha256": sha256(rom_path), "bytes": rom_path.stat().st_size},
            "case_list_sha256": sha256(receipt_path.with_name("case_list.json")),
            "case_count": len(case_manifest()["cases"]),
        }
        receipt_path.write_text(json.dumps(receipt))
        return repo, receipt, receipt_path, rom_path

    def test_geometry_build_receipt_accepts_current_clean_build(self):
        with tempfile.TemporaryDirectory(prefix="t64-geometry-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            repo, receipt, receipt_path, rom_path = self.geometry_context(directory)
            with patch.object(runner, "ROOT", repo), patch.object(runner, "PRIVATE_ROOT", directory):
                result = runner.validate_geometry_build_receipt(
                    receipt, receipt_path, rom_path=rom_path, rom_sha256=sha256(rom_path),
                    output_path=directory / "capture")
            self.assertEqual(result["build_id"], receipt["build_id"])
            self.assertEqual(result["source_commit_full"], receipt["git_commit"])

    def test_geometry_build_receipt_rejects_modified_case_list(self):
        with tempfile.TemporaryDirectory(prefix="t64-geometry-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            repo, receipt, receipt_path, rom_path = self.geometry_context(directory)
            receipt_path.with_name("case_list.json").write_text("{}")
            with patch.object(runner, "ROOT", repo), patch.object(runner, "PRIVATE_ROOT", directory):
                with self.assertRaisesRegex(runner.StockPreflightError, "case list"):
                    runner.validate_geometry_build_receipt(
                        receipt, receipt_path, rom_path=rom_path, rom_sha256=sha256(rom_path),
                        output_path=directory / "capture")

    def test_geometry_build_receipt_rejects_modified_source(self):
        with tempfile.TemporaryDirectory(prefix="t64-geometry-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            repo, receipt, receipt_path, rom_path = self.geometry_context(directory)
            (repo / "seed.txt").write_text("changed source")
            with patch.object(runner, "ROOT", repo), patch.object(runner, "PRIVATE_ROOT", directory):
                with self.assertRaisesRegex(runner.StockPreflightError, "source differs"):
                    runner.validate_geometry_build_receipt(
                        receipt, receipt_path, rom_path=rom_path, rom_sha256=sha256(rom_path),
                        output_path=directory / "capture")

    def context(self, directory: Path, prediction: dict, *, track_prediction: bool = True):
        repo = directory / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Preflight Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "preflight@example.invalid"], check=True)

        pred_path = repo / "docs" / "research_notes" / "rdram_stock_timing_prediction_test.json"
        pred_path.parent.mkdir(parents=True)
        pred_path.write_text(json.dumps(prediction, sort_keys=True) + "\n", encoding="utf-8")
        seed = repo / "seed.txt"
        seed.write_text("test fixture\n", encoding="utf-8")
        paths = ["seed.txt"]
        if track_prediction:
            paths.append(pred_path.relative_to(repo).as_posix())
        subprocess.run(["git", "-C", str(repo), "add", *paths], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "freeze fixture"], check=True)
        source_commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        source_digest = hashlib.sha256(b"seed.txt\0" + seed.read_bytes() + b"\0").hexdigest()

        manifest = case_manifest()
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        build = directory / "build"
        build.mkdir()
        case_path = build / "case_list.json"
        case_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
        receipt = {
            "schema": "t64_rdram_stock_build_receipt_v1",
            "source_commit_full": source_commit,
            "source_paths": ["seed.txt"],
            "source_sha256": source_digest,
            "case_list_sha256": hashlib.sha256(canonical).hexdigest(),
            "case_count": len(manifest["cases"]),
            "prediction_path": str(pred_path),
            "prediction_sha256": sha256(pred_path),
        }
        receipt_path = build / "build_receipt.json"
        receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
        return repo, pred_path, receipt, receipt_path

    def test_sim_tick_labels_without_execution_receipt_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            repo, _, receipt, receipt_path = self.context(directory, frozen_prediction(case_manifest()))
            with patch.object(runner, "ROOT", repo), self.assertRaisesRegex(
                    runner.StockPreflightError, "source-pinned execution/freeze receipt"):
                runner.validate_stock_tick_preregistration(receipt, receipt_path)

    def test_arbitrarily_wide_tick_bounds_are_rejected(self):
        prediction = frozen_prediction(case_manifest())
        prediction["case_predictions"][next(iter(prediction["case_predictions"]))]["high"] = 4.0
        with self.assertRaisesRegex(runner.StockPreflightError, "excessively wide"):
            runner._validate_tick_case_predictions(case_manifest()["cases"], prediction["case_predictions"])

    def test_bounded_tick_case_predictions_are_accepted(self):
        prediction = frozen_prediction(case_manifest())
        runner._validate_tick_case_predictions(case_manifest()["cases"], prediction["case_predictions"])

    def test_missing_prediction_hash_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            prediction = frozen_prediction(case_manifest())
            repo, _, receipt, receipt_path = self.context(directory, prediction)
            del receipt["prediction_sha256"]
            with patch.object(runner, "ROOT", repo), self.assertRaisesRegex(
                    runner.StockPreflightError, "prediction_sha256"):
                runner.validate_stock_tick_preregistration(receipt, receipt_path)

    def test_missing_prediction_path_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            prediction = frozen_prediction(case_manifest())
            repo, _, receipt, receipt_path = self.context(directory, prediction)
            del receipt["prediction_path"]
            with patch.object(runner, "ROOT", repo), self.assertRaisesRegex(
                    runner.StockPreflightError, "prediction_path"):
                runner.validate_stock_tick_preregistration(receipt, receipt_path)

    def test_prediction_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            prediction = frozen_prediction(case_manifest())
            repo, _, receipt, receipt_path = self.context(directory, prediction)
            receipt["prediction_sha256"] = "0" * 64
            with patch.object(runner, "ROOT", repo), self.assertRaisesRegex(
                    runner.StockPreflightError, "SHA-256"):
                runner.validate_stock_tick_preregistration(receipt, receipt_path)

    def test_uncommitted_prediction_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            prediction = frozen_prediction(case_manifest())
            repo, _, receipt, receipt_path = self.context(directory, prediction, track_prediction=False)
            with patch.object(runner, "ROOT", repo), self.assertRaisesRegex(
                    runner.StockPreflightError, "not committed"):
                runner.validate_stock_tick_preregistration(receipt, receipt_path)

    def test_stock_runner_reaches_sc64_session_without_any_prediction(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            current_prediction = json.loads(
                (ROOT / "docs/research_notes/rdram_stock_timing_prediction_v1.json").read_text(encoding="utf-8")
            )
            repo, _, receipt, receipt_path = self.context(directory, current_prediction)
            rom = receipt_path.parent / "probe.z64"
            rom.write_bytes(b"host-only rom=t64_rdram_stock_probe_v2 fixture")
            output = directory / "capture"
            receipt.update({
                "dirty_sources": False,
                "rom": str(rom),
                "rom_sha256": sha256(rom),
                "rom_bytes": rom.stat().st_size,
                "physical_runner_path": "scripts/run_rdram_probe_physical.py",
                "physical_runner_sha256": sha256(Path(runner.__file__)),
            })
            receipt.pop("prediction_path")
            receipt.pop("prediction_sha256")
            receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
            class SessionReached(Exception):
                pass

            with patch.object(runner, "ROOT", repo), \
                    patch.object(runner, "PRIVATE_ROOT", directory), \
                    patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner, "deployer_version", return_value="test host build"), \
                    patch.object(runner.live, "guard") as guard, \
                    patch.object(runner, "sc64_session", side_effect=SessionReached) as session, \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py",
                        "--rom", str(rom),
                        "--expect-sha", sha256(rom),
                        "--done-prefix", "T64RDRAMSTOCK,DONE",
                        "--output", str(output),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaises(SessionReached):
                    runner.main()
            guard.assert_called_once()
            session.assert_called_once()
            self.assertFalse(output.exists())

            outside_output = directory.parent / f"{directory.name}-outside"
            with patch.object(runner, "ROOT", repo), \
                    patch.object(runner, "PRIVATE_ROOT", directory), \
                    patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard") as outside_guard, \
                    patch.object(runner, "sc64_session") as outside_session, \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py",
                        "--rom", str(rom),
                        "--expect-sha", sha256(rom),
                        "--done-prefix", "T64RDRAMSTOCK,DONE",
                        "--output", str(outside_output),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "capture output must remain under Tensor64-Private"):
                    runner.main()
            outside_guard.assert_not_called()
            outside_session.assert_not_called()

    def test_markerless_rom_without_registration_fails_before_guard_or_session(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless.z64"
            rom.write_bytes(b"host-only markerless stock-like fixture")
            output = directory / "capture"
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(output),
                    ]):
                with self.assertRaisesRegex(SystemExit, "requires the stock RDRAM build receipt"):
                    runner.main()
            self.assertFalse(output.exists())

    def test_markerless_stock_receipt_cannot_use_custom_prefix(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless-stock.z64"
            rom.write_bytes(b"host-only marker removed stock fixture")
            receipt_path = directory / "build_receipt.json"
            receipt_path.write_text(json.dumps({
                "schema": "t64_rdram_stock_build_receipt_v1",
            }), encoding="utf-8")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "canonical T64RDRAMSTOCK,DONE"):
                    runner.main()

    def test_markerless_rom_with_stock_receipt_is_rejected_before_guard_or_session(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless-stock.z64"
            rom.write_bytes(b"host-only ROM with no stock identity")
            receipt_path = directory / "build_receipt.json"
            receipt_path.write_text(json.dumps({
                "schema": "t64_rdram_stock_build_receipt_v1",
            }), encoding="utf-8")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "T64RDRAMSTOCK,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "ROM identity marker is missing"):
                    runner.main()

    def test_final_tick_heldout_medians_must_match_the_frozen_forecast(self):
        predictions = {"heldout-case": {"median": 12.5}}
        runner._validate_tick_heldout_medians(
            predictions, [{"case_id": "heldout-case", "predicted": 12.5}]
        )
        with self.assertRaisesRegex(runner.StockPreflightError, "differs from the preregistered"):
            runner._validate_tick_heldout_medians(
                predictions, [{"case_id": "heldout-case", "predicted": 12.4}]
            )

    def test_stock_rom_with_noncanonical_done_prefix_fails_before_guard_or_session(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "stock.z64"
            rom.write_bytes(b"host-only " + runner.STOCK_ROM_MARKER + b" fixture")
            output = directory / "capture"
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(output),
                    ]):
                with self.assertRaisesRegex(SystemExit, "canonical T64RDRAMSTOCK,DONE"):
                    runner.main()
            self.assertFalse(output.exists())

    def _generic_receipt(self, directory: Path, rom: Path, done_prefix: str) -> Path:
        receipt_path = directory / "build_receipt.json"
        receipt_path.write_text(json.dumps({
            "schema": "t64_rdram_probe_build_receipt_v1",
            "diagnostic_scope": "legacy-diagnostic",
            "dirty_sources": False,
            "rom": str(rom.resolve()),
            "rom_sha256": sha256(rom),
            "rom_bytes": rom.stat().st_size,
            "done_prefix": done_prefix,
        }, sort_keys=True), encoding="utf-8")
        return receipt_path

    def test_markerless_stock_like_rom_with_generic_receipt_and_custom_prefix_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless-stock-like.z64"
            rom.write_bytes(b"host-only markerless fixture T64RDRAMSTOCK,START")
            receipt_path = self._generic_receipt(directory, rom, "CUSTOM,DONE")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "canonical T64RDRAMSTOCK,DONE"):
                    runner.main()

    def test_generic_receipt_without_stock_marker_is_rejected_for_physical_runner(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "generic-markerless.z64"
            rom.write_bytes(b"host-only generic fixture without stock identity")
            receipt_path = self._generic_receipt(directory, rom, "CUSTOM,DONE")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "requires the stock RDRAM build receipt"):
                    runner.main()

    def test_legacy_diagnostic_scope_with_generic_receipt_fails_before_guard_or_session(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "generic-markerless.z64"
            rom.write_bytes(b"host-only generic fixture")
            receipt_path = self._generic_receipt(directory, rom, "CUSTOM,DONE")
            with patch.object(runner, "zhash", side_effect=sha256) as hash_file, \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--scope", "legacy-diagnostic",
                        "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "legacy-diagnostic physical acquisition is disabled"):
                    runner.main()
            hash_file.assert_not_called()
            self.assertFalse((directory / "capture").exists())


if __name__ == "__main__":
    unittest.main()
