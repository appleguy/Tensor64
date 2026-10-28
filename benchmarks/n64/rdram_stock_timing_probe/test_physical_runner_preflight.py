"""Host-only runner and preflight tests; no SC64 calls are allowed."""

from __future__ import annotations

import hashlib
import json
from contextlib import redirect_stderr
from io import StringIO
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
import run_rdram_probe_legacy_diagnostic as legacy_runner  # noqa: E402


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

        manifest = case_manifest()
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        build = directory / "build"
        build.mkdir()
        case_path = build / "case_list.json"
        case_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
        receipt = {
            "schema": "t64_rdram_stock_build_receipt_v1",
            "source_commit_full": source_commit,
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

    def test_current_analytic_prediction_fails_before_hardware_session(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            current_prediction = json.loads(
                (ROOT / "docs/research_notes/rdram_stock_timing_prediction_v1.json").read_text(encoding="utf-8")
            )
            repo, _, receipt, receipt_path = self.context(directory, current_prediction)
            rom = directory / "probe.z64"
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
            receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
            with patch.object(runner, "ROOT", repo), \
                    patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py",
                        "--rom", str(rom),
                        "--expect-sha", sha256(rom),
                        "--done-prefix", "T64RDRAMSTOCK,DONE",
                        "--output", str(output),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "not a frozen SIM-TICK-PHYS-CALIBRATED"):
                    runner.main()
            self.assertFalse(output.exists())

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
                with self.assertRaisesRegex(SystemExit, "requires a Tick-registered stock build"):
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

    def _legacy_receipt(self, directory: Path, rom: Path,
                        done_prefix: str = "GENERIC,DONE") -> Path:
        receipt_path = directory / "build_receipt.json"
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        receipt_path.write_text(json.dumps({
            "schema": runner.GENERIC_BUILD_RECEIPT_SCHEMA,
            "diagnostic_scope": "legacy-diagnostic",
            "dirty_sources": False,
            "rom": str(rom.resolve()),
            "rom_sha256": sha256(rom),
            "rom_bytes": rom.stat().st_size,
            "done_prefix": done_prefix,
            "physical_runner_path": "scripts/run_rdram_probe_legacy_diagnostic.py",
            "physical_runner_sha256": sha256(Path(legacy_runner.__file__)),
            "capture_runner_path": "scripts/run_rdram_probe_physical.py",
            "capture_runner_sha256": sha256(Path(runner.__file__)),
            "source_commit_full": source_commit,
        }, sort_keys=True), encoding="utf-8")
        return receipt_path

    def test_markerless_stock_like_rom_with_generic_receipt_and_custom_prefix_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless-stock-like.z64"
            rom.write_bytes(b"host-only markerless fixture T64RDRAMSTOCK,START")
            receipt_path = self._legacy_receipt(directory, rom, "CUSTOM,DONE")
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

    def test_legacy_tool_also_rejects_stock_signature_with_generic_receipt(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "markerless-stock-like.z64"
            rom.write_bytes(b"host-only markerless fixture T64RDRAMSTOCK,START")
            receipt_path = self._legacy_receipt(directory, rom, "CUSTOM,DONE")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_legacy_diagnostic.py", "--scope", "legacy-diagnostic",
                        "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "canonical T64RDRAMSTOCK,DONE"):
                    legacy_runner.main()

    def test_generic_receipt_without_stock_marker_still_needs_tick_for_physical_runner(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "generic-markerless.z64"
            rom.write_bytes(b"host-only generic fixture without stock identity")
            receipt_path = self._legacy_receipt(directory, rom, "CUSTOM,DONE")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard", side_effect=AssertionError("repo guard reached")), \
                    patch.object(runner, "sc64_session", side_effect=AssertionError("SC64 session reached")), \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py", "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "CUSTOM,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(SystemExit, "requires a Tick-registered stock build"):
                    runner.main()

    def test_legacy_diagnostic_requires_explicit_scope(self):
        with patch.object(sys, "argv", ["run_rdram_probe_legacy_diagnostic.py"]), \
                redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as raised:
                legacy_runner.main()
            self.assertEqual(raised.exception.code, 2)

    def test_generic_legacy_capture_uses_separate_scoped_tool(self):
        with tempfile.TemporaryDirectory(prefix="t64-rdram-preflight-", dir=SCRATCH) as tmp:
            directory = Path(tmp)
            rom = directory / "generic.z64"
            rom.write_bytes(b"host-only generic fixture")
            receipt_path = self._legacy_receipt(directory, rom)
            stop_before_console = RuntimeError("mocked SC64 session")
            with patch.object(runner, "zhash", side_effect=sha256), \
                    patch.object(runner.live, "guard") as guard, \
                    patch.object(runner, "deployer_version", return_value="test"), \
                    patch.object(runner, "sc64_session", side_effect=stop_before_console) as session, \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_legacy_diagnostic.py", "--scope", "legacy-diagnostic",
                        "--rom", str(rom), "--expect-sha", sha256(rom),
                        "--done-prefix", "GENERIC,DONE", "--output", str(directory / "capture"),
                        "--build-receipt", str(receipt_path),
                    ]):
                with self.assertRaisesRegex(RuntimeError, "mocked SC64 session"):
                    legacy_runner.main()
            guard.assert_called_once()
            session.assert_called_once()


if __name__ == "__main__":
    unittest.main()
