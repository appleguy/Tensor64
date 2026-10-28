"""Synthetic receipt and capture tests for the Q6 calibration-only verifier."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from verify_q6_calibration import BUILD_MANIFEST_REL, PURPOSE, verify


PROJECT = Path(__file__).resolve().parents[3]
SOURCE_COMMIT = "0fbef07e1ce7290d5c1d7c7451b8d0489caa3623"
CAL_PRED = "codesign/event_sim/q6_calibration_prediction_v1.json"
CAL_PLAN = "codesign/event_sim/q6_calibration_plan_v1.json"
Q6_PRED = "codesign/event_sim/q6_multiposition_prediction_v1.json"
Q6_EVENT = "codesign/event_sim/q6_multiposition_event_plan_v1.json"
PHYSICAL_ROM_SHA = "c842454fb36819531dcb865bb924608f27ba6dd4f9161b83d787b59492cf9779"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *args: str, env: dict | None = None) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True, env=env).stdout.strip()


class VerifyQ6CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        _git(self.repo, "config", "user.name", "Calibration Verifier Test")
        _git(self.repo, "config", "user.email", "calibration-verifier@example.test")

        self.rom = self.base / "rsp_dma_hide_probe.z64"
        rom_bytes = b"synthetic calibration-only ROM bytes"
        self.rom.write_bytes(rom_bytes)
        self.run_json = self.base / "run.json"
        self.capture = self.base / "capture.log"
        self.runner_session_id = "20000000-0000-4000-8000-000000000001"

        prediction = json.loads((PROJECT / CAL_PRED).read_text(encoding="utf-8"))
        source_hashes = prediction["rom"]["source_sha256"]
        for path in source_hashes:
            raw = subprocess.run(["git", "-C", str(PROJECT), "show",
                                  f"{SOURCE_COMMIT}:{path}"], check=True,
                                 capture_output=True).stdout
            self._write(path, raw)
        self._commit("historical calibration ROM sources", "2000-01-01T00:00:00+00:00")
        source_commit = _git(self.repo, "rev-parse", "HEAD")

        source_data = json.loads((PROJECT / "codesign/event_sim/sp_dma_phys_v1.json")
                                 .read_text(encoding="utf-8"))
        source_data["roms"]["hide"]["probe_commit"] = source_commit[:8]
        source_data["roms"]["hide"]["rom_sha256"] = sha(rom_bytes)
        source_data_raw = (json.dumps(source_data, sort_keys=True) + "\n").encode()
        prediction["basis"]["source_data_sha256"] = sha(source_data_raw)
        prediction["rom"]["sha256"] = sha(rom_bytes)
        prediction["rom"]["size_bytes"] = len(rom_bytes)
        prediction["rom"]["source_commit"] = source_commit
        plan = json.loads((PROJECT / CAL_PLAN).read_text(encoding="utf-8"))
        plan["first_arm"]["rom_sha256"] = sha(rom_bytes)
        plan["first_arm"]["rom_size_bytes"] = len(rom_bytes)
        plan["first_arm"]["source_commit"] = source_commit
        prediction_raw = (json.dumps(prediction, sort_keys=True) + "\n").encode()
        plan["first_arm"]["prediction_sha256"] = sha(prediction_raw)

        manifest = json.loads((PROJECT / BUILD_MANIFEST_REL).read_text(encoding="utf-8"))
        manifest_raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
        event = json.loads((PROJECT / Q6_EVENT).read_text(encoding="utf-8"))
        event_raw = (json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n").encode()
        candidate = json.loads((PROJECT / Q6_PRED).read_text(encoding="utf-8"))
        candidate["event_plan_sha256"] = sha(event_raw)
        candidate["build_manifest_sha256"] = sha(manifest_raw)
        candidate["rom_sha256"] = manifest["rom"]["sha256"]
        candidate["address_binding"]["buffers_physical24"] = manifest["runtime_buffers_physical24"]
        candidate_raw = (json.dumps(candidate, sort_keys=True, separators=(",", ":")) + "\n").encode()
        self._write(CAL_PRED, prediction_raw)
        self._write(CAL_PLAN, (json.dumps(plan, sort_keys=True) + "\n").encode())
        self._write(Q6_EVENT, event_raw)
        self._write(Q6_PRED, candidate_raw)
        self._write(BUILD_MANIFEST_REL.as_posix(), manifest_raw)
        self._write("codesign/event_sim/sp_dma_phys_v1.json", source_data_raw)
        model_path = "codesign/event_sim/sp_dma_term.py"
        self._write(model_path, (PROJECT / model_path).read_bytes())
        self._commit("commit calibration prediction and non-registerable candidate",
                     "2000-01-02T00:00:00+00:00")
        self.commit = _git(self.repo, "rev-parse", "HEAD")
        self._write_capture()
        self._write_run()

    def _write(self, relative: str, data: bytes) -> None:
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _commit(self, message: str, timestamp: str) -> None:
        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True)
        env = os.environ.copy()
        env["GIT_AUTHOR_DATE"] = timestamp
        env["GIT_COMMITTER_DATE"] = timestamp
        subprocess.run(["git", "-C", str(self.repo), "commit", "-q", "-m", message],
                       check=True, env=env)

    def _write_run(self, **overrides) -> None:
        receipt = {
            "purpose": PURPOSE,
            "rom": str(self.rom.resolve()),
            "rom_sha256": sha(self.rom.read_bytes()),
            "rom_size": self.rom.stat().st_size,
            "repo_pin": {"schema": "tensor64-sc64-pin-v1", "commit": self.commit,
                         "guard": "ok: pinned commit", "all_modules_match": True},
            "port_uri": "ftdi://test-cart",
            "session_port": "/dev/cu.test-cart",
            "started_utc": "2000-01-03T01:00:00+00:00",
            "finished_utc": "2000-01-03T01:01:00+00:00",
            "status": "complete",
            "upload": {"returncode": 0},
            "upload_flags": [],
            "pre_upload_readback": None,
            "post_upload_readback": {"returncode": 0, "byte_for_byte_match": True,
                                      "sha256": sha(self.rom.read_bytes())},
            "byte_for_byte_match": True,
            "teardown_reboot": True,
            "host_debug_listener": {"passive": True},
            "runner_session_id": self.runner_session_id,
            "capture_sha256": sha(self.capture.read_bytes()),
            "capture_size_bytes": self.capture.stat().st_size,
        }
        receipt.update(overrides)
        self.run_json.write_text(json.dumps(receipt), encoding="utf-8")

    def _write_capture(self, *, exposure_ticks: int = 11752) -> None:
        lines = [f"T64RUNNER,SESSION,id={self.runner_session_id}",
                 "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED",
                 f"ROM_SHA256={sha(self.rom.read_bytes())}",
                 "T64RSP,START,version=2,clock_count_hz_nominal=46875000,"
                 "rsp_hz_nominal=62500000,mac_per_tile=2048,fixture_count=4,mode=SP_DMA_HIDE_ARMS"]
        for fixture in range(4):
            fixture_hash = f"{fixture + 1:08x}"
            for arm in range(1, 9):
                for tiles in (64, 256, 1024):
                    for trial, variant in enumerate((0, arm, arm, 0)):
                        baseline = 100000 + fixture * 1000 + tiles * 10
                        ticks = baseline
                        if variant == 1:
                            ticks += 500
                        elif variant == 2:
                            ticks += 1000 + round((tiles - 64) * exposure_ticks / 960)
                        lines.append(
                            "T64RSP,SAMPLE,scope=cpu-count-wall,emulator_or_console=runtime,"
                            f"fixture={fixture},phase={arm},trial={trial},variant={variant},"
                            f"tiles={tiles},ticks={ticks},hash={fixture_hash},errors=0,dmabad=0")
        lines.append("T64RSP,DONE,ok=1")
        self.capture.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_accepts_preregistered_physical_anchor_and_keeps_candidate_locked(self):
        receipt = verify(self.run_json, self.rom, self.repo, self.capture)
        self.assertEqual(receipt["status"], "PASS")
        self.assertEqual(receipt["classification"], "STRICT_CALIBRATION_GRADE_PHYS")
        self.assertEqual(receipt["sample_count"], 384)
        self.assertTrue(receipt["prediction_committed_before_run"])
        self.assertEqual(receipt["candidate_prediction_status"], "NOT_REGISTERABLE")
        self.assertFalse(receipt["candidate_run_unlocked"])
        self.assertTrue(receipt["score"]["within_frozen_band"])

    def test_rejects_prior_capture_replayed_with_fresh_same_rom_receipt(self):
        prior_capture = self.capture.read_bytes()
        fresh_session = "20000000-0000-4000-8000-000000000002"
        self.runner_session_id = fresh_session
        self._write_capture()
        self._write_run(started_utc="2000-01-04T01:00:00+00:00",
                        finished_utc="2000-01-04T01:01:00+00:00")
        self.assertEqual(verify(self.run_json, self.rom, self.repo, self.capture)["status"],
                         "PASS")

        # The fresh receipt and capture agree. Replacing only the capture file
        # with the earlier session must fail, even though the ROM is unchanged.
        self.capture.write_bytes(prior_capture)
        with self.assertRaisesRegex(ValueError, "capture"):
            verify(self.run_json, self.rom, self.repo, self.capture)

        # Even if a stale digest is copied into the fresh receipt, the embedded
        # runner session marker prevents relabeling the old capture as new.
        fresh_run = json.loads(self.run_json.read_text(encoding="utf-8"))
        fresh_run["capture_sha256"] = sha(prior_capture)
        fresh_run["capture_size_bytes"] = len(prior_capture)
        self.run_json.write_text(json.dumps(fresh_run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "session id"):
            verify(self.run_json, self.rom, self.repo, self.capture)

    def test_out_of_band_is_valid_physical_evidence_but_does_not_unlock_candidate(self):
        self._write_capture(exposure_ticks=20000)
        self._write_run()
        receipt = verify(self.run_json, self.rom, self.repo, self.capture)
        self.assertEqual(receipt["status"], "PASS")
        self.assertFalse(receipt["score"]["within_frozen_band"])
        self.assertFalse(receipt["candidate_run_unlocked"])

    def test_rejects_wrong_run_purpose_status_and_rom(self):
        for changes in ({"purpose": "32x512 production-Q6 candidate"},
                        {"status": "failed"},
                        {"rom_sha256": "0" * 64}):
            with self.subTest(changes=changes):
                self._write_run(**changes)
                with self.assertRaises(ValueError):
                    verify(self.run_json, self.rom, self.repo, self.capture)
        self._write_run()

    def test_rejects_capture_attestation_and_sample_corruption(self):
        original = self.capture.read_text(encoding="utf-8")
        for corrupted in (
                original.replace("PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED", "ARES-EMU-v148", 1),
                original.replace("T64RSP,DONE,ok=1", "T64RSP,DONE,ok=0", 1),
                original.replace("dmabad=0", "dmabad=1", 1),
                original.replace("fixture_count=4", "fixture_count=3", 1)):
            with self.subTest(corrupted=corrupted[-80:]):
                self.capture.write_text(corrupted, encoding="utf-8")
                self._write_run()
                with self.assertRaises(ValueError):
                    verify(self.run_json, self.rom, self.repo, self.capture)
        self.capture.write_text(original, encoding="utf-8")
        self._write_run()

    def test_rejects_candidate_promotion_in_the_run_pin(self):
        candidate_path = self.repo / Q6_PRED
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        candidate["status"] = "REGISTERED"
        candidate["registration_eligible"] = True
        candidate_path.write_text(json.dumps(candidate, sort_keys=True) + "\n", encoding="utf-8")
        self._commit("invalid candidate promotion", "2000-01-02T12:00:00+00:00")
        self.commit = _git(self.repo, "rev-parse", "HEAD")
        self._write_run()
        with self.assertRaises(ValueError):
            verify(self.run_json, self.rom, self.repo, self.capture)


if __name__ == "__main__":
    unittest.main()
