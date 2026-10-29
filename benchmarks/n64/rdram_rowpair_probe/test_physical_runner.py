"""Host-only integration tests for the strict row-pair runner; no SC64 I/O."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import run_rdram_probe_physical as runner  # noqa: E402
import test_verify_capture as rowpair_fixtures  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _FakeChild:
    def __init__(self, output: bytes):
        self.stdout = io.BytesIO(output)


class RowPairRunnerTests(unittest.TestCase):
    def _build_context(self, parent: Path) -> dict:
        repo = parent / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Row-pair runner test"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "rowpair-runner@example.invalid"], check=True)

        tracked_sources = []
        probe_root = repo / "benchmarks/n64/rdram_rowpair_probe"
        for name in runner.ROWPAIR_SOURCE_FILES:
            source = (HERE / name).resolve()
            target = (probe_root / name).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            tracked_sources.append(target.relative_to(repo).as_posix())
        runner_source = repo / "scripts/run_rdram_probe_physical.py"
        runner_source.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(runner.__file__).resolve(), runner_source)
        tracked_sources.append(runner_source.relative_to(repo).as_posix())
        subprocess.run(["git", "-C", str(repo), "add", "--", *tracked_sources], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "row-pair source fixture"], check=True)
        source_commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()

        capture, case_list, synthetic_receipt = rowpair_fixtures.synthetic_capture()
        build_dir = repo / "build_666a0827"
        build_dir.mkdir()
        case_list_path = build_dir / "case_list.json"
        case_list_path.write_text(json.dumps(case_list, sort_keys=True) + "\n", encoding="utf-8")
        rom_path = probe_root / "t64_rdram_rowpair_probe.z64"
        rom_path.write_bytes(runner.ROWPAIR_ROM_MARKER + b"\0" + synthetic_receipt["build_id"].encode())
        source_hashes = {
            name: sha256((probe_root / name).resolve()) for name in runner.ROWPAIR_SOURCE_FILES
        }
        receipt = {
            "schema": runner.ROWPAIR_BUILD_SCHEMA,
            "evidence_class": "HOST-BUILD",
            "build_id": synthetic_receipt["build_id"],
            "source_commit": source_commit,
            "source_files_sha256": source_hashes,
            "rom_path": str(rom_path.resolve()),
            "rom_bytes": rom_path.stat().st_size,
            "rom_sha256": sha256(rom_path),
            "build_dir": str(build_dir.resolve()),
            "case_list_path": str(case_list_path.resolve()),
            "case_list_sha256": synthetic_receipt["case_list_sha256"],
            "physical_upload_performed": False,
            "physical_measurement_performed": False,
        }
        receipt_path = repo / "docs/research_notes/build_receipt.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "--", receipt_path.relative_to(repo).as_posix()], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "row-pair receipt fixture"], check=True)
        return {
            "repo": repo,
            "rom": rom_path,
            "receipt": receipt_path,
            "receipt_data": receipt,
            "case_list": case_list_path,
            "capture": capture.encode("ascii"),
            "private": parent / "Tensor64-Private",
        }

    @contextlib.contextmanager
    def _fake_session(self, *, capture: bytes, context: dict, extra_patches=()):
        events: list[str] = []

        class FakeSession:
            def identify(self) -> str:
                events.append("identify")
                return "fake-console"

        @contextlib.contextmanager
        def fake_sc64_session(action, **kwargs):
            events.append("session-enter")
            if kwargs.get("preflight_ping") is not True or kwargs.get("teardown_reboot") is not True:
                raise AssertionError("row-pair run must keep the strict session settings")
            try:
                yield FakeSession()
            finally:
                print("[sc64_session] Teardown: parked console on abcdef12", file=sys.stderr)
                events.append("session-exit")

        def fake_deployer(_port, args, *, timeout):
            events.append("fake-deployer:" + args[0])
            if args[0] == "upload":
                return SimpleNamespace(returncode=0, stdout="fake upload accepted\n", stderr="")
            if args[0] == "dump":
                Path(args[3]).write_bytes(context["rom"].read_bytes())
                return SimpleNamespace(returncode=0, stdout="fake readback accepted\n", stderr="")
            raise AssertionError(f"unexpected fake deployer operation: {args[0]}")

        stack = contextlib.ExitStack()
        try:
            stack.enter_context(patch.object(runner, "ROOT", context["repo"]))
            stack.enter_context(patch.object(runner, "PRIVATE_ROOT", context["private"]))
            stack.enter_context(patch.object(runner, "sc64_session", side_effect=fake_sc64_session))
            stack.enter_context(patch.object(runner.live, "guard"))
            stack.enter_context(patch.object(runner.live, "choose_port", return_value="FAKE_PORT_NO_DEVICE"))
            stack.enter_context(patch.object(runner.live, "deployer_cmd", side_effect=fake_deployer))
            stack.enter_context(patch.object(runner.live, "debug_process_bytes", return_value=_FakeChild(capture)))
            stack.enter_context(patch.object(runner.live, "terminate_child"))
            stack.enter_context(patch.object(runner, "deployer_version", return_value="host-only fake"))
            stack.enter_context(patch.object(runner, "zhash", side_effect=sha256))
            stack.enter_context(patch.object(sys, "stdout", io.StringIO()))
            stack.enter_context(patch.object(sys, "argv", [
                "run_rdram_probe_physical.py",
                "--rom", str(context["rom"]),
                "--expect-sha", sha256(context["rom"]),
                "--done-prefix", runner.ROWPAIR_DONE_PREFIX,
                "--output", str(context["private"] / "working/physical-sc64/rdram-rowpair/fixture-session"),
                "--build-receipt", str(context["receipt"]),
                "--session-limit", "60",
            ]))
            for target, attribute, replacement in extra_patches:
                stack.enter_context(patch.object(target, attribute, replacement))
            yield events
        finally:
            stack.close()

    def test_fake_session_child_reaches_verifier_and_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t64-rowpair-runner-", dir=SCRATCH) as tmp:
            context = self._build_context(Path(tmp))
            with self._fake_session(capture=context["capture"], context=context) as events:
                result = runner.main()
            output = context["private"] / "working/physical-sc64/rdram-rowpair/fixture-session"
            meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
            strict = json.loads((output / "strict.json").read_text(encoding="utf-8"))
            raw = (output / "usb_raw.bin").read_bytes()
            expected_header = runner.RUNNER_SESSION_HEADER_PREFIX + meta["runner_session_id"].encode() + b"\n"
            self.assertEqual(result, 0)
            self.assertEqual(events.count("fake-deployer:upload"), 1)
            self.assertEqual(events.count("fake-deployer:dump"), 1)
            self.assertTrue(strict["passed"])
            self.assertTrue(strict["capture_binding"]["passed"])
            self.assertTrue(meta["upload_readback"]["status"] == "passed")
            self.assertTrue(meta["rowpair_aux_idle_ready_seen"])
            self.assertEqual(meta["teardown"]["mode"], "park_rom_uploaded")
            self.assertEqual((output / "usb_guest_raw.txt").read_bytes(), context["capture"])
            self.assertEqual(raw, expected_header + context["capture"])
            self.assertEqual(meta["capture_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertIn("Teardown: parked console on abcdef12",
                          (output / "session_stderr.log").read_text(encoding="utf-8"))

    def test_missing_done_marker_fails_and_preserves_capture_artifacts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t64-rowpair-runner-", dir=SCRATCH) as tmp:
            context = self._build_context(Path(tmp))
            incomplete = b"".join(
                line for line in context["capture"].splitlines(keepends=True)
                if not line.startswith(b"T64RDRAMROWPAIR,DONE,")
            )
            with self._fake_session(capture=incomplete, context=context):
                result = runner.main()
            output = context["private"] / "working/physical-sc64/rdram-rowpair/fixture-session"
            meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
            strict = json.loads((output / "strict.json").read_text(encoding="utf-8"))
            raw = (output / "usb_raw.bin").read_bytes()
            self.assertEqual(result, 1)
            self.assertFalse(strict["passed"])
            self.assertIn("canonical row-pair DONE terminal marker was not observed", strict["errors"])
            self.assertEqual(meta["status"], "failed")
            self.assertEqual((output / "usb_guest_raw.txt").read_bytes(), incomplete)
            self.assertEqual(raw.split(b"\n", 1)[1], incomplete)
            for name in ("usb_raw.bin", "usb_log.txt", "upload.log", "readback.log",
                         "uploaded_rom_readback.z64", "usb_guest_raw.txt", "strict.json", "run_meta.json"):
                self.assertTrue((output / name).is_file(), name)

    def test_wrong_rom_hash_refuses_before_guard_session_or_upload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t64-rowpair-runner-", dir=SCRATCH) as tmp:
            context = self._build_context(Path(tmp))
            context["rom"].write_bytes(context["rom"].read_bytes() + b"tampered")
            with self._fake_session(capture=context["capture"], context=context) as events, \
                    patch.object(runner.live, "guard") as guard, \
                    patch.object(runner, "sc64_session") as session, \
                    patch.object(runner.live, "deployer_cmd") as deployer:
                with self.assertRaisesRegex(SystemExit, "row-pair receipt does not match the ROM path"):
                    runner.main()
            guard.assert_not_called()
            session.assert_not_called()
            deployer.assert_not_called()
            self.assertNotIn("session-enter", events)
            self.assertFalse((context["private"] / "working/physical-sc64/rdram-rowpair/fixture-session").exists())

    def test_existing_output_directory_is_refused_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t64-rowpair-runner-", dir=SCRATCH) as tmp:
            context = self._build_context(Path(tmp))
            output = context["private"] / "working/physical-sc64/rdram-rowpair/fixture-session"
            output.mkdir(parents=True)
            sentinel = output / "keep.txt"
            sentinel.write_text("existing evidence\n", encoding="utf-8")
            with self._fake_session(capture=context["capture"], context=context) as events, \
                    patch.object(runner.live, "guard") as guard:
                with self.assertRaisesRegex(SystemExit, "capture is create-only; output exists"):
                    runner.main()
            guard.assert_not_called()
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing evidence\n")
            self.assertNotIn("session-enter", events)

    def test_rowpair_dispatch_requires_the_canonical_done_prefix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t64-rowpair-runner-", dir=SCRATCH) as tmp:
            context = self._build_context(Path(tmp))
            with self._fake_session(capture=context["capture"], context=context) as events, \
                    patch.object(sys, "argv", [
                        "run_rdram_probe_physical.py",
                        "--rom", str(context["rom"]),
                        "--expect-sha", sha256(context["rom"]),
                        "--done-prefix", "T64RDRAMROWPAIR,DONE",
                        "--output", str(context["private"] / "working/physical-sc64/rdram-rowpair/fixture-session"),
                        "--build-receipt", str(context["receipt"]),
                    ]), \
                    patch.object(runner.live, "guard") as guard:
                with self.assertRaisesRegex(SystemExit, "requires the canonical"):
                    runner.main()
            guard.assert_not_called()
            self.assertNotIn("session-enter", events)

    def test_existing_receipts_can_resolve_the_pinned_legacy_runner_bytes(self) -> None:
        legacy_sha = next(iter(runner.LEGACY_PHYSICAL_RUNNER_SHA256))
        history = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "log", "--format=%H", "--all", "--",
             "scripts/run_rdram_probe_physical.py"], text=True,
        ).splitlines()
        legacy_bytes = None
        for revision in history:
            candidate = subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "show",
                 f"{revision}:scripts/run_rdram_probe_physical.py"]
            )
            if hashlib.sha256(candidate).hexdigest() == legacy_sha:
                legacy_bytes = candidate
                break
        self.assertIsNotNone(legacy_bytes, "the pre-dispatch runner pin must remain in local Git history")

        with tempfile.TemporaryDirectory(prefix="t64-rowpair-legacy-runner-", dir=SCRATCH) as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Row-pair runner test"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "rowpair-runner@example.invalid"], check=True)
            old_runner = repo / "scripts/run_rdram_probe_physical.py"
            old_runner.parent.mkdir(parents=True)
            old_runner.write_bytes(legacy_bytes)
            subprocess.run(["git", "-C", str(repo), "add", "--", "scripts/run_rdram_probe_physical.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "legacy runner fixture"], check=True)
            revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            receipt = {
                "physical_runner_path": "scripts/run_rdram_probe_physical.py",
                "physical_runner_sha256": legacy_sha,
            }
            with patch.object(runner, "ROOT", repo):
                resolved = runner._receipt_runner_bytes(
                    receipt, revision, hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest()
                )
            self.assertEqual(resolved, legacy_bytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
