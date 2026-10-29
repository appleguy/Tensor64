"""HOST fake-session tests for strict Q6 runner support; no hardware is opened."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import build as q6_build  # noqa: E402
import run_rdram_probe_physical as runner  # noqa: E402
import test_probe as q6_fixtures  # noqa: E402
import verify_capture as q6_verify  # noqa: E402


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


class _FakeChild:
    def __init__(self, output: bytes):
        self.stdout = io.BytesIO(output)


class Q6PhysicalRunnerTests(unittest.TestCase):
    def _bundle(self, parent: Path) -> dict:
        repo = parent / "repo"
        probe = repo / "benchmarks/n64/q6_integrated_probe"
        probe.mkdir(parents=True)
        source_names = tuple(q6_build.SOURCES + q6_build.DEPENDENCIES)
        for name in source_names:
            src = (HERE / name).resolve()
            dst = (probe / name).resolve()
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

        prereg = json.loads((probe / "preregistration.json").read_text())
        for rel in prereg["host_helpers_sha256"]:
            src = PROJECT_ROOT / rel
            dst = repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

        source_hashes = {name: sha_file((probe / name).resolve()) for name in source_names}
        build_id = sha_bytes(json.dumps(source_hashes, sort_keys=True, separators=(",", ":")).encode())
        raw, _oracle = q6_fixtures.fixture()
        raw = bytearray(raw)
        raw[456:520] = build_id.encode("ascii")
        capture = q6_fixtures.repair(raw)
        header = struct.unpack_from(">130I", capture)

        rom_bytes = bytearray(0x400000)
        rom_bytes[0x400:0x400 + len(runner.Q6_ROM_MARKER)] = runner.Q6_ROM_MARKER
        rom_bytes[0x500:0x500 + len(build_id)] = build_id.encode("ascii")
        rom = bytes(rom_bytes)
        rom_path = probe / "q6_integrated.z64"
        rom_path.write_bytes(rom)

        receipt = {
            "schema": runner.Q6_BUILD_SCHEMA,
            "domain": "HOST",
            "data_status": "UNCLEAN",
            "independent_review": False,
            "calibration_eligible": False,
            "source_commit": "1" * 40,
            "source_sha256": source_hashes,
            "build_id": build_id,
            "preregistration_sha256": sha_file(probe / "preregistration.json"),
            "artifacts": {"q6_integrated.z64": {"sha256": sha_bytes(rom), "bytes": len(rom)}},
            "buffers_physical24": list(header[106:114]),
        }
        receipt_path = probe / "build_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

        return {
            "repo": repo,
            "probe": probe,
            "rom": rom_path,
            "rom_bytes": rom,
            "capture": capture,
            "receipt": receipt_path,
            "receipt_data": receipt,
            "build_id": build_id,
            "token": "0000000000000007",
            "private": parent / "Tensor64-Private",
            "prereg": prereg,
            "probe_identity": {
                "build_id": build_id,
                "source_commit_full": "1" * 40,
                "preregistration_sha256": sha_file(probe / "preregistration.json"),
                "state_comparator_sha256": prereg["state_comparator"]["comparator_sha256"],
                "host_helpers_sha256": prereg["host_helpers_sha256"],
                "external_helpers": prereg["external_helpers"],
            },
            "park_rom": Path(prereg["external_helpers"]["park_rom"]["path"]).read_bytes(),
        }

    def _exercise(self, context: dict, *, payload: bytes | None = None,
                  lines: bytes | None = None, damage_outside: bool = False,
                  hang: bool = False, timeout_seconds: float = 0.01,
                  build_receipt: bool = True, expected_sha: str | None = None):
        output = context["private"] / "working/physical-sc64/q6-integrated-SCO-168/fake-session"
        full_capture = context["capture"] if payload is None else payload
        start_line = (f"T64QI,START,build={context['build_id']},token={context['token']}\n").encode()
        done_line = (f"T64QI,DONE,build={context['build_id']},token={context['token']},"
                     "ok=1,cases=672,bytes=581128,saved=1\n").encode()
        stream = start_line + done_line if lines is None else lines
        response_capture = full_capture
        full_readback = bytearray(context["rom_bytes"])
        lo = runner.Q6_CAPTURE_OFFSET
        full_readback[lo:lo + len(context["capture"])] = context["capture"]
        if damage_outside:
            full_readback[0x1234] ^= 1
        full_readback = bytes(full_readback)

        events: list[str] = []

        class FakeSession:
            def identify(self) -> str:
                events.append("identify")
                return "FAKE_SC64_CART"

        @contextlib.contextmanager
        def fake_session(action, **kwargs):
            events.append("session-enter")
            if kwargs.get("preflight_ping") is not True or kwargs.get("teardown_reboot") is not True:
                raise AssertionError("Q6 session must retain normal lock and park teardown")
            try:
                yield FakeSession()
            finally:
                park_path = kwargs.get("park_readback_path")
                if park_path is not None:
                    park_path.write_bytes(context["park_rom"])
                    print("[sc64_session] Teardown: park readback matched " +
                          context["probe_identity"]["external_helpers"]["park_rom"]["sha256"][:8],
                          file=sys.stderr)
                events.append("session-exit")

        def fake_deployer(_port, args, *, timeout):
            events.append("deployer:" + args[0])
            if args[0] == "upload":
                events.append("upload-argv:" + " ".join(args))
                return SimpleNamespace(returncode=0, stdout="fake upload accepted\n", stderr="")
            if args[0] == "dump":
                address = int(args[1], 0)
                length = int(args[2], 0)
                path = Path(args[3])
                if address == 0:
                    path.write_bytes(full_readback[:length])
                elif address == runner.Q6_CAPTURE_OFFSET:
                    path.write_bytes(response_capture[:length])
                else:
                    raise AssertionError(f"unexpected dump offset: {address:#x}")
                return SimpleNamespace(returncode=0, stdout="fake dump accepted\n", stderr="")
            if args[:2] == ["download", "save"]:
                save = bytearray(32 * 1024)
                checksum = struct.unpack_from(">I", context["capture"], 28)[0]
                box = struct.pack(">6I", q6_verify.MAGIC, 0, 7, 1, checksum, runner.Q6_CAPTURE_BYTES)
                box += struct.pack(">2I", q6_verify.fnv(box), (~q6_verify.MAGIC) & 0xFFFFFFFF)
                save[:32] = box
                Path(args[2]).write_bytes(save)
                return SimpleNamespace(returncode=0, stdout="fake save readback\n", stderr="")
            raise AssertionError(f"unexpected fake deployer command: {args!r}")

        argv = ["run_rdram_probe_physical.py", "--rom", str(context["rom"]),
                "--expect-sha", expected_sha or sha_file(context["rom"]),
                "--done-prefix", runner.Q6_DONE_PREFIX, "--output", str(output),
                "--session-limit", "1800", "--purpose", "SCO-212 Q6 fake-session test"]
        if build_receipt:
            argv.extend(["--build-receipt", str(context["receipt"])])

        stack = contextlib.ExitStack()
        try:
            stack.enter_context(patch.object(runner, "ROOT", context["repo"]))
            stack.enter_context(patch.object(runner, "PRIVATE_ROOT", context["private"]))
            stack.enter_context(patch.object(runner, "validate_q6_build_receipt",
                                             return_value=context["probe_identity"]))
            stack.enter_context(patch.object(runner, "repo_commit", return_value="1" * 40))
            stack.enter_context(patch.object(runner, "sc64_session", side_effect=fake_session))
            stack.enter_context(patch.object(runner.live, "guard"))
            stack.enter_context(patch.object(runner.live, "choose_port", return_value="FAKE_PORT_NO_DEVICE"))
            stack.enter_context(patch.object(runner.live, "deployer_cmd", side_effect=fake_deployer))
            stack.enter_context(patch.object(runner.live, "debug_process_bytes", return_value=_FakeChild(stream)))
            stack.enter_context(patch.object(runner.live, "terminate_child"))
            stack.enter_context(patch.object(runner, "deployer_version", return_value="fake-host-only"))
            stack.enter_context(patch.object(runner, "zhash", side_effect=lambda p: sha_file(Path(p))))
            stack.enter_context(patch.object(sys, "stdout", io.StringIO()))
            stack.enter_context(patch.object(sys, "argv", argv))
            if hang:
                stack.enter_context(patch.object(runner, "Q6_CAPTURE_TIMEOUT_SECONDS", timeout_seconds))
                stack.enter_context(patch.object(runner, "reader", lambda _proc, _queue: None))
            result = runner.main()
        finally:
            stack.close()
        return result, output, events

    def _scratch_context(self):
        temp = tempfile.TemporaryDirectory(prefix="t64-q6-runner-", dir=SCRATCH)
        self.addCleanup(temp.cleanup)
        return self._bundle(Path(temp.name))

    def test_fake_session_accepts_full_synthetic_capture(self):
        context = self._scratch_context()
        result, output, events = self._exercise(context)
        meta = json.loads((output / "run_meta.json").read_text())
        strict = json.loads((output / "strict.json").read_text())
        run = json.loads((output / "run.json").read_text())
        usb = (output / "usb_raw.bin").read_bytes()
        self.assertEqual(result, 0)
        self.assertTrue(strict["passed"])
        self.assertEqual(meta["q6_readbacks"]["status"], "passed")
        self.assertEqual(meta["terminal"], "DONE")
        self.assertEqual(meta["teardown"]["mode"], "park_rom_readback_verified")
        self.assertEqual(run["raw_bytes"], runner.Q6_CAPTURE_BYTES)
        self.assertEqual(usb.splitlines()[0], runner.RUNNER_SESSION_HEADER_PREFIX +
                         meta["runner_session_id"].encode())
        self.assertEqual(usb.count(b"T64QI,DONE,"), 1)
        self.assertIn("--reboot --save-type sram --no-shadow", next(
            event for event in events if event.startswith("upload-argv:")))
        self.assertTrue((output / "rom_readback.bin").is_file())
        self.assertTrue((output / "rom_readback.normalized.z64").is_file())
        self.assertTrue((output / "capture.bin").is_file())
        self.assertEqual((output / "rom_readback.normalized.z64").read_bytes(), context["rom_bytes"])

    def test_wrong_rom_hash_fails_before_guard_or_session(self):
        context = self._scratch_context()
        with self.assertRaisesRegex(SystemExit, "ROM sha256"):
            self._exercise(context, expected_sha="0" * 64)

    def test_missing_build_receipt_fails_before_guard_or_session(self):
        context = self._scratch_context()
        with self.assertRaisesRegex(SystemExit, "Q6 physical acquisition requires its build receipt"):
            self._exercise(context, build_receipt=False)

    def test_truncated_capture_is_failed_evidence(self):
        context = self._scratch_context()
        result, output, _events = self._exercise(context, payload=context["capture"][:-1])
        strict = json.loads((output / "strict.json").read_text())
        self.assertEqual(result, 1)
        self.assertFalse(strict["passed"])
        self.assertEqual((output / "capture.bin").stat().st_size, runner.Q6_CAPTURE_BYTES - 1)

    def test_capture_timeout_is_failed_evidence(self):
        context = self._scratch_context()
        result, output, _events = self._exercise(context, hang=True, timeout_seconds=0.01)
        meta = json.loads((output / "run_meta.json").read_text())
        self.assertEqual(result, 1)
        self.assertEqual(meta["terminal"], "TIMEOUT")
        self.assertFalse((output / "run.json").exists())
        self.assertTrue((output / "usb_raw.bin").is_file())

    def test_saved_zero_done_line_is_rejected(self):
        context = self._scratch_context()
        done = (f"T64QI,DONE,build={context['build_id']},token={context['token']},"
                "ok=1,cases=672,bytes=581128,saved=0\n").encode()
        lines = (f"T64QI,START,build={context['build_id']},token={context['token']}\n").encode() + done
        result, output, _events = self._exercise(context, lines=lines)
        meta = json.loads((output / "run_meta.json").read_text())
        self.assertEqual(result, 1)
        self.assertEqual(meta["terminal"], "GUEST_DONE_REJECTED")
        self.assertFalse((output / "run.json").exists())
        self.assertIn("saved=0", (output / "usb_raw.bin").read_bytes().decode())

    def test_readback_change_outside_reserved_interval_is_rejected(self):
        context = self._scratch_context()
        result, output, _events = self._exercise(context, damage_outside=True)
        strict = json.loads((output / "strict.json").read_text())
        self.assertEqual(result, 1)
        self.assertFalse(strict["passed"])
        self.assertIn("ROM readback outside declared capture payload", strict["verifier_output"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
