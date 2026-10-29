"""HOST fake-session coverage for the strict Tick physical-runner families."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_rdram_probe_physical as runner  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _commit(repo: Path, label: str, paths: list[str], *, empty: bool = False) -> str:
    if paths:
        subprocess.run(["git", "-C", str(repo), "add", "--", *paths], check=True)
    command = ["git", "-C", str(repo), "commit", "-q", "-m", label]
    if empty:
        command.insert(4, "--allow-empty")
    subprocess.run(command, check=True)
    return _run(repo, "rev-parse", "HEAD")


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _run(repo, "config", "user.name", "Tick runner test")
    _run(repo, "config", "user.email", "tick-runner@example.invalid")


def _copy_tracked_source_inventory(repo: Path, source_paths: tuple[str, ...]) -> list[str]:
    copied = []
    for rel in source_paths:
        source = PROJECT_ROOT / rel
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied.append(rel)
    return copied


def _cpu_capture(receipt: dict) -> bytes:
    source = PROJECT_ROOT / "benchmarks/n64/cpu_pipeline_ident_probe/gen_probe.py"
    module_spec = importlib.util.spec_from_file_location("tick_test_cpu_gen_probe", source)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    spec = module.build_spec()
    audit = receipt["audit"]
    pi = "5:5:15:1"
    lines = [
        "T64CPU,START,schema=t64_cpu_pipeline_ident_v1,"
        f"build={receipt['build_id']},case_sha={receipt['case_sha256']},"
        f"seed={spec['seed']},reps={spec['reps']},cases={len(spec['cases'])},"
        "prid=00000b00,memory=8388608,vi_off=1,pi=" + pi + ",pi_end=" + pi + "\n"
    ]
    seq = 0
    for rep in range(spec["reps"]):
        for case_id in module.order(rep, len(spec["cases"])):
            case = spec["cases"][case_id]
            for role in module.roles(rep, case_id):
                kernel_name = case[role]
                kernel = spec["kernels"][kernel_name]
                linked = audit["kernels"][kernel_name]["address"]
                pc = ((linked & 0x1FFFFFFF) | 0xA0000000) if case["code"] == "uncached" else linked
                data_addr = audit["data_address"]
                data = ((data_addr & 0x1FFFFFFF) | 0xA0000000) if case["data"] == "uncached" else data_addr
                start = seq * 100
                ticks = 10 + seq % 13
                end = (start + ticks) & 0xFFFFFFFF
                lines.append(
                    "T64CPU,SAMPLE,seq={seq},rep={rep},case={case},role={role},start={start},"
                    "end={end},ticks={ticks},value={value},status=1,pc={pc:08x},data={data:08x}\n".format(
                        seq=seq, rep=rep, case=case_id, role=role, start=start, end=end,
                        ticks=ticks, value=kernel["expected"], pc=pc, data=data,
                    )
                )
                seq += 1
    transcript = "".join(lines).encode("ascii")
    lines.append(f"T64CPU,DONE,samples={seq},errors=0,crc32={zlib.crc32(transcript):08x}\n")
    return "".join(lines).encode("ascii")


def _cpu_context(parent: Path) -> dict:
    repo = parent / "repo"
    _init_repo(repo)
    source_paths = list(runner.CPU_PIPELINE_SOURCE_FILES)
    tracked = _copy_tracked_source_inventory(repo, tuple(source_paths))
    prereg_rel = "benchmarks/n64/cpu_pipeline_ident_probe/preregistration_v1.json"
    prereg_source = PROJECT_ROOT / prereg_rel
    prereg_target = repo / prereg_rel
    shutil.copyfile(prereg_source, prereg_target)
    rom_rel = "benchmarks/n64/cpu_pipeline_ident_probe/cpu_pipeline_ident_probe.z64"
    rom_path = repo / rom_rel
    shutil.copyfile(PROJECT_ROOT / rom_rel, rom_path)
    source_commit = _commit(repo, "CPU pipeline frozen source inputs", tracked)
    prereg_commit = _commit(repo, "CPU pipeline preregistration", [prereg_rel])

    receipt = json.loads((PROJECT_ROOT / "benchmarks/n64/cpu_pipeline_ident_probe/build_receipt_v1.json").read_text())
    receipt["source_commit"] = source_commit
    receipt["prereg_commit"] = prereg_commit
    receipt["prereg_commit_time_unix"] = int(_run(repo, "show", "-s", "--format=%ct", prereg_commit))
    receipt["rom_path"] = str(rom_path)
    receipt_rel = "benchmarks/n64/cpu_pipeline_ident_probe/build_receipt_v1.json"
    receipt_path = repo / receipt_rel
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _commit(repo, "CPU pipeline test receipt", [receipt_rel])
    return {
        "kind": "cpu_pipeline",
        "repo": repo,
        "rom": rom_path,
        "receipt": receipt_path,
        "receipt_data": receipt,
        "capture": _cpu_capture(receipt),
        "private": parent / "Tensor64-Private",
        "prefix": runner.CPU_PIPELINE_DONE_PREFIX,
        "schema": runner.CPU_PIPELINE_RUN_SCHEMA,
    }


def _rsp_context(parent: Path) -> dict:
    repo = parent / "repo"
    _init_repo(repo)
    tracked = list(runner.RSP_PAIRING_SOURCE_FILES)
    tracked = _copy_tracked_source_inventory(repo, tuple(tracked))
    source_commit = _commit(repo, "RSP pairing frozen source inputs", tracked)
    freeze_commit = _commit(repo, "RSP pairing frozen predictions", [], empty=True)

    fixture_path = PROJECT_ROOT / "benchmarks/n64/rsp_pairing_ident_probe/test_verify_capture.py"
    rsp_dir = str(fixture_path.parent)
    saved_path = list(sys.path)
    fixture_module_name = "tick_test_rsp_fixtures"
    imported_names = ("gen_cases", "isa", "oracle", "verify_capture")
    saved_modules = {name: sys.modules.get(name) for name in imported_names}
    for name in imported_names:
        sys.modules.pop(name, None)
    sys.path.insert(0, rsp_dir)
    try:
        fixture_spec = importlib.util.spec_from_file_location(fixture_module_name, fixture_path)
        assert fixture_spec is not None and fixture_spec.loader is not None
        fixture_module = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture_module)
        capture_text, manifest, _ = fixture_module.fixture_capture()
    finally:
        sys.path[:] = saved_path
        sys.modules.pop(fixture_module_name, None)
        for name in imported_names:
            sys.modules.pop(name, None)
            if saved_modules[name] is not None:
                sys.modules[name] = saved_modules[name]

    receipt = json.loads((PROJECT_ROOT / "benchmarks/n64/rsp_pairing_ident_probe/build_receipt.host.json").read_text())
    build_rel = "benchmarks/n64/rsp_pairing_ident_probe/build"
    build_dir = repo / build_rel
    build_dir.mkdir(parents=True, exist_ok=True)
    case_rel = f"{build_rel}/case_list.json"
    case_path = repo / case_rel
    case_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    source_build = PROJECT_ROOT / "benchmarks/n64/rsp_pairing_ident_probe/build"
    elf_rel = f"{build_rel}/t64_rsp_pairing_ident_probe.elf"
    log_rel = f"{build_rel}/build.log"
    shutil.copyfile(source_build / "t64_rsp_pairing_ident_probe.elf", repo / elf_rel)
    shutil.copyfile(source_build / "build.log", repo / log_rel)
    rom_rel = "benchmarks/n64/rsp_pairing_ident_probe/t64_rsp_pairing_ident_probe.z64"
    rom_path = repo / rom_rel
    shutil.copyfile(PROJECT_ROOT / rom_rel, rom_path)
    receipt["source_commit"] = source_commit
    receipt["freeze_commit"] = freeze_commit
    receipt["case_list_path"] = str(case_path)
    receipt["case_list_file_sha256"] = sha256(case_path)
    receipt["elf_path"] = str(repo / elf_rel)
    receipt["build_log_path"] = str(repo / log_rel)
    receipt["rom_path"] = str(rom_path)
    receipt_rel = "benchmarks/n64/rsp_pairing_ident_probe/build_receipt.host.json"
    receipt_path = repo / receipt_rel
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _commit(repo, "RSP pairing test receipt", [receipt_rel])
    capture_lines = capture_text.splitlines(keepends=True)
    capture_lines = [line.replace("SYNTHETIC_HOST_ONLY", receipt["build_id"]) for line in capture_lines]
    crc = zlib.crc32("".join(capture_lines[:-1]).encode("ascii"))
    capture_lines[-1] = capture_lines[-1].replace(
        capture_lines[-1].rsplit("crc32=", 1)[1].strip(), f"{crc:08x}"
    )
    return {
        "kind": "rsp_pairing",
        "repo": repo,
        "rom": rom_path,
        "receipt": receipt_path,
        "receipt_data": receipt,
        "capture": "".join(capture_lines).encode("ascii"),
        "private": parent / "Tensor64-Private",
        "prefix": runner.RSP_PAIRING_DONE_PREFIX,
        "schema": runner.RSP_PAIRING_RUN_SCHEMA,
    }


class _FakeChild:
    def __init__(self, output: bytes):
        self.stdout = io.BytesIO(output)


class TickPhysicalRunnerTests(unittest.TestCase):
    def _context(self, kind: str, parent: Path) -> dict:
        return _cpu_context(parent) if kind == "cpu_pipeline" else _rsp_context(parent)

    @contextlib.contextmanager
    def _fake_run(self, context: dict, capture: bytes, *, expected_sha: str | None = None,
                  prefix: str | None = None, with_receipt: bool = True):
        events: list[str] = []
        output = context["private"] / "working/physical-sc64" / context["kind"] / "fixture-session"
        verifier_rel = ("benchmarks/n64/cpu_pipeline_ident_probe/verify_capture.py"
                        if context["kind"] == "cpu_pipeline" else
                        "benchmarks/n64/rsp_pairing_ident_probe/verify_capture.py")

        class FakeSession:
            def identify(self) -> str:
                events.append("identify")
                return "fake-cart-identity"

        @contextlib.contextmanager
        def fake_sc64_session(action, **kwargs):
            events.append("session-enter")
            if kwargs.get("preflight_ping") is not True or kwargs.get("teardown_reboot") is not True:
                raise AssertionError("Tick run must use strict session preflight and teardown")
            try:
                yield FakeSession()
            finally:
                print("[sc64_session] Teardown: parked console on abcdef12", file=sys.stderr)
                events.append("session-exit")

        def fake_deployer(_port, args, *, timeout):
            events.append("deployer:" + args[0])
            if args[0] == "upload":
                return SimpleNamespace(returncode=0, stdout="fake upload accepted\n", stderr="")
            if args[0] == "dump":
                Path(args[3]).write_bytes(context["rom"].read_bytes())
                return SimpleNamespace(returncode=0, stdout="fake exact readback\n", stderr="")
            raise AssertionError(f"unexpected fake deployer operation: {args[0]}")

        def fake_listener(_port):
            events.append("listener")
            raw_path = output / "usb_raw.bin"
            self.assertTrue(raw_path.is_file(), "UUID marker file must exist before listener startup")
            marker = raw_path.read_bytes().split(b"\n", 1)[0]
            self.assertRegex(marker.decode("ascii"), r"^T64RUNNER,SESSION,id=[0-9a-f-]{36}$")
            return _FakeChild(capture)

        argv = [
            "run_rdram_probe_physical.py", "--rom", str(context["rom"]),
            "--expect-sha", expected_sha or sha256(context["rom"]),
            "--done-prefix", prefix or context["prefix"],
            "--output", str(output), "--session-limit", "60",
        ]
        if with_receipt:
            argv.extend(["--build-receipt", str(context["receipt"])])

        stack = contextlib.ExitStack()
        try:
            stack.enter_context(patch.object(runner, "ROOT", context["repo"]))
            stack.enter_context(patch.object(runner, "PRIVATE_ROOT", context["private"]))
            stack.enter_context(patch.object(runner, "sc64_session", side_effect=fake_sc64_session))
            stack.enter_context(patch.object(runner.live, "guard"))
            stack.enter_context(patch.object(runner.live, "choose_port", return_value="FAKE_PORT_NO_DEVICE"))
            stack.enter_context(patch.object(runner.live, "deployer_cmd", side_effect=fake_deployer))
            stack.enter_context(patch.object(runner.live, "debug_process_bytes", side_effect=fake_listener))
            stack.enter_context(patch.object(runner.live, "terminate_child"))
            stack.enter_context(patch.object(runner, "deployer_version", return_value="host-only fake"))
            stack.enter_context(patch.object(
                runner, "probe_helper_hashes",
                return_value={verifier_rel: sha256(PROJECT_ROOT / verifier_rel), "fake-helper": "a" * 64},
            ))
            stack.enter_context(patch.object(sys, "stdout", io.StringIO()))
            stack.enter_context(patch.object(sys, "argv", argv))
            yield events, output
        finally:
            stack.close()

    def _run_preflight_rejection(self, kind: str, *, expected_sha=None, prefix=None, with_receipt=True,
                                 message: str = ""):
        with tempfile.TemporaryDirectory(prefix="t64-tick-preflight-", dir=SCRATCH) as tmp:
            context = self._context(kind, Path(tmp))
            with self._fake_run(context, context["capture"], expected_sha=expected_sha,
                                prefix=prefix, with_receipt=with_receipt) as (events, output), \
                    patch.object(runner.live, "guard") as guard, \
                    patch.object(runner, "sc64_session") as session, \
                    patch.object(runner.live, "deployer_cmd") as deployer:
                with self.assertRaisesRegex(SystemExit, message):
                    runner.main()
            guard.assert_not_called()
            session.assert_not_called()
            deployer.assert_not_called()
            self.assertEqual(events, [])
            self.assertFalse(output.exists())

    def test_wrong_rom_hash_refuses_before_guard_session_or_upload(self):
        for kind in ("cpu_pipeline", "rsp_pairing"):
            with self.subTest(kind=kind):
                self._run_preflight_rejection(kind, expected_sha="0" * 64, message="ROM sha256")

    def test_wrong_done_prefix_refuses_before_guard_session_or_upload(self):
        for kind in ("cpu_pipeline", "rsp_pairing"):
            with self.subTest(kind=kind):
                self._run_preflight_rejection(kind, prefix="T64BENCH,DONE", message="canonical")

    def test_missing_build_receipt_refuses_before_guard_session_or_upload(self):
        for kind in ("cpu_pipeline", "rsp_pairing"):
            with self.subTest(kind=kind):
                self._run_preflight_rejection(kind, with_receipt=False, message="build receipt")

    def test_complete_synthetic_capture_is_accepted_and_bound(self):
        for kind in ("cpu_pipeline", "rsp_pairing"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(
                    prefix="t64-tick-complete-", dir=SCRATCH) as tmp:
                context = self._context(kind, Path(tmp))
                with self._fake_run(context, context["capture"]) as (events, output):
                    result = runner.main()
                meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
                strict = json.loads((output / "strict.json").read_text(encoding="utf-8"))
                raw = (output / "usb_raw.bin").read_bytes()
                guest = (output / "usb_guest_raw.txt").read_bytes()
                self.assertEqual(result, 0)
                self.assertEqual(meta["schema"], context["schema"])
                self.assertEqual(meta["status"], "complete")
                self.assertTrue(meta["strict_passed"])
                self.assertTrue(strict["passed"])
                self.assertTrue(meta["byte_for_byte_match"])
                self.assertTrue(meta["passive_listener"])
                self.assertEqual(meta["shared_lock_path"], "/tmp/tensor64-sc64-supervisor.lock")
                self.assertEqual(meta["cart_identity"], "fake-cart-identity")
                self.assertTrue(meta["started_utc"] and meta["finished_utc"])
                self.assertIn("calibration", meta["clock_assumption"])
                self.assertIn("USB", meta["logging_conditions"])
                self.assertEqual(meta["verifier_sha256"], meta["helpers_sha256"][meta["verifier_path"]])
                self.assertLess(events.index("session-enter"), events.index("deployer:upload"))
                self.assertLess(events.index("deployer:upload"), events.index("listener"))
                self.assertEqual(raw.split(b"\n", 1)[1], guest)
                self.assertTrue(raw.startswith(b"T64RUNNER,SESSION,id="))
                self.assertEqual(meta["capture_sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(meta["capture_payload_sha256"], hashlib.sha256(guest).hexdigest())
                self.assertEqual(meta["teardown"]["mode"], "park_rom_uploaded")
                self.assertIn("Teardown: parked console on abcdef12",
                              (output / "session_stderr.log").read_text(encoding="utf-8"))
                if kind == "rsp_pairing":
                    self.assertEqual(strict["verifier_result"]["sample_rows"], 2156)
                    self.assertNotIn(b"T64BENCH", guest)
                else:
                    self.assertEqual(strict["samples"], 1848)
                    self.assertTrue(strict["payload_verification"]["passed"])
                    payload_strict = json.loads((output / "strict_payload.json").read_text(encoding="utf-8"))
                    self.assertEqual(payload_strict["evidence"], "HOST parsed capture / UNBOUND / UNCLEAN")

    def test_truncated_synthetic_capture_is_rejected_and_preserved(self):
        for kind in ("cpu_pipeline", "rsp_pairing"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(
                    prefix="t64-tick-truncated-", dir=SCRATCH) as tmp:
                context = self._context(kind, Path(tmp))
                truncated = b"".join(
                    line for line in context["capture"].splitlines(keepends=True)
                    if not line.startswith(b"T64CPU,DONE,") and not line.startswith(b"T64RSPPAIR,DONE,")
                )
                with self._fake_run(context, truncated) as (_events, output):
                    result = runner.main()
                meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
                strict = json.loads((output / "strict.json").read_text(encoding="utf-8"))
                self.assertEqual(result, 1)
                self.assertEqual(meta["status"], "failed")
                self.assertFalse(meta["strict_passed"])
                self.assertFalse(strict["passed"])
                self.assertTrue((output / "usb_raw.bin").is_file())
                self.assertEqual((output / "usb_guest_raw.txt").read_bytes(), truncated)
                if kind == "cpu_pipeline":
                    self.assertFalse(strict["payload_verification"]["passed"])
                self.assertEqual((output / "uploaded_rom_readback.z64").read_bytes(), context["rom"].read_bytes())
                self.assertEqual(meta["teardown"]["mode"], "park_rom_uploaded")

    def test_guest_crash_is_preserved_as_failed_evidence(self):
        crash_records = {
            "cpu_pipeline": b"T64BENCH,CRASH_AUTO_REBOOT,kind=cpu,code=11\n",
            "rsp_pairing": b"T64RSPPAIR,ERROR,kind=abort\n",
        }
        for kind, crash_record in crash_records.items():
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(
                    prefix="t64-tick-crash-", dir=SCRATCH) as tmp:
                context = self._context(kind, Path(tmp))
                with self._fake_run(context, crash_record) as (_events, output):
                    result = runner.main()
                meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
                strict = json.loads((output / "strict.json").read_text(encoding="utf-8"))
                self.assertEqual(result, 1)
                self.assertEqual(meta["status"], "failed")
                self.assertFalse(strict["passed"])
                self.assertEqual((output / "usb_guest_raw.txt").read_bytes(), crash_record)
                self.assertTrue((output / "usb_raw.bin").is_file())
                self.assertEqual((output / "uploaded_rom_readback.z64").read_bytes(), context["rom"].read_bytes())
                self.assertEqual(meta["teardown"]["mode"], "park_rom_uploaded")
                if kind == "cpu_pipeline":
                    self.assertEqual(meta["terminal"], "CRASH")
                    self.assertIn("T64BENCH,CRASH_AUTO_REBOOT", meta["guest_crash_marker"])
                else:
                    self.assertTrue(any("T64RSPPAIR,ERROR" in line for line in meta["error_lines"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
