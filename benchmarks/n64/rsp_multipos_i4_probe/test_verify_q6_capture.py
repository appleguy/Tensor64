"""Exercise the strict verifier with synthetic runner and guest captures."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from verify_q6_capture import (
    EVENT_PLAN_REL, GOLDEN_REL, MANIFEST_REL, REQUIRED_BUILD_SOURCES,
    verify,
)
from analyze_q6_log import expected_rows


PROJECT = Path(__file__).resolve().parents[3]
REAL_GOLDENS = PROJECT / GOLDEN_REL
ADDRESS_MAP = {"codes": 0x001000, "scales": 0x002000, "acts": 0x003000,
               "metadata": 0x004000, "outputs": 0x005000}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fnv_aggregate(hexes: list[str]) -> int:
    value = 2166136261
    for digest in hexes:
        for byte in int(digest, 16).to_bytes(4, "big"):
            value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def mailbox(target: int, goldens: dict, failed: bool = False, *, generation: int = 1,
            addresses: dict = ADDRESS_MAP, medians: dict | None = None) -> bytes:
    words = [0] * 48
    words[:6] = [0x5436344D, 0x424F5831, 2, 2, target, 192]
    words[6:10] = [0x12345678, 0xA5A55A5A, 0x13579BDF, 0x2468ACE0]
    flags = 0 if failed else 0x0F
    failure_code = 2 if failed else 0
    words[10:16] = [2 ^ 0xC0DEC0DE, 0xFFFFFFFD,
                    (128 << 4) | flags | (failure_code << 12), 0xFFFFFFFF,
                    0x53435632, 0x54424C32]
    for index, m in enumerate((1, 2, 4, 8)):
        base = 16 + index * 5
        data = goldens["by_m"][str(m)]
        a_digest = fnv_aggregate(data["fixtures"])
        n_digest = fnv_aggregate([data["zero"]] * 4)
        row = ((1000 + m, 1100 + m, 1200 + m) if medians is None
               else medians[str(m)])
        words[base:base + 5] = [*row, a_digest, n_digest]
    words[36:38] = [(generation >> 32) & 0xFFFFFFFF, generation & 0xFFFFFFFF]
    words[38:43] = [addresses[key] for key in ("codes", "scales", "acts", "metadata", "outputs")]
    words[43:47] = [5, 4, 1, 0x51364D32]
    raw = b"".join(word.to_bytes(4, "big") for word in words[:47])
    checksum = 2166136261
    for byte in raw:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    return raw + checksum.to_bytes(4, "big")


class VerifyQ6CaptureTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.rom = self.base / "candidate.z64"
        self.rom.write_bytes(b"synthetic Q6 candidate ROM")
        self.run_json = self.base / "run.json"
        self.usb = self.base / "guest.log"
        self.sram = self.base / "mailbox-sram.bin"
        self.sdram = self.base / "mailbox-sdram.bin"
        self.runner_session_id = "20000000-0000-4000-8000-000000000011"
        self.goldens = json.loads(REAL_GOLDENS.read_text(encoding="utf-8"))
        self._commit_repo(event_status="REGISTERABLE")
        self._write_usb()
        self._write_run(status="complete")

    def _write(self, relative: str, data: bytes) -> None:
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _commit_repo(self, event_status: str) -> None:
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.name", "Verifier Test"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.email", "verifier@example.test"], check=True)
        golden_bytes = REAL_GOLDENS.read_bytes()
        self._write(GOLDEN_REL.as_posix(), golden_bytes)
        for source in REQUIRED_BUILD_SOURCES:
            if source != GOLDEN_REL.as_posix():
                self._write(source, f"synthetic source {source}\n".encode())
        event_doc = {"schema": "test-event-plan", "status": event_status,
                     "registration_eligible": event_status == "REGISTERABLE"}
        event_bytes = json.dumps(event_doc, sort_keys=True).encode() + b"\n"
        self._write(EVENT_PLAN_REL.as_posix(), event_bytes)

        source_hashes = {source: sha((self.repo / source).read_bytes())
                         for source in REQUIRED_BUILD_SOURCES}
        manifest = {
            "schema": "tensor64.q6-build-manifest.v1",
            "rom": {"path": "benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_candidate.z64",
                    "sha256": sha(self.rom.read_bytes()), "size_bytes": self.rom.stat().st_size},
            "elf_sha256": "1" * 64,
            "rsp_object_sha256": "2" * 64,
            "rsp_overlay": {
                "elf_sha256": "3" * 64,
                "elf_size_bytes": 4096,
                "text": {"sha256": "4" * 64, "size_bytes": 128},
                "dmem": {"sha256": "5" * 64, "size_bytes": 4096},
            },
            "link_map": {
                "path": "benchmarks/n64/rsp_multipos_i4_probe/obj_q6/rsp_multipos_q6_candidate.map",
                "sha256": "6" * 64,
            },
            "runtime_buffers_physical24": ADDRESS_MAP,
            "source_sha256": source_hashes,
        }
        manifest_bytes = json.dumps(manifest, sort_keys=True).encode() + b"\n"
        self._write(MANIFEST_REL.as_posix(), manifest_bytes)
        prediction = {
            "schema": "tensor64.q6-tick-prediction.v1",
            "status": "REGISTERED",
            "registration_eligible": True,
            "rom_sha256": sha(self.rom.read_bytes()),
            "build_manifest_sha256": sha(manifest_bytes),
            "event_plan_sha256": sha(event_bytes),
            "predictions": {
                str(m): {schedule: {"low_ticks": 1, "point_ticks": 10_000,
                                    "high_ticks": 100_000}
                         for schedule in ("A", "S", "N")}
                for m in (1, 2, 4, 8)
            },
            "address_binding": {"schema": "tensor64.q6-address-binding.v1",
                                "method": "exact_build_manifest_physical24",
                                "buffers_physical24": ADDRESS_MAP},
        }
        prediction_path = "codesign/event_sim/test_prediction.json"
        self._write(prediction_path, json.dumps(prediction, sort_keys=True).encode() + b"\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True)
        env = os.environ.copy()
        env["GIT_AUTHOR_DATE"] = "2000-01-01T00:00:00+00:00"
        env["GIT_COMMITTER_DATE"] = "2000-01-01T00:00:00+00:00"
        subprocess.run(["git", "-C", str(self.repo), "commit", "-q", "-m", "test evidence"],
                       check=True, env=env)
        self.commit = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"],
                                     check=True, capture_output=True, text=True).stdout.strip()
        self.prediction_path = self.repo / prediction_path

    def _write_run(self, status: str, **overrides) -> None:
        receipt = {
            "purpose": "32x512 production-Q6 candidate",
            "rom": str(self.rom),
            "rom_sha256": sha(self.rom.read_bytes()),
            "rom_size": self.rom.stat().st_size,
            "repo_pin": {"schema": "tensor64-sc64-pin-v1", "commit": self.commit,
                         "guard": "ok: pinned commit", "all_modules_match": True},
            "port_uri": "ftdi://test-cart",
            "session_port": "/dev/cu.test-cart",
            "started_utc": "2000-01-02T01:00:00+00:00",
            "finished_utc": "2000-01-02T01:01:00+00:00",
            "status": status,
            "upload": {"returncode": 0},
            "upload_flags": [],
            "pre_upload_readback": None,
            "post_upload_readback": {"returncode": 0, "byte_for_byte_match": True,
                                      "sha256": sha(self.rom.read_bytes())},
            "byte_for_byte_match": True,
            "teardown_reboot": True,
            "host_debug_listener": {"passive": True},
            "q6_run_token": "0000000000000001",
            "runner_session_id": self.runner_session_id,
            "capture_sha256": sha(self.usb.read_bytes()),
            "capture_size_bytes": self.usb.stat().st_size,
        }
        receipt.update(overrides)
        self.run_json.write_text(json.dumps(receipt), encoding="utf-8")

    def _write_usb(self, token: str = "0000000000000001") -> None:
        lines = [f"T64RUNNER,SESSION,id={self.runner_session_id}",
                 "T64MPQ,START,version=2,rows=32,columns=512,k_groups=8,group_columns=64,"
                 "fixtures=4,m_values=1:2:4:8,trials=4,commands_per_sample=8,"
                 "timer=modular_cp0_count,scope=first_rspq_write_through_rspq_wait_after_output_dma,"
                 f"run_token={token},addr_codes=001000,addr_scales=002000,addr_acts=003000,"
                 "addr_metadata=004000,addr_outputs=005000"]
        for fixture, m, schedule, trial in expected_rows():
            digest = (self.goldens["by_m"][str(m)]["zero"] if schedule == "N"
                      else self.goldens["by_m"][str(m)]["fixtures"][fixture])
            lines.append(f"T64MPQ,SAMPLE,fixture={fixture},m={m},schedule={schedule},"
                         f"trial={trial},commands=8,ticks={1000 + m * 10},hash={digest},errors=0")
        lines.extend(["T64MPQ,DONE,ok=1,samples=128,mailbox=1",
                      "T64BENCH,SAVE_DMA_COMPLETE,DONE"])
        self.usb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_mailbox_sidecar(self, token: str = "0000000000000001") -> None:
        lines = self.usb.read_text(encoding="utf-8").splitlines()
        start_index = next(i for i, line in enumerate(lines)
                           if line.startswith("T64MPQ,START,"))
        start = lines[start_index]
        start = re.sub(r"run_token=[0-9a-f]{16}", f"run_token={token}", start)
        self.usb.write_text(lines[0] + "\n" + start + "\n", encoding="utf-8")

    def _verify_usb(self):
        return verify(self.run_json, self.rom, self.repo, self.prediction_path,
                      usb_capture=self.usb)

    def test_usb_capture_binds_runner_build_prediction_and_oracle_hashes(self):
        receipt = self._verify_usb()
        self.assertEqual(receipt["status"], "PASS")
        self.assertEqual(receipt["classification"], "STRICT_ANALYZER_GRADE_PHYS")
        self.assertEqual(receipt["capture"]["sample_count"], 128)
        self.assertTrue(receipt["prediction_committed_before_run"])

    def test_prior_usb_capture_cannot_be_replayed_with_fresh_runner_session(self):
        prior_capture = self.usb.read_bytes()
        self.runner_session_id = "20000000-0000-4000-8000-000000000012"
        self._write_usb(token="0000000000000002")
        self._write_run(status="complete", q6_run_token="0000000000000002")
        self.assertEqual(self._verify_usb()["status"], "PASS")

        # A later receipt cannot be paired with the prior capture from the same ROM.
        self.usb.write_bytes(prior_capture)
        with self.assertRaisesRegex(ValueError, "capture"):
            self._verify_usb()

    def test_mailbox_recovered_checks_both_targets_and_oracle_digests(self):
        self.sram.write_bytes(mailbox(0x08000000, self.goldens))
        self.sdram.write_bytes(mailbox(0x13F00000, self.goldens))
        self._write_mailbox_sidecar()
        self._write_run("mailbox-recovered")
        receipt = verify(self.run_json, self.rom, self.repo, self.prediction_path,
                         usb_capture=self.usb, sram_mailbox=self.sram, sdram_mailbox=self.sdram)
        self.assertEqual(receipt["classification"], "STRICT_MAILBOX_RECOVERED_PHYS")
        self.assertEqual(receipt["capture"]["mailbox_sequence"], 2)

    def test_prior_success_mailbox_cannot_be_replayed_for_a_later_run(self):
        self.sram.write_bytes(mailbox(0x08000000, self.goldens))
        self.sdram.write_bytes(mailbox(0x13F00000, self.goldens))
        self._write_mailbox_sidecar("0000000000000002")
        self._write_run("mailbox-recovered", q6_run_token="0000000000000002")
        with self.assertRaisesRegex(ValueError, "fresh run token"):
            verify(self.run_json, self.rom, self.repo, self.prediction_path,
                   usb_capture=self.usb, sram_mailbox=self.sram, sdram_mailbox=self.sdram)

    def test_failed_or_aborted_runner_receipt_is_rejected(self):
        for status in ("failed", "aborted"):
            with self.subTest(status=status):
                self._write_run(status)
                with self.assertRaisesRegex(ValueError, "status is not successful"):
                    self._verify_usb()

    def test_usb_rejects_guest_hash_mismatch_even_when_errors_are_zero(self):
        content = self.usb.read_text(encoding="utf-8")
        self.assertIn("hash=d7736755,errors=0", content)
        self.usb.write_text(content.replace("hash=d7736755,errors=0",
                                           "hash=00000000,errors=0", 1), encoding="utf-8")
        self._write_run("complete")
        with self.assertRaisesRegex(ValueError, "committed oracle"):
            self._verify_usb()

    def test_usb_and_mailbox_paths_use_the_same_pooled_median(self):
        lines = self.usb.read_text(encoding="utf-8").splitlines()
        skew = {0: {0: 10, 3: 110}, 1: {0: 10, 3: 110},
                2: {0: 110, 3: 110}, 3: {0: 110, 3: 110}}
        updated = []
        for line in lines:
            if not line.startswith("T64MPQ,SAMPLE,"):
                updated.append(line)
                continue
            fields = dict(part.split("=", 1) for part in line.split(",")[2:])
            if int(fields["m"]) == 1 and fields["schedule"] == "A":
                fields["ticks"] = str(skew[int(fields["fixture"])][int(fields["trial"])])
                line = "T64MPQ,SAMPLE," + ",".join(f"{key}={value}" for key, value in fields.items())
            updated.append(line)
        self.usb.write_text("\n".join(updated) + "\n", encoding="utf-8")
        self._write_run("complete")
        receipt = self._verify_usb()
        self.assertEqual(receipt["median_raw_cp0_ticks_by_M_and_schedule"]["1"]["A"], 110)

        mailbox_medians = {
            "1": (110, 1101, 1201),
            "2": (1002, 1102, 1202),
            "4": (1004, 1104, 1204),
            "8": (1008, 1108, 1208),
        }
        self.sram.write_bytes(mailbox(0x08000000, self.goldens, medians=mailbox_medians))
        self.sdram.write_bytes(mailbox(0x13F00000, self.goldens, medians=mailbox_medians))
        self._write_mailbox_sidecar()
        self._write_run("mailbox-recovered")
        recovered = verify(self.run_json, self.rom, self.repo, self.prediction_path,
                           usb_capture=self.usb, sram_mailbox=self.sram,
                           sdram_mailbox=self.sdram)
        self.assertEqual(recovered["median_raw_cp0_ticks_by_M_and_schedule"]["1"]["A"], 110)

    def test_usb_rejects_physical_addresses_outside_the_committed_prediction(self):
        content = self.usb.read_text(encoding="utf-8")
        self.usb.write_text(content.replace("addr_acts=003000", "addr_acts=003010", 1),
                            encoding="utf-8")
        self._write_run("complete")
        with self.assertRaisesRegex(ValueError, "address tuple"):
            self._verify_usb()

    def test_mailbox_rejects_physical_addresses_outside_the_committed_prediction(self):
        wrong = dict(ADDRESS_MAP)
        wrong["acts"] += 16
        self.sram.write_bytes(mailbox(0x08000000, self.goldens, addresses=wrong))
        self.sdram.write_bytes(mailbox(0x13F00000, self.goldens, addresses=wrong))
        self._write_mailbox_sidecar()
        self._write_run("mailbox-recovered")
        with self.assertRaisesRegex(ValueError, "address tuple"):
            verify(self.run_json, self.rom, self.repo, self.prediction_path,
                   usb_capture=self.usb, sram_mailbox=self.sram, sdram_mailbox=self.sdram)

    def test_nonregisterable_event_plan_rejects_even_a_claimed_prediction(self):
        self._commit_repo(event_status="NOT_REGISTERABLE")
        self._write_run("complete")
        with self.assertRaisesRegex(ValueError, "event plan is NOT_REGISTERABLE"):
            self._verify_usb()

    def test_bad_mailbox_checksum_sequence_or_guest_status_fails_closed(self):
        records = [mailbox(0x08000000, self.goldens), mailbox(0x13F00000, self.goldens)]
        self.sram.write_bytes(records[0][:-1] + bytes([records[0][-1] ^ 1]))
        self.sdram.write_bytes(records[1])
        self._write_mailbox_sidecar()
        self._write_run("mailbox-recovered")
        with self.assertRaisesRegex(ValueError, "checksum is invalid"):
            verify(self.run_json, self.rom, self.repo, self.prediction_path,
                   usb_capture=self.usb, sram_mailbox=self.sram, sdram_mailbox=self.sdram)

        bad_sequence = bytearray(records[0])
        bad_sequence[12:16] = (3).to_bytes(4, "big")
        checksum = 2166136261
        for byte in bad_sequence[:188]:
            checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
        bad_sequence[188:192] = checksum.to_bytes(4, "big")
        self.sram.write_bytes(bad_sequence)
        with self.assertRaisesRegex(ValueError, "sequence is invalid"):
            verify(self.run_json, self.rom, self.repo, self.prediction_path,
                   usb_capture=self.usb, sram_mailbox=self.sram, sdram_mailbox=self.sdram)

        self.sram.write_bytes(mailbox(0x08000000, self.goldens, failed=True))
        self.sdram.write_bytes(mailbox(0x13F00000, self.goldens, failed=True))
        with self.assertRaisesRegex(ValueError, "guest failure or incomplete coverage"):
            verify(self.run_json, self.rom, self.repo, self.prediction_path,
                   usb_capture=self.usb, sram_mailbox=self.sram, sdram_mailbox=self.sdram)


if __name__ == "__main__":
    unittest.main()
