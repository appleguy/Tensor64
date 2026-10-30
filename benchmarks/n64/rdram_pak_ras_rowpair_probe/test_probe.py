#!/usr/bin/env python3
"""Host-only arithmetic, transcript, strict-verifier and no-execution checks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
import zlib
from pathlib import Path

from gen_cases import build_manifest
from probe_contract import (
    BOOT_RAW, CANDIDATE_RAW, MODE_CURRENT_MASK, PHASES, bswap32, expected_digest,
    init_word, mode_current_changed, ras_raw, store_word,
)
from verify_capture import VerifyError, verify_capture

HERE = Path(__file__).resolve().parent
ROM = b"host-fixture t64_rdram_pak_ras_rowpair_v1 sco225-test"


def canonical_hash(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


SCO127_BOOT_ROWS = (
    {"id": 0, "delay": "0b1a3b2b", "mode": "80c04006", "ref_interval": "00000000",
     "ref_row": "000300c0", "ras_interval": "040a1c10", "addr_select": "00000000", "manuf": "00050000"},
    {"id": 2, "delay": "0b1a3b2b", "mode": "c0c04006", "ref_interval": "00000000",
     "ref_row": "000300c0", "ras_interval": "040a1c10", "addr_select": "00000000", "manuf": "00050000"},
    {"id": 4, "delay": "0b1a3b2b", "mode": "c0800016", "ref_interval": "00000000",
     "ref_row": "000300c0", "ras_interval": "040a1c10", "addr_select": "00000000", "manuf": "00050000"},
    {"id": 4, "delay": "0b1a3b2b", "mode": "c0800016", "ref_interval": "00000000",
     "ref_row": "000308c0", "ras_interval": "040a1c10", "addr_select": "00000000", "manuf": "00050000"},
)
SCO127_STOCK_START_ROWS = (
    {"mode": "c0804006", "ref_row": "000208c8"},
    {"mode": "80c04006", "ref_row": "000200d0"},
    {"mode": "c0800016", "ref_row": "000200d0"},
    {"mode": "c0800016", "ref_row": "000200d0"},
)


def transcript_fixture(case_list: dict, receipt: dict, *,
                       boot_rows: tuple[dict, ...] | None = None,
                       snapshot_overrides: dict[tuple[str, str, int], dict[str, str]] | None = None) -> str:
    lines: list[str] = []
    emitted: list[str] = []

    def direct(kind: str, fields: str) -> None:
        lines.append(f"T64RAS,{kind},{fields}\n")

    def emit(kind: str, fields: str) -> None:
        line = f"T64RAS,{kind},{fields}\n"
        lines.append(line)
        emitted.append(line)

    direct("START", f"rom=t64_rdram_pak_ras_rowpair_v1,build_id={receipt['build_id']},"
           "artifact_evidence=HOST,artifact_cleanliness=UNCLEAN")
    emit("META", "schema=t64_rdram_pak_ras_rowpair_v1,count_hz=46875000,memory_size=8388608,expanded=1," 
         f"reps=7,cases=12,operations=2048,seed=0x{case_list['seed']:08x},usb_log=1,vi_boot=00000000," 
         "boot_tuple=1/7/10/4,candidate_tuple=1/2/2/2,boot_raw=040a1c10,candidate_raw=08080810")
    rb = ("ri_mode=00000001,ri_config=00000002,ri_current_load=00000003,ri_select=00000004,"
          "ri_refresh=00000005,ri_latency=00000006,ri_rerror=00000007,ri_werror=00000008,"
          "pi_lat=1,pi_pwd=2,pi_pgs=3,pi_rls=1")
    ids = (0, 2, 4, 4)
    default_boot_rows = tuple(
        {"id": ids[i], "delay": "00000001", "mode": "12345678", "ref_interval": "00000003",
         "ref_row": f"{0x100+i:08x}", "ras_interval": f"{BOOT_RAW:08x}",
         "addr_select": "00000005", "manuf": "00000006"}
        for i in range(4)
    )
    base_rows = boot_rows or default_boot_rows
    overrides = snapshot_overrides or {}
    dynamic_counts = {chip: {"ref_row": 0, "mode_cc": 0} for chip in (0, 2, 4, 6)}

    def snapshot(phase: str, boundary: str, expected_ras: int) -> None:
        for i, (chip, device_id) in enumerate(zip((0, 2, 4, 6), ids)):
            ras = expected_ras if i in (2, 3) else BOOT_RAW
            row = dict(base_rows[i])
            row["ras_interval"] = f"{ras:08x}"
            row.update(overrides.get((phase, boundary, i), {}))
            if phase != "boot":
                if row["ref_row"] != base_rows[i]["ref_row"]:
                    dynamic_counts[chip]["ref_row"] += 1
                if mode_current_changed(int(base_rows[i]["mode"], 16), int(row["mode"], 16)):
                    dynamic_counts[chip]["mode_cc"] += 1
            emit("RDRAM", f"phase={phase},boundary={boundary},slice={i},selector={2*i},chip={chip},id={row['id']},"
                 f"delay={row['delay']},mode={row['mode']},ref_interval={row['ref_interval']},ref_row={row['ref_row']},"
                 f"ras_interval={row['ras_interval']},addr_select={row['addr_select']},manuf={row['manuf']}")

    def emit_state(phase: str, boundary: str) -> None:
        checks = "readbacks_same=1,rdram_other_same=1,ras_expected=1,device_ids_expected=1,"
        checks += "island_canary=1,stack_canary=1,vi_off=1,pass=1"
        for chip in (0, 2, 4, 6):
            checks += f",ref_row_diff_chip{chip}={dynamic_counts[chip]['ref_row']}"
        for chip in (0, 2, 4, 6):
            checks += f",mode_cc_diff_chip{chip}={dynamic_counts[chip]['mode_cc']}"
        emit("STATE", f"phase={phase},boundary={boundary},{checks}")

    def bundle(phase: str, boundary: str, expected_ras: int) -> None:
        emit("PHASE", f"phase={phase},boundary={boundary},expected_ras={expected_ras:08x}")
        emit("READBACK", f"phase={phase},boundary={boundary},{rb}")
        snapshot(phase, boundary, expected_ras)
        emit_state(phase, boundary)

    emit("READBACK", f"phase=boot,boundary=initial,{rb}")
    snapshot("boot", "initial", BOOT_RAW)
    cases = {c["name"]: c for c in case_list["cases"]}
    for phase in PHASES:
        expected_ras = CANDIDATE_RAW if phase == "candidate" else BOOT_RAW
        bundle(phase, "start", expected_ras)
        for rep in range(case_list["reps"]):
            names = case_list["orders"][str(rep)]
            emit("ORDER", f"phase={phase},rep={rep},names={':'.join(names)}")
            for name in names:
                case = cases[name]
                null_first = case_list["control_first"][str(rep)][name]
                roles = ("null", "target") if null_first else ("target", "null")
                for slot, role in enumerate(roles):
                    is_conflict_load = case["mode"] == "load" and "row_conflict_2k" in name
                    is_hit_load = case["mode"] == "load" and "same_row" in name
                    null_ticks = 10000
                    target_ticks = 22000
                    if is_hit_load:
                        target_ticks = null_ticks + 15 * case["operations"]
                    elif is_conflict_load:
                        target_ticks = null_ticks + (20 + (1 if phase == "candidate" else 0)) * case["operations"]
                    ticks = null_ticks if role == "null" else target_ticks
                    digest = expected_digest(case, role)
                    start = 100000 + rep * 100000 + slot * 1000
                    emit("SAMPLE", f"phase={phase},rep={rep},case={name},pair={case['pair']},role={role},order={slot},"
                         f"mode={case['mode']},operations=2048,start={start},end={start+ticks},ticks={ticks},"
                         f"address={case['address']:08x},aux={case['aux']:08x},digest={digest:08x},status=1")
            bundle(phase, "rep_end", expected_ras)
        bundle(phase, "end", expected_ras)
        if phase == "stock":
            emit("WRITE", "phase=candidate,selector=4,tuple=1/2/2/2,raw=08080810,"
                 "rb0=040a1c10,rb2=040a1c10,rb4=08080810,rb6=08080810,pass=1")
        elif phase == "candidate":
            emit("RESTORE", "reason=phase_transition,attempted=1,write_ok=1,rb0=040a1c10,"
                 "rb2=040a1c10,rb4=040a1c10,rb6=040a1c10,pass=1")
    crc = 0
    for line in emitted:
        crc = zlib.crc32(line.encode("ascii"), crc)
    counters = ",".join(f"ref_row_diff_chip{chip}={dynamic_counts[chip]['ref_row']}" for chip in (0, 2, 4, 6))
    counters += "," + ",".join(f"mode_cc_diff_chip{chip}={dynamic_counts[chip]['mode_cc']}" for chip in (0, 2, 4, 6))
    direct("DONE", f"status=passed,phases=3,samples=504,lines={len(emitted)},crc32={crc:08x},restore_pass=1,{counters}")
    direct("AUX_IDLE", "ready=1,waiting_for_host_reboot=1")
    return "".join(lines)


def rechecksum(transcript: str) -> str:
    lines = transcript.splitlines(keepends=True)
    emitted = []
    done_index = None
    for index, line in enumerate(lines):
        token = line.partition("T64RAS,")[2].partition(",")[0]
        if token == "DONE":
            done_index = index
            break
        if token not in ("START", "AUX_IDLE"):
            emitted.append(line[line.index("T64RAS,"):])
    assert done_index is not None
    crc = 0
    for line in emitted:
        crc = zlib.crc32(line.encode("ascii"), crc)
    import re
    lines[done_index] = re.sub(r"crc32=[0-9a-f]{8}", f"crc32={crc:08x}", lines[done_index])
    return "".join(lines)


class ProbeHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case_list = build_manifest()
        cls.preregistration = json.loads((HERE / "preregistration.json").read_text())
        cls.receipt = {
            "schema": "t64_rdram_pak_ras_rowpair_build_receipt_v1",
            "evidence_class": "HOST",
            "label": "UNCLEAN",
            "dirty": False,
            "physical_upload_performed": False,
            "physical_measurement_performed": False,
            "independent_review": False,
            "rom_rebuilt_byte_identical": True,
            "rebuilt_rom_sha256": hashlib.sha256(ROM).hexdigest(),
            "build_id": "sco225-test",
            "rom_sha256": hashlib.sha256(ROM).hexdigest(),
            "case_list_sha256": canonical_hash(cls.case_list),
            "preregistration_sha256": canonical_hash(cls.preregistration),
        }
        cls.capture = transcript_fixture(cls.case_list, cls.receipt)

    def test_tuple_encoder_matches_existing_ras_helper_values(self) -> None:
        self.assertEqual(ras_raw((1, 7, 10, 4)), BOOT_RAW)
        self.assertEqual(ras_raw((1, 2, 2, 2)), CANDIDATE_RAW)

    def test_plain_arithmetic_digest_oracle_covers_each_case_and_role(self) -> None:
        self.assertEqual(len(self.case_list["cases"]), 12)
        for case in self.case_list["cases"]:
            self.assertGreaterEqual(case["address"], 0x00400000)
            self.assertLess(case["aux"], 0x00800000)
            self.assertEqual(case["bytes"], case["operations"] * 4)
            for role in ("null", "target"):
                if case["mode"] == "load":
                    if role == "null":
                        a, b = 0x10203040, 0x10203040 ^ (16 * 0x01010101)
                    else:
                        a, b = init_word(case["address"]), init_word(case["aux"])
                    values = [b if i & 1 else a for i in range(case["operations"])]
                else:
                    values = [store_word(case["operations"] - 2), store_word(case["operations"] - 1)]
                packed = b"".join(value.to_bytes(4, "big") for value in values)
                self.assertEqual(expected_digest(case, role), zlib.crc32(packed) & 0xFFFFFFFF,
                                 f"{case['name']} {role}")

    def test_verifier_accepts_the_complete_three_phase_fixture(self) -> None:
        result = verify_capture(self.capture, self.case_list, self.receipt,
                                self.preregistration, ROM)
        self.assertEqual(result["samples"], 504)
        self.assertEqual(result["candidate_band"], "H-effect")
        self.assertTrue(result["restore_pass"])
        self.assertEqual(result["masked_field_tripwires"]["chip0"], {
            "ref_row_diff_samples": 0, "mode_cc_diff_samples": 0,
        })

    def test_masked_ref_row_and_mode_bits_pass_and_are_counted_per_chip(self) -> None:
        overrides = {
            ("stock", "start", i): {
                "ref_row": f"{0x200 + i:08x}",
                "mode": f"{int('12345678', 16) ^ bswap32(MODE_CURRENT_MASK):08x}",
            }
            for i in range(4)
        }
        capture = transcript_fixture(self.case_list, self.receipt, snapshot_overrides=overrides)
        result = verify_capture(capture, self.case_list, self.receipt, self.preregistration, ROM)
        for chip in (0, 2, 4, 6):
            self.assertEqual(result["masked_field_tripwires"][f"chip{chip}"], {
                "ref_row_diff_samples": 1, "mode_cc_diff_samples": 1,
            })
        self.assertIn("ref_row=00000200", capture)
        self.assertIn(f"mode={int('12345678', 16) ^ bswap32(MODE_CURRENT_MASK):08x}", capture)

    def test_sco127_213351z_boot_to_stock_start_pair_passes_new_verifier(self) -> None:
        overrides = {
            ("stock", "start", i): SCO127_STOCK_START_ROWS[i]
            for i in range(4)
        }
        capture = transcript_fixture(self.case_list, self.receipt,
                                     boot_rows=SCO127_BOOT_ROWS,
                                     snapshot_overrides=overrides)
        result = verify_capture(capture, self.case_list, self.receipt, self.preregistration, ROM)
        self.assertEqual(result["masked_field_tripwires"]["chip0"], {
            "ref_row_diff_samples": 1, "mode_cc_diff_samples": 1,
        })
        self.assertEqual(result["masked_field_tripwires"]["chip2"], {
            "ref_row_diff_samples": 1, "mode_cc_diff_samples": 1,
        })
        self.assertEqual(result["masked_field_tripwires"]["chip4"]["ref_row_diff_samples"], 1)
        self.assertEqual(result["masked_field_tripwires"]["chip6"]["ref_row_diff_samples"], 1)

    def test_unmasked_register_id_and_mode_changes_fail(self) -> None:
        mutations = (
            ("delay", {"delay": "00000002"}, "unexpected RDRAM register change.*delay"),
            ("ref_interval", {"ref_interval": "00000004"}, "unexpected RDRAM register change.*ref_interval"),
            ("addr_select", {"addr_select": "00000004"}, "unexpected RDRAM register change.*addr_select"),
            ("manuf", {"manuf": "00000007"}, "unexpected RDRAM register change.*manuf"),
            ("id", {"id": 1}, "unexpected RDRAM device map"),
            ("MODE outside mask", {"mode": f"{int('12345678', 16) ^ bswap32(1):08x}"},
             "unexpected MODE change"),
        )
        for name, row_change, error in mutations:
            with self.subTest(name=name):
                capture = transcript_fixture(
                    self.case_list, self.receipt,
                    snapshot_overrides={("stock", "start", 0): row_change},
                )
                capture = rechecksum(capture)
                with self.assertRaisesRegex(VerifyError, error):
                    verify_capture(capture, self.case_list, self.receipt, self.preregistration, ROM)

    def test_ras_interval_remains_an_exact_phase_readback(self) -> None:
        capture = transcript_fixture(
            self.case_list, self.receipt,
            snapshot_overrides={("stock", "start", 0): {"ras_interval": "040a1c11"}},
        )
        capture = rechecksum(capture)
        with self.assertRaisesRegex(VerifyError, "wrong RAS readback"):
            verify_capture(capture, self.case_list, self.receipt, self.preregistration, ROM)

    def test_tripwire_counter_must_match_raw_snapshot_changes(self) -> None:
        capture = transcript_fixture(
            self.case_list, self.receipt,
            snapshot_overrides={("stock", "start", 0): {"ref_row": "00000200"}},
        )
        self.assertIn("ref_row_diff_chip0=1", capture)
        mutated = rechecksum(capture.replace("ref_row_diff_chip0=1", "ref_row_diff_chip0=0", 1))
        with self.assertRaisesRegex(VerifyError, "tripwire counter mismatch.*ref_row_diff_chip0"):
            verify_capture(mutated, self.case_list, self.receipt, self.preregistration, ROM)

    def test_verifier_rejects_data_digest_mismatch_even_with_valid_line_crc(self) -> None:
        mutated = self.capture.replace("digest=", "digest=f", 1)
        mutated = rechecksum(mutated)
        with self.assertRaisesRegex(VerifyError, "data digest mismatch"):
            verify_capture(mutated, self.case_list, self.receipt, self.preregistration, ROM)

    def test_verifier_rejects_receipt_that_is_not_pinned_clean(self) -> None:
        receipt = dict(self.receipt, dirty=True)
        with self.assertRaisesRegex(VerifyError, "HOST/UNCLEAN"):
            verify_capture(self.capture, self.case_list, receipt, self.preregistration, ROM)

    def test_dry_run_execute_request_is_refused(self) -> None:
        result = subprocess.run(
            [sys.executable, str(HERE / "dry_run.py"), "--execute"],
            cwd=HERE, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("REFUSED", result.stderr)


if __name__ == "__main__":
    unittest.main()


def test_ri_refresh_moving_bit16_is_masked_only():
    from probe_contract import READBACK_STABLE
    from verify_capture import _check_readback
    boot = {name: "00000005" for name in READBACK_STABLE}
    boot.update(ri_current_load="00000000", ri_werror="00000000")
    observed = dict(boot, phase="stock", boundary="start", ri_refresh="00010005")
    _check_readback(observed, "stock", "start", boot)
    observed["ri_refresh"] = "00020005"
    with pytest.raises(VerifyError, match="unmasked RI_REFRESH"):
        _check_readback(observed, "stock", "start", boot)
    observed["ri_refresh"] = "00010005"
    observed["pi_lat"] = "00000006"
    with pytest.raises(VerifyError, match="stable RI/PI"):
        _check_readback(observed, "stock", "start", boot)
