from __future__ import annotations

import hashlib
import json
import sys
import re
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import gen_cases
import verify_capture as verifier


def _record(kind: str, fields: str = "") -> str:
    return f"{verifier.TOKEN}{kind}{',' + fields if fields else ''}\n"


def _readback(snapshot: str, *, pi_lat: int = 64, current_load: int = 3,
              werror: int = 0) -> str:
    return _record(
        "READBACK",
        f"snapshot={snapshot},ri_mode=00000001,ri_config=00000002,"
        f"ri_current_load={current_load:08x},ri_select=00000004,ri_refresh=007e3634,"
        f"ri_latency=00000006,ri_rerror=00000007,ri_werror={werror:08x},"
        f"pi_lat={pi_lat},pi_pwd=18,pi_pgs=7,pi_rls=3",
    )


def _rdram(snapshot: str, slice_index: int) -> str:
    chips = (0, 2, 4, 6)
    ids = (0, 2, 4, 4)
    ref_row = 5 if snapshot == "boot" else 9
    return _record(
        "RDRAM",
        f"snapshot={snapshot},slice={slice_index},selector={2 * slice_index},"
        f"chip={chips[slice_index]},id={ids[slice_index]},delay=00000002,mode=00000003,"
        f"ref_interval=007e3634,ref_row={ref_row:08x},ras_interval=00000006,"
        "addr_select=00000008,manuf=00000009",
    )


def _checksum(text: str) -> str:
    lines = text.splitlines(keepends=True)
    crc = 0
    done_index = None
    for i, line in enumerate(lines):
        if line.startswith(verifier.TOKEN + "DONE,"):
            done_index = i
        kind = line[len(verifier.TOKEN):].split(",", 1)[0] if line.startswith(verifier.TOKEN) else ""
        if kind not in ("START", "META", "DONE", "AUX_IDLE"):
            crc = zlib.crc32(line.encode("ascii"), crc)
    assert done_index is not None
    lines[done_index] = lines[done_index].replace("crc32=00000000", f"crc32={crc:08x}")
    return "".join(lines)


def synthetic_capture() -> tuple[str, dict, dict]:
    case_list = {
        "schema": "t64_rdram_rowpair_cases_v1",
        "seed": gen_cases.SEED,
        "reps": gen_cases.REPS,
        "operations": gen_cases.OPERATIONS,
        "count_hz_nominal": 46_875_000,
        "pair_control": {"name": "cached_hot_pair", "address": "g_hot", "cache": "D-cache hot"},
        "randomization": "per-repetition Fisher-Yates over case rows using xorshift32",
        "cases": gen_cases.build_cases(),
    }
    names = [case["name"] for case in case_list["cases"]]
    case_list["orders"] = {
        str(rep): gen_cases.order_for_rep(names, rep) for rep in range(gen_cases.REPS)
    }
    canonical = json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()
    receipt = {
        "schema": "t64_rdram_rowpair_build_receipt_v1",
        "build_id": "synthetic-build",
        "rom_sha256": "a" * 64,
        "case_list_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    lines = [
        _record("START", "rom=t64_rdram_rowpair_probe_v1"),
        _record(
            "META",
            f"schema=t64_rdram_rowpair_v1,build_id={receipt['build_id']},"
            f"seed=0x{gen_cases.SEED:08x},count_hz_nominal=46875000,memory_size=8388608,"
            f"expanded=1,reps={gen_cases.REPS},cases={len(names)},operations={gen_cases.OPERATIONS},"
            "usb_log=1,vi_boot=00000003,tv_type=1",
        ),
        _readback("boot"),
    ]
    lines.extend(_rdram("boot", slice_index) for slice_index in range(4))
    by_name = {case["name"]: case for case in case_list["cases"]}
    for rep in range(gen_cases.REPS):
        order = gen_cases.order_for_rep(names, rep)
        lines.append(_record("PAIRORDER", f"rep={rep},names={':'.join(order)}"))
        for case_name in order:
            case = by_name[case_name]
            control_first = gen_cases.control_first_for_rep(case_name, rep)
            role_order = ["null", "case"] if control_first else ["case", "null"]
            for sample_order, role in enumerate(role_order):
                ticks = 1000 if role == "null" else 1050
                start = 1_000_000 + rep * 10_000_000 + len(lines) * 2_000
                lines.append(_record(
                    "SAMPLE",
                    f"rep={rep},case={case_name},role={role},order={sample_order},mode={case['mode']},"
                    f"operations={case['operations']},start={start},end={start + ticks},ticks={ticks},"
                    f"address={case['address']:08x},aux={case['aux']:08x},vi_control=00000000,"
                    f"digest={verifier.expected_digest(case, role):08x},status=1",
                ))
    lines.append(
        _record("CAL", "start=100000000,end=193840000,ticks=93840000,wraps=120,"
                "control=00000002,vsync=0000020c,v_current_start=0,v_current_end=0,"
                "tv_type=1,field_rate_millihz=59940,resolution=320x240,setup=libdragon_standard,status=1")
    )
    lines.extend(_rdram("end", slice_index) for slice_index in range(4))
    lines.extend([
        _readback("end", current_load=9, werror=0xBAD),
        _record("DONE", f"status=passed,cases={len(names)},reps={gen_cases.REPS},crc32=00000000,"
                "readbacks_same=1,rdram_same=1,vi_off=1,pattern_sink=00000000"),
        _record("AUX_IDLE", "ready=1"),
    ])
    return _checksum("".join(lines)), case_list, receipt


class VerifyCaptureTests(unittest.TestCase):
    def test_accepts_complete_synthetic_capture_and_subtracts_paired_null(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        result = verifier.verify(capture, case_list, receipt)
        self.assertEqual(result["evidence_class"], "UNBOUND")
        self.assertEqual(result["cases"], 12)
        self.assertEqual(result["sample_rows"], 168)
        self.assertEqual(result["median_null_subtracted_ticks_by_case"]["stock_same_row_64_load"], 50)
        self.assertEqual(result["count_calibration"]["vi_wraps"], 120)
        self.assertAlmostEqual(result["count_calibration"]["count_hz_estimate_from_nominal_vi"], 46_873_080)

    def test_rejects_out_of_order_case_rows(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        lines = capture.splitlines()
        index = next(i for i, row in enumerate(lines) if row.startswith(verifier.TOKEN + "PAIRORDER,"))
        lines[index] = lines[index].replace("names=", "names=wrong:", 1)
        with self.assertRaisesRegex(verifier.VerifyError, "randomized case order"):
            verifier.verify("\n".join(lines) + "\n", case_list, receipt)

    def test_rejects_null_rows_that_are_not_paired_in_preregistered_order(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        changed = capture.replace("role=null,order=0", "role=case,order=0", 1)
        with self.assertRaisesRegex(verifier.VerifyError, "null-control order"):
            verifier.verify(changed, case_list, receipt)

    def test_rejects_wrong_raw_count_arithmetic(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        changed = capture.replace("ticks=1000", "ticks=999", 1)
        with self.assertRaisesRegex(verifier.VerifyError, "raw Count arithmetic"):
            verifier.verify(changed, case_list, receipt)

    def test_rejects_changed_boot_to_end_ri_or_pi_timing_readback(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        lines = capture.splitlines()
        end_index = next(i for i, row in enumerate(lines) if "READBACK,snapshot=end" in row)
        lines[end_index] = lines[end_index].replace("pi_lat=64", "pi_lat=65")
        changed = _checksum("\n".join(lines) + "\n")
        with self.assertRaisesRegex(verifier.VerifyError, "boot-to-end RI/PI timing readback changed"):
            verifier.verify(changed, case_list, receipt)

    def test_rejects_changed_pak_rdram_timing_readback(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        lines = capture.splitlines()
        end_index = next(i for i, row in enumerate(lines)
                         if "RDRAM,snapshot=end,slice=2" in row)
        lines[end_index] = lines[end_index].replace("ras_interval=00000006", "ras_interval=00000007")
        changed = _checksum("\n".join(lines) + "\n")
        with self.assertRaisesRegex(verifier.VerifyError, "Pak RDRAM timing readback changed"):
            verifier.verify(changed, case_list, receipt)

    def test_allows_mode_current_control_field_to_move_but_rejects_other_mode_bits(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        lines = capture.splitlines()
        end_index = next(i for i, row in enumerate(lines) if "RDRAM,snapshot=end,slice=1" in row)
        boot_index = next(i for i, row in enumerate(lines) if "RDRAM,snapshot=boot,slice=1" in row)
        boot_mode = re.search(r"mode=([0-9a-f]{8})", lines[boot_index]).group(1)
        moved = f"{int(boot_mode, 16) ^ 0x00C0C0C0:08x}"
        original = lines[end_index]
        done_index = next(i for i, row in enumerate(lines) if ",DONE," in row)
        lines[done_index] = re.sub(r"crc32=[0-9a-f]{8}", "crc32=00000000", lines[done_index])
        lines[end_index] = re.sub(r"mode=[0-9a-f]{8}", f"mode={moved}", original)
        accepted = _checksum("\n".join(lines) + "\n")
        verifier.verify(accepted, case_list, receipt)
        timing_bit = f"{int(boot_mode, 16) ^ 0x00000001:08x}"
        lines[end_index] = re.sub(r"mode=[0-9a-f]{8}", f"mode={timing_bit}", original)
        rejected = _checksum("\n".join(lines) + "\n")
        with self.assertRaisesRegex(verifier.VerifyError, "Pak RDRAM timing readback changed"):
            verifier.verify(rejected, case_list, receipt)

    def test_allows_dynamic_ri_load_and_write_only_werror_to_change(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        result = verifier.verify(capture, case_list, receipt)
        self.assertEqual(result["evidence_class"], "UNBOUND")

    def test_rejects_wrong_calibration_mode_or_missing_vi_reference(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        changed = capture.replace("setup=libdragon_standard", "setup=unknown")
        with self.assertRaisesRegex(verifier.VerifyError, "standard mode"):
            verifier.verify(changed, case_list, receipt)

    def test_rejects_case_list_modified_after_build_receipt(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        case_list["cases"][0]["address"] += 4
        with self.assertRaisesRegex(verifier.VerifyError, "case list differs"):
            verifier.verify(capture, case_list, receipt)

    def test_rejects_capture_crc_mismatch(self) -> None:
        capture, case_list, receipt = synthetic_capture()
        changed = capture.replace("v_current_end=0", "v_current_end=1", 1)
        with self.assertRaisesRegex(verifier.VerifyError, "CRC32 mismatch"):
            verifier.verify(changed, case_list, receipt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
