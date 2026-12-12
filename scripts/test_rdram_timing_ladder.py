from __future__ import annotations

import unittest
import zlib

from pathlib import Path

from scripts.verify_rdram_timing_ladder import RAS_BOOT, RAS_CANDIDATE, verify_bytes


def capture(records: list[str], status: str = "passed") -> bytes:
    payload = "".join(line + "\n" for line in records)
    crc = zlib.crc32(payload.encode()) & 0xFFFFFFFF
    return (payload + f"T64LADDER,DONE,status={status},lines={len(records)},crc32={crc:08x}\n").encode()


def pak_records() -> list[str]:
    rows = [
        "T64LADDER,START,rom=t64_rdram_timing_ladder_probe_v1,build_id=test,profile=pak_slow_control,usb_log=1,artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,residuals=no_physical_execution|no_new_PHYS_integrity_or_timing_observation|no_EMU_or_SIM_execution|no_throughput_claim|no_independent_review",
        "T64LADDER,META,schema=t64_rdram_timing_ladder_v1,boot=1/7/10/4,candidate=1/8/10/4,selector=4,coupled=4/6,check_words=131072,count_hz=46875000,dwell_ms=0,positive_control=pak_region_errors_expected",
    ]
    for chip in (0, 2, 4, 6):
        rows.append(f"T64LADDER,BOOT,chip={chip},raw=040a1c10,expected=040a1c10,match=1")
    rows.extend([
        "T64LADDER,ADDR,layout=chip0_preflight,pass=1,heap_top=00060000,stack=001ffff0,text_end=00020000,data_end=00030000,bss_end=00040000",
        "T64LADDER,CANARY,stage=before,code_crc=12345678,island_pass=1",
        "T64LADDER,TRY,profile=pak_slow_control,selector=4,ras=040a0210",
        "T64LADDER,CANDIDATE_READBACK,pass=1,readbacks=040a1c10:040a1c10:040a0210:040a0210",
        "T64LADDER,RESTORE,profile=pak_slow_control,attempted=1,pass=1,readbacks=040a1c10:040a1c10:040a1c10:040a1c10",
        "T64LADDER,CANARY,stage=after_restore,island_pass=1",
        "T64LADDER,POSITIVE_CONTROL,region=pak,words=131072,wrong=131070,first=00400000,expected_nonzero=1",
    ])
    for chip in (0, 2, 4, 6):
        rows.append(f"T64LADDER,FINAL,chip={chip},raw=040a1c10,boot=040a1c10,match=1")
    return rows


def ri_records() -> list[str]:
    rows = [
        "T64LADDER,START,rom=t64_rdram_timing_ladder_probe_v1,build_id=test,profile=ri_refresh,usb_log=1,artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,residuals=no_physical_execution|no_new_PHYS_integrity_or_timing_observation|no_EMU_or_SIM_execution|no_throughput_claim|no_independent_review",
        "T64LADDER,META,schema=t64_rdram_timing_ladder_v1,field=clean,value=51,boot_clean=52,boot_dirty=54,boot_raw=00003634,mask=00010000,global=1,chips=0/2/4/6,dwell_ms=1000/10000/60000,reps=7,count_hz=46875000,metrics=row_hit/row_miss/sequential_fill/pi64k/sp64k/pi_sp_concurrent",
        "T64LADDER,REGISTER,phase=boot,raw=00003634,clean=52,dirty=54,bank16=0",
        "T64LADDER,ADDR,layout=chip0_preflight,pass=1,heap_top=00060000,stack=001ffff0,text_end=00020000,data_end=00030000,bss_end=00040000",
    ]
    for stage in ("boot", "pre_candidate", "1s", "10s", "60s", "restored"):
        for chip in (0, 2, 4, 6):
            rows.append(f"T64LADDER,INTEGRITY,stage={stage},chip={chip},pass=1,wrong=0")
        rows.append(f"T64LADDER,CANARY,stage={stage},code_crc=12345678,code_match=1,stack_pass=1,island_pass=1")
    rows.extend([
        "T64LADDER,TRY,field=clean,value=51,boot_raw=00003634,before_raw=00003634,candidate_raw=00003633",
        "T64LADDER,REGISTER,phase=candidate,raw=00013633,expected_raw=00003633,masked_match=1,bank16=1",
    ])
    for point, elapsed in (("1s", 1000), ("10s", 10000), ("60s", 60000)):
        rows.append(f"T64LADDER,DWELL,at={point},elapsed_ms={elapsed},raw=00013633,bank16=1,other_bits_match=1,pass=1")
    for condition in ("boot", "candidate"):
        for metric in ("row_hit", "row_miss", "sequential_fill", "pi64k", "sp64k", "pi_sp_concurrent"):
            for rep in range(1, 8):
                rows.append(f"T64LADDER,SAMPLE,condition={condition},chip=2,metric={metric},rep={rep},ticks=10000")
        rows.append(f"T64LADDER,TAIL,condition={condition},metric=pi_tail8k,n=896,"
                    "min=30000,p50=30100,p95=30500,p99=31000,max=32000")
    rows.extend([
        "T64LADDER,RESTORE,profile=ri_refresh,attempted=1,pass=1,boot_raw=00003634,readback_raw=00013634,bank16=1",
        "T64LADDER,REGISTER,phase=final,raw=00013634,boot_raw=00003634,masked_match=1,bank16=1",
    ])
    return rows


def chip2_records() -> list[str]:
    rows = [
        "T64LADDER,START,rom=t64_rdram_timing_ladder_probe_v1,build_id=test,profile=chip2_tight,usb_log=1,artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,residuals=no_physical_execution|no_new_PHYS_integrity_or_timing_observation|no_EMU_or_SIM_execution|no_throughput_claim|no_independent_review",
        "T64LADDER,META,schema=t64_rdram_timing_ladder_v1,boot=1/7/10/4,candidate=1/1/1/1,selector=2,coupled=2,check_words=131072,count_hz=46875000,dwell_ms=0,reps=7,metrics=row_hit/row_miss/sequential_fill/pi64k/sp64k/pi_sp_concurrent",
        "T64LADDER,ADDR,layout=chip0_preflight,pass=1,heap_top=00060000,stack=001ffff0,text_end=00020000,data_end=00030000,bss_end=00040000",
        "T64LADDER,CANARY,stage=before,code_crc=12345678,code_match=1,stack_pass=1,island_pass=1",
        "T64LADDER,TRY,profile=chip2_tight,selector=2,ras=10101010",
        "T64LADDER,CANDIDATE_READBACK,pass=1,readbacks=040a1c10:10101010:040a1c10:040a1c10",
        "T64LADDER,RESTORE,profile=chip2_tight,attempted=1,pass=1,readbacks=040a1c10:040a1c10:040a1c10:040a1c10",
        "T64LADDER,CANARY,stage=after_restore,code_crc=12345678,code_match=1,stack_pass=1,island_pass=1",
    ]
    for chip in (0, 2, 4, 6):
        rows.append(f"T64LADDER,BOOT,chip={chip},raw=040a1c10,expected=040a1c10,match=1")
        rows.append(f"T64LADDER,FINAL,chip={chip},raw=040a1c10,boot=040a1c10,match=1")
    for stage in ("boot", "pre_candidate", "candidate", "restored"):
        for chip in (0, 2, 4, 6):
            rows.append(f"T64LADDER,INTEGRITY,stage={stage},chip={chip},pass=1,wrong=0")
        rows.append(f"T64LADDER,CANARY,stage={stage},code_crc=12345678,code_match=1,stack_pass=1,island_pass=1")
    for condition in ("boot", "candidate", "restored"):
        for metric in ("row_hit", "row_miss", "sequential_fill", "pi64k", "sp64k", "pi_sp_concurrent"):
            for rep in range(1, 8):
                rows.append(f"T64LADDER,SAMPLE,condition={condition},chip=2,metric={metric},rep={rep},ticks=10000")
    return rows


class Chip2StrictStopTests(unittest.TestCase):
    def test_chip2_fixture_passes(self) -> None:
        self.assertTrue(verify_bytes(capture(chip2_records()), "chip2_tight")["passed"])

    def test_wrong_chip2_candidate_readback_fails(self) -> None:
        rows = [row.replace("10101010:040a1c10", "040a1c10:040a1c10")
                if row.startswith("T64LADDER,CANDIDATE_READBACK") else row
                for row in chip2_records()]
        result = verify_bytes(capture(rows), "chip2_tight")
        self.assertFalse(result["passed"])
        self.assertTrue(any("candidate selector 2" in error for error in result["errors"]))

    def test_missing_chip2_restored_samples_fails(self) -> None:
        rows = [row for row in chip2_records()
                if not row.startswith("T64LADDER,SAMPLE,condition=restored")]
        result = verify_bytes(capture(rows), "chip2_tight")
        self.assertFalse(result["passed"])
        self.assertTrue(any("sample set incomplete" in error for error in result["errors"]))


class PakStrictStopTests(unittest.TestCase):
    def assert_rejected(self, rows: list[str], reason: str = "") -> None:
        result = verify_bytes(capture(rows), "pak_slow_control")
        self.assertFalse(result["passed"], result)
        if reason:
            self.assertTrue(any(reason in error for error in result["errors"]), result["errors"])

    def test_positive_control_fixture_passes(self) -> None:
        self.assertTrue(verify_bytes(capture(pak_records()), "pak_slow_control")["passed"])

    def test_missing_four_selector_boot_readback_fails(self) -> None:
        rows = pak_records()
        rows.remove(next(row for row in rows if ",BOOT,chip=6," in row))
        self.assert_rejected(rows, "all four selectors")

    def test_wrong_candidate_selector_readback_fails(self) -> None:
        rows = pak_records()
        at = next(i for i, row in enumerate(rows) if ",CANDIDATE_READBACK," in row)
        rows[at] = rows[at].replace("040a0210", "040a1c10")
        self.assert_rejected(rows, "candidate selector")

    def test_canary_change_fails(self) -> None:
        rows = pak_records()
        at = next(i for i, row in enumerate(rows) if "stage=after_restore" in row)
        rows[at] = rows[at].replace("island_pass=1", "island_pass=0")
        self.assert_rejected(rows, "canary/island")

    def test_zero_positive_control_errors_fails(self) -> None:
        rows = pak_records()
        at = next(i for i, row in enumerate(rows) if ",POSITIVE_CONTROL," in row)
        rows[at] = rows[at].replace("wrong=131070", "wrong=0")
        self.assert_rejected(rows, "mismatch count")

    def test_out_of_region_positive_control_address_fails(self) -> None:
        rows = pak_records()
        at = next(i for i, row in enumerate(rows) if ",POSITIVE_CONTROL," in row)
        rows[at] = rows[at].replace("first=00400000", "first=00200000")
        self.assert_rejected(rows, "outside the Pak region")

    def test_missing_restore_fails(self) -> None:
        rows = [row for row in pak_records() if ",RESTORE," not in row]
        self.assert_rejected(rows, "RESTORE")

    def test_wrong_restore_readback_fails(self) -> None:
        rows = pak_records()
        at = next(i for i, row in enumerate(rows) if ",RESTORE," in row)
        rows[at] = rows[at].replace("pass=1", "pass=0")
        self.assert_rejected(rows, "Pak restore")

    def test_missing_final_selector_readback_fails(self) -> None:
        rows = [row for row in pak_records() if ",FINAL,chip=6," not in row]
        self.assert_rejected(rows, "final readback")

    def test_framing_error_fails(self) -> None:
        result = verify_bytes(capture(pak_records()).replace(b"\n", b"\r\n", 1), "pak_slow_control")
        self.assertFalse(result["passed"])
        self.assertTrue(any("framing" in error for error in result["errors"]))

    def test_missing_done_fails(self) -> None:
        data = capture(pak_records()).rsplit(b"T64LADDER,DONE", 1)[0]
        result = verify_bytes(data, "pak_slow_control")
        self.assertFalse(result["passed"])
        self.assertTrue(any("DONE" in error for error in result["errors"]))


class RIRefreshStrictStopTests(unittest.TestCase):
    def assert_rejected(self, rows: list[str], reason: str = "") -> None:
        result = verify_bytes(capture(rows), "ri_refresh")
        self.assertFalse(result["passed"], result)
        if reason:
            self.assertTrue(any(reason in error for error in result["errors"]), result["errors"])

    def test_clean_rung_fixture_passes(self) -> None:
        self.assertTrue(verify_bytes(capture(ri_records()), "ri_refresh")["passed"])

    def test_missing_refresh_tail_fails(self) -> None:
        rows = [row for row in ri_records() if not row.startswith("T64LADDER,TAIL")]
        self.assert_rejected(rows, "refresh-tail")

    def test_nonmonotone_refresh_tail_fails(self) -> None:
        rows = [row.replace("p95=30500,p99=31000", "p95=31500,p99=31000")
                if row.startswith("T64LADDER,TAIL,condition=boot") else row
                for row in ri_records()]
        self.assert_rejected(rows, "monotone")

    def test_boot_field_mismatch_fails(self) -> None:
        rows = ri_records()
        at = next(i for i, row in enumerate(rows) if "phase=boot" in row)
        rows[at] = rows[at].replace("clean=52", "clean=51")
        self.assert_rejected(rows, "boot register")

    def test_missing_dwell_fails(self) -> None:
        rows = [row for row in ri_records() if "at=10s" not in row]
        self.assert_rejected(rows, "10s")

    def test_integrity_mismatch_fails(self) -> None:
        rows = ri_records()
        at = next(i for i, row in enumerate(rows) if "stage=1s,chip=0" in row)
        rows[at] = rows[at].replace("pass=1,wrong=0", "pass=0,wrong=1")
        self.assert_rejected(rows, "integrity mismatch")

    def test_timeout_fails(self) -> None:
        rows = ri_records()
        rows.insert(5, "T64LADDER,TIMEOUT,stage=1s,chip=0,phase=integrity")
        self.assert_rejected(rows, "timeout")

    def test_exception_restore_fails(self) -> None:
        rows = ri_records()
        rows.insert(5, "T64LADDER,EXCEPTION_RESTORE,profile=ri_refresh,pass=0")
        self.assert_rejected(rows, "exception-restore")

    def test_non_target_register_change_fails(self) -> None:
        rows = ri_records()
        at = next(i for i, row in enumerate(rows) if "phase=candidate" in row)
        rows[at] = rows[at].replace("masked_match=1", "masked_match=0")
        self.assert_rejected(rows, "candidate register")

    def test_missing_raw_sample_fails(self) -> None:
        rows = [row for row in ri_records() if "metric=pi64k,rep=7" not in row]
        self.assert_rejected(rows, "sample set incomplete")

    def test_restore_failure_fails(self) -> None:
        rows = ri_records()
        at = next(i for i, row in enumerate(rows) if ",RESTORE," in row)
        rows[at] = rows[at].replace("pass=1", "pass=0")
        self.assert_rejected(rows, "RI restore")

    def test_bit16_is_the_only_masked_difference(self) -> None:
        rows = ri_records()
        at = next(i for i, row in enumerate(rows) if "phase=final" in row)
        rows[at] = rows[at].replace("raw=00013634", "raw=00023634")
        self.assert_rejected(rows, "")


# The 17 records the Pak slow-control ROM (v9, SHA-256 57cb5372...) emitted on the console at
# 2026-10-29T21:53Z, as captured. The guest's own DONE CRC for them was nonstandard (see below).
CAPTURED_PAK_V9_RECORDS = [
    'T64LADDER,START,rom=t64_rdram_timing_ladder_probe_v1,build_id=rdram-ladder-pak-sense-7-to-8-0aeffc4266,profile=pak_slow_control,usb_log=1,artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,residuals=no_physical_execution|no_new_PHYS_integrity_or_timing_observation|no_EMU_or_SIM_execution|no_throughput_claim|no_independent_review',
    'T64LADDER,META,schema=t64_rdram_timing_ladder_v1,boot=1/7/10/4,candidate=1/8/10/4,selector=4,coupled=4/6,check_words=131072,count_hz=46875000,dwell_ms=0,positive_control=pak_region_errors_expected',
    'T64LADDER,BOOT,chip=0,raw=040a1c10,expected=040a1c10,match=1',
    'T64LADDER,BOOT,chip=2,raw=040a1c10,expected=040a1c10,match=1',
    'T64LADDER,BOOT,chip=4,raw=040a1c10,expected=040a1c10,match=1',
    'T64LADDER,BOOT,chip=6,raw=040a1c10,expected=040a1c10,match=1',
    'T64LADDER,ADDR,layout=chip0_preflight,pass=1,heap_top=00080000,stack=001eff48,text_end=0001b8f0,data_end=00022048,bss_end=00024140',
    'T64LADDER,CANARY,stage=before,code_crc=cfab7c70,island_pass=1',
    'T64LADDER,TRY,profile=pak_slow_control,selector=4,ras=040a0210',
    'T64LADDER,CANDIDATE_READBACK,pass=1,readbacks=040a1c10:040a1c10:040a0210:040a0210',
    'T64LADDER,RESTORE,profile=pak_slow_control,attempted=1,pass=1,readbacks=040a1c10:040a1c10:040a1c10:040a1c10',
    'T64LADDER,CANARY,stage=after_restore,island_pass=1',
    'T64LADDER,POSITIVE_CONTROL,region=pak,words=131072,wrong=131072,first=00400000,expected_nonzero=1',
    'T64LADDER,FINAL,chip=0,raw=040a1c10,boot=040a1c10,match=1',
    'T64LADDER,FINAL,chip=2,raw=040a1c10,boot=040a1c10,match=1',
    'T64LADDER,FINAL,chip=4,raw=040a1c10,boot=040a1c10,match=1',
    'T64LADDER,FINAL,chip=6,raw=040a1c10,boot=040a1c10,match=1',
]


class CapturedPakV9Tests(unittest.TestCase):
    def test_captured_records_pass_once_the_done_crc_is_standard(self) -> None:
        result = verify_bytes(capture(CAPTURED_PAK_V9_RECORDS), "pak_slow_control")
        self.assertTrue(result["passed"], result["errors"])

    def test_candidate_word_is_the_bit_reversed_field_encoding(self) -> None:
        # ras_make bit-reverses each 5-bit field: sense 8 is 0b01000 -> 0b00010, not 8 << 2.
        self.assertEqual(RAS_BOOT, "040a1c10")
        self.assertEqual(RAS_CANDIDATE, "040a0210")
        self.assertTrue(any("ras=040a0210" in line for line in CAPTURED_PAK_V9_RECORDS))

    def test_guest_crc_start_value_must_be_zero(self) -> None:
        table = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ (0xEDB88320 & -(c & 1))
            table.append(c)

        def crc_update(crc: int, data: bytes) -> int:  # benchmarks/n64/rdram_ras_probe/main.c
            crc = ~crc & 0xFFFFFFFF
            for byte in data:
                crc = (crc >> 8) ^ table[(crc ^ byte) & 0xFF]
            return ~crc & 0xFFFFFFFF

        def guest_crc(start: int) -> int:
            crc = start
            for line in CAPTURED_PAK_V9_RECORDS:
                crc = crc_update(crc, (line + "\n").encode())
            return crc

        standard = zlib.crc32("".join(line + "\n" for line in CAPTURED_PAK_V9_RECORDS).encode()) & 0xFFFFFFFF
        self.assertEqual(guest_crc(0xFFFFFFFF), 0xA86F8D75)  # what the v9 ROM printed
        self.assertNotEqual(guest_crc(0xFFFFFFFF), standard)
        self.assertEqual(guest_crc(0), standard)
        source = (Path(__file__).resolve().parents[1] / "benchmarks/n64/rdram_ras_probe/timing_ladder.c").read_text()
        self.assertNotIn("ladder_out_crc = UINT32_C(0xFFFFFFFF)", source)

    def test_ri_refresh_guest_sets_the_pi_reference_crc_before_the_first_timing_panel(self) -> None:
        # The first ri_refresh boot (2026-10-29 22:21Z, ROM f53d8163) stopped at boot_control_timeout_or_dma_error
        # with no SAMPLE record: pi_dma_timed() compares against g_pi_ref_crc, which the ladder never set (0).
        source = (Path(__file__).resolve().parents[1] / "benchmarks/n64/rdram_ras_probe/timing_ladder.c").read_text()
        assign = source.find("g_pi_ref_crc = ")
        panel = source.find('ladder_timing_panel("boot"')
        self.assertNotEqual(assign, -1, "timing_ladder.c never assigns g_pi_ref_crc")
        self.assertNotEqual(panel, -1)
        self.assertLess(assign, panel)
        self.assertIn("pi_reference_mismatch", source)
        # Second boot (22:23Z, ROM 471e1201) hung after the ADDR record: main.c's pi_dma_crc() rewrites the PI
        # domain-1 registers in a read-only build and restores them from g_dom1_boot, which only main.c's
        # main() captures. The ladder has its own main(), so they were restored to zero.
        self.assertNotIn("pi_dma_crc(", source)
        self.assertNotIn("g_dom1_boot", source)
        for register in ("PI_LAT_REG", "PI_PWD_REG", "PI_PGS_REG", "PI_RLS_REG"):
            self.assertNotIn(register, source)


if __name__ == "__main__":
    unittest.main()
