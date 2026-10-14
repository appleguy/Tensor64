"""Synthetic raw-SRAM strict-contract tests; no console or model run is needed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from experiments.t64_quality.verify_resident_rsp_block_physical_sram_v2 import (
    BLOCK_STAGES,
    HEAD_STAGES,
    NOMINAL_TICKS_PER_SECOND,
    RDRAM_BYTES,
    ROM_MAGIC,
    U32_MAX,
    verify,
)

MAGIC = b"T64HW02\x00"
DONE = 0x444F4E45
IMAGE_BYTES = 32768
PAYLOAD_START = 32
TRAILER_JOURNAL_START = IMAGE_BYTES - 64 - 608 - 64 - 64
BASE_TICK = 0xFFFFFFF0
VARIANTS = ("independent", "shared")
BLOCK_TICKS = 500
HEAD_TICKS = 100


def tick(value: int) -> int:
    return value & U32_MAX


def source_hashes() -> dict[str, str]:
    return {"rsp_block.c": "a" * 64, "rsp_attention.S": "b" * 64}


BUILD_ID = "t64rom1:rb2" + hashlib.sha256(
    json.dumps(source_hashes(), sort_keys=True).encode("utf-8")
).hexdigest()[:20]


def make_rom() -> bytes:
    data = bytearray(0x1000)
    data[:4] = ROM_MAGIC
    data[0x3B:0x3E] = b"NZL"
    data[0x100:0x100 + len(BUILD_ID)] = BUILD_ID.encode("ascii")
    return bytes(data)


def make_manifest(rom: bytes, elf: bytes) -> dict[str, object]:
    hashes = source_hashes()
    return {
        "schema": "tensor64-resident-rsp-block-build-v2",
        "rom_build_id": BUILD_ID,
        "rom_sha256": hashlib.sha256(rom).hexdigest(),
        "elf_sha256": hashlib.sha256(elf).hexdigest(),
        "rom_bytes": len(rom),
        "source_sha256": hashes,
        "commit_sha": "c" * 40,
        "source_fingerprint": hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "numerical_contract": "synthetic resident RSP block v2 fixture",
        "physical_upload_performed": False,
        "physical_measurement_taken": False,
        "synthetic_weights": True,
        "console_timing_verified": False,
    }


def setup_row() -> str:
    return (
        "T64BENCH,RB2_SETUP,d=512,q_heads=8,kv_heads=2,head_dim=64,ffn=1024,"
        "ctx=128,physical_layers=1,loops=4,variants=2,kv_bits=8,tile_rows=8,"
        "tile_cols=64,head_rank=128,vocab=8192,seed=0x64b10c01,"
        "pi_weight_bytes=0,scale_q=15,linear_output_q=6,act_qmax=8191,"
        "query_qmax=8191,prob_qmax=32767,attention_backend=rsp_kv_cpu_softmax"
    )


def _interval_row(prefix: str, variant: str, scope: str, start: int,
                  ticks: int) -> str:
    end = tick(start + ticks)
    return (f"T64BENCH,{prefix},variant={variant},scope={scope},start={start},"
            f"end={end},ticks={ticks}")


def synthetic_rows(base: int = BASE_TICK) -> list[str]:
    bases = {"independent": base, "shared": tick(base + 700)}
    rows = [
        "META,rom_build_id=" + BUILD_ID,
        "META,schema=resident_rsp_block_v2",
        (f"T64BENCH,START,rdram_bytes={RDRAM_BYTES},expansion_pak=1,"
         f"ticks_per_sec={NOMINAL_TICKS_PER_SECOND}"),
        setup_row(),
        "T64BENCH,RB2_VARIANT,variant=independent,kv_histories=4,kv_share_loops=0",
        "T64BENCH,RB2_VARIANT,variant=shared,kv_histories=1,kv_share_loops=1",
    ]

    for variant in VARIANTS:
        start = bases[variant]
        rows.append(_interval_row("RB2_TOTAL", variant, "block", start, BLOCK_TICKS))
        rows.append(_interval_row("RB2_TOTAL", variant, "head", tick(start + 510), HEAD_TICKS))

    for variant in VARIANTS:
        rows.extend([
            (f"T64BENCH,RB2_LINEAR,variant={variant},scope=block,calls=28,"
             "macs=8912896,quant_ticks=20,cache_ticks=30,rsp_ticks=200,finish_ticks=40"),
            (f"T64BENCH,RB2_LINEAR,variant={variant},scope=head,calls=2,"
             "macs=1114112,quant_ticks=5,cache_ticks=5,rsp_ticks=50,finish_ticks=5"),
            (f"T64BENCH,RB2_ATTENTION,variant={variant},calls=4,q_quant_ticks=30,"
             "k_rsp_ticks=80,softmax_ticks=25,v_rsp_ticks=90,finish_ticks=20,cache_ticks=15"),
        ])

    for variant in VARIANTS:
        base_tick = bases[variant]
        for index, stage in enumerate(name for _loop in range(4) for name in BLOCK_STAGES):
            loop = index // len(BLOCK_STAGES)
            start = tick(base_tick + 5 + index * 4)
            rows.append(
                f"T64BENCH,RB2_STAGE,variant={variant},loop={loop},stage={stage},"
                f"start={start},end={tick(start + 2)},ticks=2")
        head_start = tick(base_tick + 520)
        for index, stage in enumerate(HEAD_STAGES):
            start = tick(head_start + 10 + index * 25)
            rows.append(
                f"T64BENCH,RB2_STAGE,variant={variant},loop=4,stage={stage},"
                f"start={start},end={tick(start + 5)},ticks=5")

    for variant in VARIANTS:
        rows.extend([
            (f"T64BENCH,RB2_COMPARE,variant={variant},scope=block,elements=512,"
             "bit_exact=1,first_bad=0,actual_crc=1234abcd,reference_crc=1234abcd"),
            (f"T64BENCH,RB2_COMPARE,variant={variant},scope=head,elements=8192,"
             "bit_exact=1,first_bad=0,actual_crc=deadbeef,reference_crc=deadbeef"),
            (f"T64BENCH,RB2_HEAP,variant={variant},heap_total_bytes=7000000,"
             "heap_peak_used_bytes=1000000,heap_min_remaining_bytes=6000000,"
             "nonheap_reserved_bytes=1388608,rdram_accounted_highwater_bytes=2388608,"
             "samples=67,instrumentation=post_stage"),
            f"T64BENCH,RB2_GUARDS,variant={variant},passed=1",
        ])
    rows.extend([
        "STATUS,resident_rsp_block,passed",
        "T64BENCH,RESIDENT_RSP_BLOCK_DONE,1",
    ])
    return rows


def make_sram(rows: list[str]) -> bytes:
    payload = ("\n".join(rows) + "\n").encode("utf-8")
    if PAYLOAD_START + len(payload) > TRAILER_JOURNAL_START:
        raise AssertionError("synthetic payload unexpectedly exceeds SRAM log space")
    header = MAGIC + struct.pack(
        ">6I", len(payload), zlib.crc32(payload) & U32_MAX, DONE, 2,
        NOMINAL_TICKS_PER_SECOND, 2,
    )
    return (header + payload).ljust(IMAGE_BYTES, b"\x00")


def replace_row(rows: list[str], prefix: str, match: str, replacement: str) -> list[str]:
    output = list(rows)
    indexes = [index for index, row in enumerate(output)
               if row.startswith(prefix) and match in row]
    if len(indexes) != 1:
        raise AssertionError(f"fixture expected one row matching {match!r}, found {len(indexes)}")
    output[indexes[0]] = output[indexes[0]].replace(match, replacement, 1)
    return output


class ResidentRspBlockStrictSRAM(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.rom = make_rom()
        self.elf = b"synthetic-RSP-block-ELF-fixture"
        self.manifest = make_manifest(self.rom, self.elf)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_verify(self, rows: list[str] | None = None, *, image: bytes | None = None,
                   rom: bytes | None = None, manifest: dict[str, object] | None = None,
                   elf: bytes | None = None) -> dict[str, object]:
        rom_data = self.rom if rom is None else rom
        manifest_data = self.manifest if manifest is None else manifest
        elf_data = self.elf if elf is None else elf
        paths = {
            "sram": self.directory / "capture.sav",
            "rom": self.directory / "capture.z64",
            "manifest": self.directory / "manifest.json",
            "elf": self.directory / "capture.elf",
        }
        paths["sram"].write_bytes(image if image is not None else make_sram(
            synthetic_rows() if rows is None else rows))
        paths["rom"].write_bytes(rom_data)
        paths["manifest"].write_text(json.dumps(manifest_data), encoding="utf-8")
        paths["elf"].write_bytes(elf_data)
        return verify(paths["sram"], paths["rom"], paths["manifest"], paths["elf"])

    def test_valid_capture_preserves_both_variants_and_nominal_display_only(self) -> None:
        report = self.run_verify()
        self.assertEqual(report["status"], "accepted_strict_local_schema")
        self.assertEqual(report["timing_class"], "raw_guest_CP0_Count_ticks_nominal_clock")
        self.assertTrue(report["nominal_ms_is_display_conversion_only"])
        self.assertFalse(report["heldout_calibrated_throughput_claimed"])
        self.assertTrue(report["external_physical_capture_provenance_required"])
        self.assertTrue(report["synthetic_weights"])
        self.assertFalse(report["console_timing_verified"])
        self.assertEqual(len(report["stage_rows_raw_ticks_and_nominal_ms"]), 126)
        totals = report["totals_raw_ticks_and_nominal_ms"]
        self.assertEqual(totals["independent"]["block"]["ticks"], BLOCK_TICKS)
        self.assertEqual(totals["shared"]["head"]["ticks"], HEAD_TICKS)
        self.assertEqual(totals["independent"]["block"]["nominal_ms"], round(
            BLOCK_TICKS * 1000 / NOMINAL_TICKS_PER_SECOND, 6))
        self.assertEqual(report["variant_configurations"]["independent"]["kv_histories"], 4)
        self.assertEqual(report["variant_configurations"]["shared"]["kv_share_loops"], 1)
        self.assertEqual(report["linear_raw_counts_and_ticks"]["independent"]["block"]["macs"],
                         8_912_896)
        self.assertEqual(report["attention_raw_counts_and_ticks"]["shared"]["calls"], 4)
        self.assertTrue(all(report["guard_checks_passed"].values()))
        self.assertTrue(all(report["comparisons"][v][s]["actual_crc"] ==
                            report["comparisons"][v][s]["reference_crc"]
                            for v in VARIANTS for s in ("block", "head")))
        self.assertEqual(report["heap"]["shared"]["rdram_accounted_highwater_bytes"], 2388608)
        self.assertTrue(report["elf_sha256_checked"])

    def test_raw_payload_corruption_fails_sram_crc(self) -> None:
        image = bytearray(make_sram(synthetic_rows()))
        image[PAYLOAD_START + 10] ^= 1
        with self.assertRaisesRegex(ValueError, "CRC32"):
            self.run_verify(image=bytes(image))

    def test_manifest_rom_build_identity_and_header_are_bound(self) -> None:
        bad = dict(self.manifest)
        bad["schema"] = "tensor64-resident-block-build-v1"
        with self.assertRaisesRegex(ValueError, "manifest schema"):
            self.run_verify(manifest=bad)

        wrong_header = bytearray(self.rom)
        wrong_header[0] ^= 1
        wrong_header = bytes(wrong_header)
        with self.assertRaisesRegex(ValueError, "ROM header"):
            self.run_verify(rom=wrong_header, manifest=make_manifest(wrong_header, self.elf))

        wrong_country = bytearray(self.rom)
        wrong_country[0x3B:0x3E] = b"USA"
        wrong_country = bytes(wrong_country)
        with self.assertRaisesRegex(ValueError, "ROM header"):
            self.run_verify(rom=wrong_country,
                            manifest=make_manifest(wrong_country, self.elf))

        bad = dict(self.manifest)
        bad["rom_build_id"] = "t64rom1:rb2" + "f" * 20
        with self.assertRaisesRegex(ValueError, "source fingerprint"):
            self.run_verify(manifest=bad)

        bad = dict(self.manifest)
        bad["rom_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "ROM SHA-256"):
            self.run_verify(manifest=bad)

    def test_missing_or_duplicated_variant_records_fail(self) -> None:
        rows = synthetic_rows()
        rows.remove("T64BENCH,RB2_VARIANT,variant=shared,kv_histories=1,kv_share_loops=1")
        with self.assertRaisesRegex(ValueError, "expected exactly 2"):
            self.run_verify(rows)

        rows = synthetic_rows()
        rows.append("T64BENCH,RB2_VARIANT,variant=independent,kv_histories=4,kv_share_loops=0")
        with self.assertRaisesRegex(ValueError, "expected exactly 2"):
            self.run_verify(rows)

        rows = replace_row(rows=synthetic_rows(), prefix="T64BENCH,RB2_GUARDS,",
                           match="variant=shared", replacement="variant=independent")
        with self.assertRaisesRegex(ValueError, "RB2_GUARDS variant"):
            self.run_verify(rows)

    def test_stage_order_and_interval_containment_are_strict(self) -> None:
        rows = synthetic_rows()
        first = next(i for i, row in enumerate(rows)
                     if row.startswith("T64BENCH,RB2_STAGE,variant=independent,"))
        rows[first] = rows[first].replace("stage=rms_attn", "stage=q", 1)
        with self.assertRaisesRegex(ValueError, "order/name mismatch"):
            self.run_verify(rows)

        rows = synthetic_rows()
        first = next(i for i, row in enumerate(rows)
                     if row.startswith("T64BENCH,RB2_STAGE,variant=independent,"))
        start = tick(BASE_TICK + BLOCK_TICKS)
        rows[first] = (f"T64BENCH,RB2_STAGE,variant=independent,loop=0,stage=rms_attn,"
                       f"start={start},end={tick(start + 2)},ticks=2")
        with self.assertRaisesRegex(ValueError, "outside its enclosing total interval"):
            self.run_verify(rows)

        rows = synthetic_rows()
        first, second = [i for i, row in enumerate(rows)
                         if row.startswith("T64BENCH,RB2_STAGE,variant=independent,")][:2]
        start = tick(BASE_TICK + 6)
        rows[second] = (f"T64BENCH,RB2_STAGE,variant=independent,loop=0,stage=q,"
                        f"start={start},end={tick(start + 2)},ticks=2")
        with self.assertRaisesRegex(ValueError, "overlaps or precedes"):
            self.run_verify(rows)

    def test_compare_bit_exact_flag_and_crc_must_match(self) -> None:
        rows = replace_row(
            synthetic_rows(), "T64BENCH,RB2_COMPARE,",
            "variant=shared,scope=head,elements=8192,bit_exact=1",
            "variant=shared,scope=head,elements=8192,bit_exact=0")
        with self.assertRaisesRegex(ValueError, "bit-exact"):
            self.run_verify(rows)

        rows = replace_row(
            synthetic_rows(), "T64BENCH,RB2_COMPARE,",
            "variant=shared,scope=head,elements=8192,bit_exact=1,first_bad=0,"
            "actual_crc=deadbeef",
            "variant=shared,scope=head,elements=8192,bit_exact=1,first_bad=0,"
            "actual_crc=deadbeee")
        with self.assertRaisesRegex(ValueError, "CRCs are zero or disagree"):
            self.run_verify(rows)

    def test_failed_status_and_error_rows_are_rejected(self) -> None:
        rows = synthetic_rows()
        rows[rows.index("STATUS,resident_rsp_block,passed")] = "STATUS,resident_rsp_block,failed"
        with self.assertRaisesRegex(ValueError, "terminal STATUS"):
            self.run_verify(rows)

        with self.assertRaisesRegex(ValueError, "error, failure, or truncated"):
            self.run_verify(synthetic_rows() + ["T64BENCH,RB2_FAIL,variant=shared,reason=timeout"])

        rows = synthetic_rows()
        rows[-1] = "T64BENCH,RESIDENT_RSP_BLOCK_DONE,0"
        with self.assertRaisesRegex(ValueError, "terminal DONE"):
            self.run_verify(rows)

    def test_counter_width_and_half_range_overflow_are_rejected(self) -> None:
        rows = synthetic_rows()
        first = next(i for i, row in enumerate(rows)
                     if row.startswith("T64BENCH,RB2_TOTAL,variant=independent,scope=block,"))
        rows[first] = rows[first].replace("ticks=500", "ticks=4294967296")
        with self.assertRaisesRegex(ValueError, "32-bit counter width"):
            self.run_verify(rows)

        rows = synthetic_rows()
        first = next(i for i, row in enumerate(rows)
                     if row.startswith("T64BENCH,RB2_TOTAL,variant=independent,scope=block,"))
        rows[first] = (f"T64BENCH,RB2_TOTAL,variant=independent,scope=block,start={BASE_TICK},"
                       f"end={tick(BASE_TICK + (1 << 31))},ticks={1 << 31}")
        with self.assertRaisesRegex(ValueError, "inconsistent or ambiguous"):
            self.run_verify(rows)

    def test_heap_highwater_and_linear_attention_atom_sums_are_bounded(self) -> None:
        rows = replace_row(
            synthetic_rows(), "T64BENCH,RB2_HEAP,",
            "variant=independent,heap_total_bytes=7000000,heap_peak_used_bytes=1000000,"
            "heap_min_remaining_bytes=6000000,nonheap_reserved_bytes=1388608,"
            "rdram_accounted_highwater_bytes=2388608",
            "variant=independent,heap_total_bytes=7000000,heap_peak_used_bytes=1000000,"
            "heap_min_remaining_bytes=6000000,nonheap_reserved_bytes=1388608,"
            "rdram_accounted_highwater_bytes=8388608")
        with self.assertRaisesRegex(ValueError, "accounting/sampling"):
            self.run_verify(rows)

        rows = replace_row(
            synthetic_rows(), "T64BENCH,RB2_LINEAR,",
            "variant=independent,scope=block,calls=28,macs=8912896,quant_ticks=20",
            "variant=independent,scope=block,calls=28,macs=8912896,quant_ticks=500")
        with self.assertRaisesRegex(ValueError, "RB2_LINEAR.*atom ticks exceed"):
            self.run_verify(rows)

        rows = replace_row(
            synthetic_rows(), "T64BENCH,RB2_ATTENTION,",
            "variant=independent,calls=4,q_quant_ticks=30",
            "variant=independent,calls=4,q_quant_ticks=500")
        with self.assertRaisesRegex(ValueError, "ATTENTION.*atom ticks exceed"):
            self.run_verify(rows)

    def test_unexpected_row_and_wrong_setup_geometry_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected telemetry record"):
            self.run_verify(synthetic_rows() + ["T64BENCH,UNEXPECTED,x=1"])

        rows = replace_row(synthetic_rows(), "T64BENCH,RB2_SETUP,",
                           "ctx=128", "ctx=127")
        with self.assertRaisesRegex(ValueError, "RB2_SETUP.ctx"):
            self.run_verify(rows)


if __name__ == "__main__":
    unittest.main()
