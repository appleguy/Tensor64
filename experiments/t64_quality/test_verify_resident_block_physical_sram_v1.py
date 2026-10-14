"""Synthetic raw-SRAM contract tests; no console or model run is required."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from experiments.t64_quality.verify_resident_block_physical_sram_v1 import (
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
RUN = 0x52554E21
IMAGE_BYTES = 32768
PAYLOAD_START = 32
TRAILER_JOURNAL_START = IMAGE_BYTES - 64 - 608 - 64 - 64
BLOCK_TICKS = 500
HEAD_TICKS = 100
BASE_TICK = 0xFFFFFFF0


def tick(value: int) -> int:
    return value & U32_MAX


def source_hashes() -> dict[str, str]:
    return {"source.c": "a" * 64, "kernel.S": "b" * 64}


BUILD_ID = "t64rom1:rb1" + hashlib.sha256(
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
        "schema": "tensor64-resident-block-build-v1",
        "rom_build_id": BUILD_ID,
        "rom_sha256": hashlib.sha256(rom).hexdigest(),
        "elf_sha256": hashlib.sha256(elf).hexdigest(),
        "rom_bytes": len(rom),
        "source_sha256": hashes,
        "commit_sha": "c" * 40,
        "source_fingerprint": hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "numerical_contract": "synthetic resident-block test contract",
        "kv_bits": 8,
        "kv_histories": 4,
        "kv_share_loops": False,
        "physical_upload_performed": False,
        "physical_measurement_taken": False,
        "synthetic_weights": True,
        "warmups": 1,
        "cflags": "-O2 -fno-fast-math -ffp-contract=off",
        "console_timing_verified": False,
    }


def synthetic_rows(base: int = BASE_TICK) -> list[str]:
    rows = [
        "META,rom_build_id=" + BUILD_ID,
        "META,schema=resident_recurrent_block_v1",
        (f"T64BENCH,START,rdram_bytes={RDRAM_BYTES},expansion_pak=1,"
         f"ticks_per_sec={NOMINAL_TICKS_PER_SECOND}"),
        ("T64BENCH,RB_SETUP,d=512,q_heads=8,kv_heads=2,head_dim=64,ffn=1024,"
         "ctx=128,physical_layers=1,loops=4,kv_histories=4,kv_bits=8,"
         "kv_share_loops=0,tile_rows=8,tile_cols=64,head_rank=128,vocab=8192,"
         "seed=0x64b10c01,attention_backend=cpu,pi_weight_bytes=0"),
    ]
    block_end = tick(base + BLOCK_TICKS)
    rows.extend([
        f"T64BENCH,RB_TOTAL,scope=block,start={base},end={block_end},ticks={BLOCK_TICKS}",
        "T64BENCH,RB_LINEAR,scope=block,calls=28,macs=8912896,"
        "quant_ticks=20,cache_ticks=30,rsp_ticks=200,scale_ticks=40",
    ])
    for index, stage in enumerate(name for _loop in range(4) for name in BLOCK_STAGES):
        loop = index // len(BLOCK_STAGES)
        offset = 5 + index * 4
        start = tick(base + offset)
        end = tick(start + 2)
        rows.append(f"T64BENCH,RB_STAGE,loop={loop},stage={stage},"
                    f"start={start},end={end},ticks=2")
    head_start = tick(base + 600)
    rows.extend([
        f"T64BENCH,RB_TOTAL,scope=head,start={head_start},"
        f"end={tick(head_start + HEAD_TICKS)},ticks={HEAD_TICKS}",
        "T64BENCH,RB_LINEAR,scope=head,calls=2,macs=1114112,"
        "quant_ticks=5,cache_ticks=5,rsp_ticks=50,scale_ticks=5",
    ])
    for index, stage in enumerate(HEAD_STAGES):
        start = tick(head_start + 10 + index * 25)
        end = tick(start + 5)
        rows.append(f"T64BENCH,RB_STAGE,loop=4,stage={stage},"
                    f"start={start},end={end},ticks=5")
    rows.extend([
        "T64BENCH,RB_COMPARE,scope=block,elements=512,bit_exact=1,first_bad=0,"
        "actual_crc=1234abcd,reference_crc=1234abcd",
        "T64BENCH,RB_COMPARE,scope=head,elements=8192,bit_exact=1,first_bad=0,"
        "actual_crc=deadbeef,reference_crc=deadbeef",
        ("T64BENCH,RB_HEAP,heap_total_bytes=7000000,heap_peak_used_bytes=1000000,"
         "heap_min_remaining_bytes=6000000,nonheap_reserved_bytes=1388608,"
         "rdram_accounted_highwater_bytes=2388608,samples=67,instrumentation=post_stage"),
        "T64BENCH,RB_GUARDS,passed=1",
        "STATUS,resident_recurrent_block,passed",
        "T64BENCH,RESIDENT_BLOCK_DONE,1",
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


def record_with_updates(row: str, updates: dict[str, str]) -> str:
    prefix, *fields = row.split(",")
    second = fields.pop(0)
    values = dict(field.split("=", 1) for field in fields)
    values.update(updates)
    return ",".join([prefix, second] + [f"{key}={value}" for key, value in values.items()])


class ResidentBlockStrictSRAM(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.rom = make_rom()
        self.elf = b"synthetic-elf-for-optional-identity"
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

    def test_valid_wraparound_capture_preserves_raw_timing_without_rate_claim(self) -> None:
        report = self.run_verify()
        self.assertEqual(report["status"], "accepted_strict_local_schema")
        self.assertEqual(report["totals_raw_ticks"]["block"], {
            "start": BASE_TICK, "end": tick(BASE_TICK + BLOCK_TICKS), "ticks": BLOCK_TICKS,
        })
        self.assertEqual(len(report["stage_rows_raw_ticks"]), 63)
        self.assertEqual(report["linear_raw_counts_and_ticks"]["block"]["macs"], 8_912_896)
        self.assertEqual(report["linear_raw_counts_and_ticks"]["head"]["macs"], 1_114_112)
        self.assertEqual(report["timing_class"], "raw_guest_CP0_Count_ticks_nominal_clock")
        self.assertFalse(report["heldout_calibrated_throughput_claimed"])
        self.assertTrue(report["external_physical_capture_provenance_required"])

    def test_optional_elf_hash_is_checked_when_supplied(self) -> None:
        report = self.run_verify()
        self.assertTrue(report["elf_sha256_checked"])
        with self.assertRaisesRegex(ValueError, "ELF SHA-256"):
            self.run_verify(elf=b"different elf")

    def test_raw_payload_corruption_fails_crc(self) -> None:
        image = bytearray(make_sram(synthetic_rows()))
        image[PAYLOAD_START + 10] ^= 1
        with self.assertRaisesRegex(ValueError, "CRC32"):
            self.run_verify(image=bytes(image))

    def test_run_marker_and_trailer_overlap_are_rejected(self) -> None:
        image = bytearray(make_sram(synthetic_rows()))
        struct.pack_into(">I", image, 16, RUN)
        with self.assertRaisesRegex(ValueError, "DONE"):
            self.run_verify(image=bytes(image))

        image = bytearray(make_sram(synthetic_rows()))
        struct.pack_into(">I", image, 28, 1)
        with self.assertRaisesRegex(ValueError, "trailer layout"):
            self.run_verify(image=bytes(image))

        image = bytearray(make_sram(synthetic_rows()))
        oversized = TRAILER_JOURNAL_START - PAYLOAD_START + 1
        struct.pack_into(">I", image, 8, oversized)
        struct.pack_into(">I", image, 12,
                         zlib.crc32(image[PAYLOAD_START:PAYLOAD_START + oversized]) & U32_MAX)
        with self.assertRaisesRegex(ValueError, "overlaps trailer"):
            self.run_verify(image=bytes(image))

    def test_start_and_setup_geometry_are_exact(self) -> None:
        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows) if row.startswith("T64BENCH,START,"))
        rows[i] = rows[i].replace("expansion_pak=1", "expansion_pak=0")
        with self.assertRaisesRegex(ValueError, "8 MiB, Expansion Pak"):
            self.run_verify(rows)

        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows) if row.startswith("T64BENCH,RB_SETUP,"))
        rows[i] = rows[i].replace("ctx=128", "ctx=127")
        with self.assertRaisesRegex(ValueError, "RB_SETUP.ctx"):
            self.run_verify(rows)

    def test_linear_counts_macs_and_compare_signatures_fail_closed(self) -> None:
        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows)
                 if row.startswith("T64BENCH,RB_LINEAR,scope=block,"))
        rows[i] = rows[i].replace("calls=28", "calls=27")
        with self.assertRaisesRegex(ValueError, "calls/MACs"):
            self.run_verify(rows)

        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows)
                 if row.startswith("T64BENCH,RB_COMPARE,scope=head,"))
        rows[i] = rows[i].replace("actual_crc=deadbeef", "actual_crc=00000000")
        with self.assertRaisesRegex(ValueError, "CRCs are zero or disagree"):
            self.run_verify(rows)

    def test_missing_duplicate_extra_and_reordered_stages_are_rejected(self) -> None:
        rows = synthetic_rows()
        first = next(i for i, row in enumerate(rows) if row.startswith("T64BENCH,RB_STAGE,"))
        del rows[first]
        with self.assertRaisesRegex(ValueError, "expected exactly 63"):
            self.run_verify(rows)

        rows = synthetic_rows()
        first_row = next(row for row in rows if row.startswith("T64BENCH,RB_STAGE,"))
        rows.append(first_row)
        with self.assertRaisesRegex(ValueError, "expected exactly 63"):
            self.run_verify(rows)

        rows = synthetic_rows()
        first = next(i for i, row in enumerate(rows) if row.startswith("T64BENCH,RB_STAGE,"))
        rows[first] = rows[first].replace("stage=rms_attn", "stage=extra_stage")
        with self.assertRaisesRegex(ValueError, "order/name mismatch"):
            self.run_verify(rows)

        rows = synthetic_rows()
        first, second = [i for i, row in enumerate(rows)
                         if row.startswith("T64BENCH,RB_STAGE,")][:2]
        rows[second] = record_with_updates(rows[second], {
            "start": str(tick(BASE_TICK + 6)),
            "end": str(tick(BASE_TICK + 8)),
            "ticks": "2",
        })
        with self.assertRaisesRegex(ValueError, "overlaps or precedes"):
            self.run_verify(rows)

    def test_tick_delta_total_overlap_and_half_range_ambiguity_reject(self) -> None:
        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows)
                 if row.startswith("T64BENCH,RB_STAGE,"))
        rows[i] = rows[i].replace("ticks=2", "ticks=3")
        with self.assertRaisesRegex(ValueError, "inconsistent or ambiguous"):
            self.run_verify(rows)

        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows)
                 if row.startswith("T64BENCH,RB_TOTAL,scope=head,"))
        rows[i] = record_with_updates(rows[i], {
            "start": str(tick(BASE_TICK + BLOCK_TICKS - 1)),
            "end": str(tick(BASE_TICK + BLOCK_TICKS + 99)),
        })
        with self.assertRaisesRegex(ValueError, "overlap or are ambiguously ordered"):
            self.run_verify(rows)

        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows)
                 if row.startswith("T64BENCH,RB_TOTAL,scope=block,"))
        rows[i] = record_with_updates(rows[i], {
            "end": str(tick(BASE_TICK + (1 << 31))),
            "ticks": str(1 << 31),
        })
        with self.assertRaisesRegex(ValueError, "inconsistent or ambiguous"):
            self.run_verify(rows)

    def test_heap_accounting_and_minimum_sample_count_are_checked(self) -> None:
        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows) if row.startswith("T64BENCH,RB_HEAP,"))
        rows[i] = rows[i].replace("samples=67", "samples=66")
        with self.assertRaisesRegex(ValueError, "RB_HEAP accounting"):
            self.run_verify(rows)

        rows = synthetic_rows()
        i = next(i for i, row in enumerate(rows) if row.startswith("T64BENCH,RB_HEAP,"))
        rows[i] = rows[i].replace("rdram_accounted_highwater_bytes=2388608",
                                  "rdram_accounted_highwater_bytes=8388608")
        with self.assertRaisesRegex(ValueError, "RB_HEAP accounting"):
            self.run_verify(rows)

    def test_terminal_status_guards_errors_and_truncation_are_required(self) -> None:
        rows = [row for row in synthetic_rows()
                if row != "STATUS,resident_recurrent_block,passed"]
        with self.assertRaisesRegex(ValueError, "terminal STATUS"):
            self.run_verify(rows)

        rows = synthetic_rows() + ["ERROR,resident_recurrent_block,allocation_failure"]
        with self.assertRaisesRegex(ValueError, "error, failure, or truncated"):
            self.run_verify(rows)

        rows = synthetic_rows()
        rows[-1] = "T64BENCH,RESIDENT_BLOCK_DONE,0"
        with self.assertRaisesRegex(ValueError, "DONE marker"):
            self.run_verify(rows)

        rows = synthetic_rows()
        rows.append("T64HW,TRUNCATED,1")
        with self.assertRaisesRegex(ValueError, "error, failure, or truncated"):
            self.run_verify(rows)

    def test_rom_and_manifest_identity_errors_are_rejected(self) -> None:
        bad = dict(self.manifest)
        bad["schema"] = "wrong-schema"
        with self.assertRaisesRegex(ValueError, "manifest schema"):
            self.run_verify(manifest=bad)

        bad = dict(self.manifest)
        bad["rom_bytes"] = bad["rom_bytes"] + 1
        with self.assertRaisesRegex(ValueError, "byte count"):
            self.run_verify(manifest=bad)

        bad = dict(self.manifest)
        bad["rom_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "ROM SHA-256"):
            self.run_verify(manifest=bad)

        bad = dict(self.manifest)
        bad["physical_upload_performed"] = True
        with self.assertRaisesRegex(ValueError, "scope flags"):
            self.run_verify(manifest=bad)

        wrong_header = bytearray(self.rom)
        wrong_header[0] ^= 1
        wrong_header = bytes(wrong_header)
        bad = make_manifest(wrong_header, self.elf)
        with self.assertRaisesRegex(ValueError, "ROM header"):
            self.run_verify(rom=wrong_header, manifest=bad)

        rows = synthetic_rows()
        rows[0] = "META,rom_build_id=t64rom1:rb1" + "f" * 20
        with self.assertRaisesRegex(ValueError, "guest build ID"):
            self.run_verify(rows)

        rows = synthetic_rows()
        rows.insert(1, rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate guest build ID"):
            self.run_verify(rows)

        duplicate_rom = bytearray(self.rom)
        duplicate_rom[0x200:0x200 + len(BUILD_ID)] = BUILD_ID.encode("ascii")
        duplicate_rom = bytes(duplicate_rom)
        bad = make_manifest(duplicate_rom, self.elf)
        with self.assertRaisesRegex(ValueError, "unique embedded build ID"):
            self.run_verify(rom=duplicate_rom, manifest=bad)

        bad = dict(self.manifest)
        bad["source_fingerprint"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source fingerprint"):
            self.run_verify(manifest=bad)


if __name__ == "__main__":
    unittest.main()
