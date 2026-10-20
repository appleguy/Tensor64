#!/usr/bin/env python3
"""Host-side tests for SD tail probe schema-1 parsing and validation."""

from __future__ import annotations

import unittest

from sd_tail_probe_capture import _expected_quantile, parse_and_verify_telemetry


HZ = 46875000
COUNTS = {
    ("RND_512B_100K", "read"): 100000,
    ("TOKEN_8RND", "read"): 100000,
    ("TOKEN_8RND", "token"): 12500,
    ("TOKEN_8RND_PLUS_PI", "sd_read"): 800,
    ("TOKEN_8RND_PLUS_PI", "sd"): 100,
    ("TOKEN_8RND_PLUS_PI", "pi"): 100,
    ("TOKEN_8RND_PLUS_PI", "total"): 100,
    ("TOKEN_8RND_PLUS_PI_MID", "sd_read"): 800,
    ("TOKEN_8RND_PLUS_PI_MID", "sd"): 100,
    ("TOKEN_8RND_PLUS_PI_MID", "pi"): 100,
    ("TOKEN_8RND_PLUS_PI_MID", "total"): 100,
}
CASE_META = {
    "RND_512B_100K": "samples=100000,metric=read",
    "TOKEN_8RND": "samples=12500,reads_per_token=8,metrics=read|token",
    "TOKEN_8RND_PLUS_PI": "samples=100,reads_per_token=8,pi_mode=before,metrics=sd_read|sd|pi|total",
    "TOKEN_8RND_PLUS_PI_MID": "samples=100,reads_per_token=8,pi_mode=mid_chunk_boundary,metrics=sd_read|sd|pi|total",
}


def _ticks_to_us(ticks: int) -> int:
    return (ticks * 1_000_000 + HZ // 2) // HZ


def make_capture() -> str:
    rows = [
        "T64BENCH,SD_TAIL_BEGIN,1",
        "META,schema=1,kind=sd_tail_probe,build_id=test,ticks_per_second=46875000,ticks_class=CP0_COUNT,sd_lba_min=8192,sd_lba_max=524288,sd_path=cart_card_rd_dram,sd_sdram_target=0x13F00000,sd_diag_timeout_ticks=93750000,pi_source_base=0x13E00000,pi_source_window=0x00100000,pi_source_offset_start=0x03E00000,pi_source_offset_end=0x03F00000,sd_bytes=512,rnd_reads=100000,token_8rnd_tokens=12500,pi_tokens_per_variant=100,pi_bytes_per_token=7100000,pi_chunk_bytes=65536,pi_chunks_per_token=109,prng=lcg32_rejection,seed=0x5436F001,read_only=1",
        "T64BENCH,SD_TAIL_GEOMETRY,layout=1,first_lba=2048,last_lba=999999,declared_sectors=997952",
        "STATUS,sd_read_only,enabled",
        "STATUS,sd_geometry,validated",
        "STATUS,sd_repeat_read,passed",
        "STATUS,sd_engram_init,ok,read_only=1",
        "STATUS,sd_engram_retrieval_check,failed,step=wait_ready,rc=-2",
        "DIAG,sd_engram_retrieval_check,step=wait_ready,rc=-2",
        "STATUS,pi_source_range,ok,base=0x13E00000,window=0x00100000,offset_start=0x03E00000,offset_end=0x03F00000,cart_size=66977792",
        "STATUS,sd_tail_probe,passed",
    ]
    for name, fields in CASE_META.items():
        rows.append(f"T64BENCH,SD_TAIL_CASE,case={name},{fields}")

    for (case_name, metric), count in COUNTS.items():
        shift = 12 if metric in {"pi", "total"} else 6
        ticks = 4096 if shift == 12 else 64
        bin_index = ticks >> shift
        quantile = ticks
        us = _ticks_to_us(quantile)
        rows.append(
            "T64BENCH,SD_TAIL_SUMMARY,"
            f"case={case_name},metric={metric},attempts={count},successful={count},failures=0,"
            f"min_ticks={ticks},p50_ticks={quantile},p95_ticks={quantile},"
            f"p99_ticks={quantile},p999_ticks={quantile},max_ticks={ticks},"
            f"p50_us={us},p95_us={us},p99_us={us},p999_us={us},max_us={us},"
            f"bin_shift={shift},hist_bins=65536"
        )
        rows.append(
            "T64BENCH,SD_TAIL_HIST,"
            f"case={case_name},metric={metric},bin={bin_index},"
            f"lower_ticks={bin_index << shift},upper_ticks={(bin_index + 1) << shift},count={count}"
        )
        lba_count = 1 if case_name == "RND_512B_100K" else 8
        top_count = min(count, 32)
        for rank in range(1, top_count + 1):
            idx = rank - 1
            token_idx = 0xFFFFFFFF if case_name == "RND_512B_100K" else (
                idx if metric in {"token", "sd", "pi", "total"} else idx // 8
            )
            read_idx = 0 if metric in {"token", "sd", "pi", "total"} or lba_count == 1 else idx % 8
            lbas = [8192 + idx] if lba_count == 1 else [8192 + idx * 8 + n for n in range(8)]
            lba = lbas[read_idx]
            end = 100 + ticks
            rows.append(
                "T64BENCH,SD_TAIL_TOP,"
                f"case={case_name},metric={metric},rank={rank},idx={idx},token_idx={token_idx},"
                f"read_idx={read_idx},ticks={ticks},start_count=100,end_count={end},"
                f"lba={lba},lbas={'|'.join(map(str, lbas))}"
            )
    rows.append("T64BENCH,SD_TAIL_DONE,1")
    return "\n".join(rows) + "\n"


class SdTailCaptureTests(unittest.TestCase):
    def test_complete_capture_and_top_samples(self):
        report = parse_and_verify_telemetry(make_capture())
        self.assertTrue(report["complete"])
        self.assertTrue(report["passed"])
        self.assertEqual(report["metadata"]["read_only"], "1")
        self.assertEqual(report["metadata"]["sd_path"], "cart_card_rd_dram")
        self.assertEqual(report["sd_engram_retrieval_diagnostic"]["step"], "wait_ready")
        self.assertEqual(report["sd_engram_retrieval_diagnostic"]["rc"], "-2")
        self.assertEqual(report["sd_engram_retrieval_diagnostic"]["line"],
                         "DIAG,sd_engram_retrieval_check,step=wait_ready,rc=-2")
        self.assertEqual(report["summaries"]["TOKEN_8RND_PLUS_PI"]["pi"]["p50_ticks"], 4096)
        self.assertEqual(len(report["top_samples"]["RND_512B_100K/read"]), 32)

    def test_rejects_old_engram_measurement_path(self):
        capture = make_capture().replace(
            "sd_path=cart_card_rd_dram", "sd_path=sc64_sd_engram_prefetch"
        )
        with self.assertRaisesRegex(ValueError, "cart_card_rd_dram"):
            parse_and_verify_telemetry(capture)

    def test_requires_retrieval_diagnostic_line(self):
        capture = make_capture().replace(
            "DIAG,sd_engram_retrieval_check,step=wait_ready,rc=-2\n", ""
        )
        with self.assertRaisesRegex(ValueError, "diagnostic line"):
            parse_and_verify_telemetry(capture)

    def test_records_memcmp_offset_and_eight_byte_windows(self):
        capture = make_capture().replace(
            "STATUS,sd_engram_retrieval_check,failed,step=wait_ready,rc=-2",
            "STATUS,sd_engram_retrieval_check,failed,step=memcmp,offset=4",
        ).replace(
            "DIAG,sd_engram_retrieval_check,step=wait_ready,rc=-2",
            "DIAG,sd_engram_retrieval_check,step=memcmp,offset=4,"
            "window_offset=0,expected_hex=0011223344556677,"
            "actual_hex=00112233AA556677",
        )
        report = parse_and_verify_telemetry(capture)
        self.assertEqual(report["sd_engram_retrieval_diagnostic"]["offset"], "4")
        self.assertEqual(report["sd_engram_retrieval_diagnostic"]["expected_hex"],
                         "0011223344556677")

    def test_rejects_histogram_count_loss(self):
        capture = make_capture().replace(
            "case=TOKEN_8RND,metric=token,bin=1,lower_ticks=64,upper_ticks=128,count=12500",
            "case=TOKEN_8RND,metric=token,bin=1,lower_ticks=64,upper_ticks=128,count=12499",
        )
        with self.assertRaisesRegex(ValueError, "histogram sample count mismatch"):
            parse_and_verify_telemetry(capture)

    def test_rejects_bad_top_rank(self):
        capture = make_capture().replace(
            "case=RND_512B_100K,metric=read,rank=1,",
            "case=RND_512B_100K,metric=read,rank=2,",
            1,
        )
        with self.assertRaisesRegex(ValueError, "duplicate top rank|top-32 sample count"):
            parse_and_verify_telemetry(capture)

    def test_saturated_overflow_bin_uses_exact_max_as_bound(self):
        summary = {"successful": 1, "max_ticks": 5_000_000,
                   "bin_shift": 6, "hist_bins": 65536}
        self.assertEqual(_expected_quantile(summary, {65535: 1}, 500), 5_000_000)


if __name__ == "__main__":
    unittest.main()
