#!/usr/bin/env python3
"""Fixture tests for verify_rdram_latency_sweep.py; no console required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_rdram_latency_sweep import verify_bytes  # noqa: E402


def row(text: str) -> str:
    return f"T64RDRAM,{text}\n"


def preamble(pre_ticks: int = 1_000_000) -> list[str]:
    return [
        row("AUX_INIT,ready=1"),
        row("ARM,confirmed,source=aux,message=54364152,grace_ms=3000"),
        row("START,schema=2,gcc=x,rdram_bytes=8388608,expansion_pak=1,usb_log=1,emu_log=0,"
            "writes_compiled=1,error_clear_compiled=1,buffer_bytes=524288"),
        row("SNAPSHOT,RI,snapshot=boot,latency=0000000f"),
        row("BASELINE,status=passed"),
        row("PI_BASELINE,status=passed"),
        row("LATENCY_SWEEP_BEGIN,baseline=15,direction=-1,candidates=15,max_steps=15"),
        row(f"LATENCY_BASELINE_STRESS,role=pre,field=15,passed=1,pi_passed=1,"
            f"read_ticks={pre_ticks},passes=8"),
    ]


def candidate(index: int, field: int, passed: int = 1, restored: int = 1,
              current: int = 15, ri_errors: int = 0) -> list[str]:
    return [
        row(f"LATENCY_CANDIDATE,begin,index={index},field={field},"
            f"register={(0x10 + index) << 24:08x}"),
        row(f"LATENCY_STRESS,field={field},baseline_field=15,passed={passed},"
            f"pi_passed={passed},read_ticks={1_000_000 - index * 10},passes=8"),
        row(f"LATENCY_CANDIDATE,end,index={index},field={field},passed={passed},"
            f"ri_errors={ri_errors},restored={restored},current={current}"),
    ]


def finish(complete: bool, pre_ticks: int = 1_000_000,
           post_ticks: int = 1_000_050) -> list[str]:
    if complete:
        return [
            row(f"LATENCY_BASELINE_STRESS,role=post,field=15,passed=1,pi_passed=1,"
                f"read_ticks={post_ticks},passes=8"),
            row("LATENCY_SWEEP_END,status=passed,candidates=15"),
            row("FINAL,latency_before=101c0a04,latency_after=101c0a04,ri_errors=0,status=passed"),
            row("DONE,status=passed,mode=ri_latency_sweep"),
        ]
    return [
        row("FINAL,latency_before=101c0a04,latency_after=101c0a04,ri_errors=0,status=stopped"),
        row("DONE,status=stopped,mode=ri_latency_sweep"),
    ]


def build(fields: list[int], stop: tuple[int, int, int, int] | None = None) -> bytes:
    lines = preamble()
    for index, field in enumerate(fields):
        if stop is not None and index == len(fields) - 1:
            passed, restored, current, ri_errors = stop
            lines += candidate(index, field, passed=passed, restored=restored,
                               current=current, ri_errors=ri_errors)
        else:
            lines += candidate(index, field)
    lines += finish(stop is None)
    return "".join(lines).encode()


class VerifyLatencySweepTest(unittest.TestCase):
    def test_complete_sweep_passes(self) -> None:
        result = verify_bytes(build(list(range(14, -1, -1))))
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual(result["verdict"], "complete")
        self.assertEqual(result["candidate_attempts"], 15)
        self.assertEqual(result["baseline_drift_ppm"], 50.0)

    def test_frontier_stop_at_field_twelve(self) -> None:
        fields = [14, 13, 12]
        result = verify_bytes(build(fields, stop=(0, 1, 15, 0)))
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual(result["verdict"], "frontier_stop")
        self.assertEqual(result["stop_field"], 12)

    def test_restore_failure_is_strict_failure(self) -> None:
        result = verify_bytes(build([14, 13], stop=(0, 0, 15, 0)))
        self.assertFalse(result["passed"])
        self.assertIn("did not restore", " ".join(result["errors"]))

    def test_apply_or_clear_failure_is_not_a_frontier(self) -> None:
        data = build([14, 13], stop=(0, 1, 15, 0)).decode().replace(
            "LATENCY_CANDIDATE,end,index=1,field=13,passed=0,ri_errors=0,restored=1,current=15",
            "LATENCY_CANDIDATE,apply_failed,index=1,field=13")
        result = verify_bytes(data.encode())
        self.assertFalse(result["passed"])
        self.assertEqual(result["verdict"], "failed")

    def test_missing_post_baseline_breaks_complete_verdict(self) -> None:
        data = build(list(range(14, -1, -1))).decode().replace(
            "T64RDRAM,LATENCY_BASELINE_STRESS,role=post", "T64RDRAM,OTHER")
        result = verify_bytes(data.encode())
        self.assertFalse(result["passed"])

    def test_out_of_order_field_fails(self) -> None:
        fields = [14, 12, 13]
        result = verify_bytes(build(fields, stop=(0, 1, 15, 0)))
        self.assertFalse(result["passed"])
        self.assertIn("field 12 != expected 13", " ".join(result["errors"]))

    def test_duplicate_register_fails(self) -> None:
        data = build([14, 13], stop=(0, 1, 15, 0)).decode()
        data = data.replace("register=11000000", "register=10000000")
        # Both candidate begin records now carry the same register.
        result = verify_bytes(data.encode())
        self.assertFalse(result["passed"])
        self.assertIn("repeats register", " ".join(result["errors"]))

    def test_nonzero_candidate_ri_errors_fails(self) -> None:
        result = verify_bytes(build([14], stop=(1, 1, 15, 7)))
        self.assertFalse(result["passed"])

    def test_done_after_done_record_fails(self) -> None:
        data = build(list(range(14, -1, -1))).decode() + row("START,schema=2")
        result = verify_bytes(data.encode())
        self.assertFalse(result["passed"])
        self.assertIn("record after DONE", " ".join(result["errors"]))


if __name__ == "__main__":
    unittest.main()
