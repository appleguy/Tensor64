import json
from pathlib import Path

import pytest

from .audit_falcon_w8_testfs_traffic import rows, STEP_INDICES

RECEIPT = Path(__file__).with_name("falcon_w8_testfs_traffic_receipt.json")


def tape():
    out = []
    for scope, n in [("PREFILL", 14)] + [("STEP", n) for n in STEP_INDICES]:
        out.extend((
            f"T64BENCH,SMOL_{scope},n={n},total_ticks=100,dma_ticks=80,rsp_ticks=0,"
            "epilogue_ticks=0,quant_ticks=1,attn_ticks=2,norm_act_ticks=3,"
            "rom_bytes=500,heap_used=300",
            f"T64BENCH,SD_PI_RAW,n={n},bytes=512,raw_ticks=60,raw_ms=0",
            "T64BENCH,SMOL_PREFILL_HEAD,head_ticks=25" if scope == "PREFILL"
            else f"T64BENCH,SMOL_STEP_SPLIT,n={n},fwd=75,head=25",
        ))
        out.append("unrelated")
    return out


def test_joins_profile_capture_without_double_counting():
    report = rows(tape())
    assert [row["n"] for row in report] == [14, *STEP_INDICES]
    assert report[0]["guest_forward_ticks"] == 75
    assert report[0]["guest_bank_wrapper_ticks"] == 80
    assert report[0]["guest_dfs_read_bracket_ticks"] == 60
    assert report[-1]["testfs_sector_read_bytes"] == 512


@pytest.mark.parametrize("pos, old, new", [
    (0, "PREFILL", "STEP"),
    (0, "rsp_ticks=0", "rsp_ticks=7"),
    (1, "raw_ticks=60", "raw_ticks=81"),
    (1, "bytes=512", "bytes=513"),
    (1, "n=14", "n=1"),
    (2, "head_ticks=25", "head_ticks=100"),
    (6, "fwd=75", "fwd=76"),
    (6, "n=1", "n=2"),
])
def test_rejects_cross_scope_bad_geometry_or_inconsistent_timing(pos, old, new):
    lines = tape()
    lines[pos] = lines[pos].replace(old, new)
    with pytest.raises(ValueError):
        rows(lines)


@pytest.mark.parametrize("mutate", [
    lambda lines: lines[1:],
    lambda lines: lines + lines[:1],
    lambda lines: lines[:1] + ["insert"] + lines[1:],
    lambda lines: [lines[0], lines[2], lines[1], *lines[3:]],
])
def test_rejects_partial_duplicate_interleaved_or_swapped_triples(mutate):
    with pytest.raises(ValueError):
        rows(mutate(tape()))


def test_retained_receipt_scope_and_exact_counts():
    preserved = json.loads(RECEIPT.read_text())
    assert preserved["matched_rows"] == 6
    assert "no physical SD" in preserved["scope"]
    prefill, *steps = preserved["rows"]
    assert (prefill["payload_bytes"], prefill["testfs_sector_read_bytes"]) == (110739456, 110873600)
    assert {r["payload_bytes"] for r in steps} == {103071744}
    assert {r["testfs_sector_read_bytes"] for r in steps} == {103199232}
