import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from .audit_falcon_w8_read_plan import HEADER, PROGRAM, evaluate

RECEIPT = Path(__file__).with_name("falcon_w8_read_plan_receipt.json")


@pytest.fixture(scope="module")
def executable(tmp_path_factory):
    p = tmp_path_factory.mktemp("read-plan") / "inspect_read_plan"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", str(PROGRAM), "-o", str(p)],
                   check=True)
    return p


def test_partial_sector_changes_raw_call_count_not_transfer_extent(executable):
    raw = evaluate(executable, [(0, 513, True)])
    dfs = evaluate(executable, [(0, 513, False)])
    assert raw == dict(payload_bytes=513, request_bytes=1024, requests=2,
                       direct_payload_bytes=512, bounce_payload_bytes=1)
    assert dfs == dict(payload_bytes=513, request_bytes=1024, requests=1,
                       direct_payload_bytes=0, bounce_payload_bytes=513)


@pytest.mark.parametrize("input_line,expected", [
    ("103345919 1 0 1\n", "1 1 0 1\n"),
    ("0 512 8 1\n", "1 1 0 512\n"),
    ("0 512 0 1\n", "1 1 512 0\n"),
])
def test_bank_tail_and_cache_line_rule(executable, input_line, expected):
    result = subprocess.run([str(executable)], input=input_line, text=True, capture_output=True, check=True)
    assert result.stdout == expected


@pytest.mark.parametrize("line", ["103345920 1 0 1\n", "103345919 2 0 1\n", "0 0 0 1\n", "0 512 16 1\n"])
def test_denies_malformed_or_overlapping_extent(executable, line):
    assert subprocess.run([str(executable)], input=line, text=True, capture_output=True).returncode == 2


def test_report_is_bound_to_current_planner_and_retained_testfs_scope():
    r = json.loads(RECEIPT.read_bytes())
    assert r["read_plan_sha256"] == hashlib.sha256(HEADER.read_bytes()).hexdigest()
    assert r["driver_sha256"] == hashlib.sha256(PROGRAM.read_bytes()).hexdigest()
    assert r["testfs_emulated_byte_rows_checked"] == 6
    assert r["raw_sd"]["steady"]["requests"] - r["testfs"]["steady"]["requests"] == 24
    assert r["raw_sd"]["steady"]["request_bytes"] == r["testfs"]["steady"]["request_bytes"]
