"""Portable checks for the opt-in decoder route. No trained model or SDK needed."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest


HERE = Path(__file__).resolve().parent


def test_route_bytes_and_reduction(tmp_path):
    """Cover signed bytes, finite half scales, odd row count and a wrong-order control."""
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("needs a C compiler")
    exe = tmp_path / "check"
    subprocess.run(
        [cc, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fno-fast-math",
         "-ffp-contract=off", "-I", str(HERE), str(HERE / "test_router_lut.c"),
         "-lm", "-o", str(exe)], check=True, timeout=30)
    r = json.loads(subprocess.check_output([str(exe)], timeout=30))
    assert r["rows"] == 512 * 29 and r["fail"] == 0
    assert 0 < r["bad_control"] <= r["rows"]


def test_route_selection(tmp_path):
    """Make must detect a switch back to zero, even across incremental builds."""
    make = shutil.which("gmake") or shutil.which("make")
    if not make or b"GNU Make" not in subprocess.check_output([make, "--version"]):
        pytest.skip("needs GNU make")
    include = tmp_path / "include"
    include.mkdir()
    (include / "n64.mk").touch()
    flags = [make, "--no-print-directory", "-f", str(HERE / "Makefile"),
             f"N64_INST={tmp_path}", "obj/router.config"]
    stamp = tmp_path / "obj/router.config"
    last = None
    for selection in (None, 1, 1, 0, None):
        opts = [f"ROUTER_LUT={selection}"] if selection is not None else []
        subprocess.run(flags + opts, check=True, cwd=tmp_path, timeout=10)
        bit = str(selection or 0)
        stat = stamp.stat()
        assert stamp.read_text() == bit + "\n"
        if last and bit == last[0]:
            assert stat.st_ino == last[1] and stat.st_mtime_ns == last[2]
        last = bit, stat.st_ino, stat.st_mtime_ns
    bad = subprocess.run(flags + ["ROUTER_LUT=2"], cwd=tmp_path,
                         capture_output=True, timeout=10)
    assert bad.returncode != 0 and b"ROUTER_LUT must be 0 or 1" in bad.stderr
