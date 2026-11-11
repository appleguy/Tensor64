#!/usr/bin/env python3
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
PARK_ROM = REPO / "benchmarks/n64/sc64_park/t64_sc64_park.z64"
OUT_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/ares-test-out")


def test_frame_grab():
    assert PARK_ROM.exists(), f"Park ROM missing at {PARK_ROM}"
    cmd = [
        sys.executable,
        str(REPO / "scripts/ares_frame_grab.py"),
        str(PARK_ROM),
        "--frames", "64",
        "--out", str(OUT_DIR)
    ]
    subprocess.check_call(cmd)

    png_path = OUT_DIR / "frame_000064.png"
    json_path = OUT_DIR / "frame_000064.json"

    assert png_path.exists(), "PNG not produced"
    assert json_path.exists(), "JSON not produced"
    assert png_path.stat().st_size > 0, "PNG file is empty"

    with open(png_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"\x89PNG\r\n\x1a\n", "Invalid PNG header"

    with open(json_path) as f:
        meta = json.load(f)

    assert meta["frame"] == 64
    assert "vi" in meta
    assert "raw_framebuffer_sha256" in meta
    assert len(meta["raw_framebuffer_sha256"]) == 64
    print("PASS: test_ares_frame_grab passed successfully")


if __name__ == "__main__":
    test_frame_grab()
