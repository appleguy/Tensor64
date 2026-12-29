"""TBJH uses the TBJP diagnostic layout. Only ROM readback identifies the home."""

try:
    from tinybrain_joint_placement_log import validate_placed
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_placed = run_path(str(Path(__file__).with_name("joint_placement_receipt.py")))["validate_placed"]


def validate(lines, *, physical=True):
    return validate_placed(lines, physical=physical, tag="TBJH", build="tbjh29")


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
