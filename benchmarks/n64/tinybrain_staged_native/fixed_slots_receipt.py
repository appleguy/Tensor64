"""TBLF retains TBLS prefill choices through handback. Stream after TBLS."""
try:
    from tinybrain_live_slots_log import validate_slots
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_slots = run_path(str(Path(__file__).with_name("live_slots_receipt.py")))["validate_slots"]


def validate(lines, *, physical=True):
    return validate_slots(lines, physical=physical, fixed=True)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
