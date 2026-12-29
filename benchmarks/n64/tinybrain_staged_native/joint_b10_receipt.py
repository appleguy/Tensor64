"""TBJK/TBJZ share early SD scheduling. Only the permitted eviction ranks change."""
try:
    from tinybrain_joint_fill_log import EXCHANGE, validate_fill
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    fill = run_path(str(Path(__file__).with_name("joint_fill_receipt.py")))
    EXCHANGE, validate_fill = fill["EXCHANGE"], fill["validate_fill"]


def validate(lines, *, physical=True, active):
    tag, build = ("TBJZ", "tbjz29") if active else ("TBJK", "tbjk29")
    # The fixed arm also contains the early tables, but cannot produce a
    # replacement group. Both arms pay every initial fill during prefill.
    return validate_fill(lines, physical=physical, active=True, tag=tag, build=build,
                         prompt=25, exchange=EXCHANGE if active else ())


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
