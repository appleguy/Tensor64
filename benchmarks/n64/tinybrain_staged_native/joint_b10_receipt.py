"""TBJK and relocated TBJM keep fixed slots. TBJZ permits early replacements."""
try:
    from tinybrain_joint_fill_log import EXCHANGE, validate_fill
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    fill = run_path(str(Path(__file__).with_name("joint_fill_receipt.py")))
    EXCHANGE, validate_fill = fill["EXCHANGE"], fill["validate_fill"]


def validate(lines, *, physical=True, active, moved=False):
    # Choose from the requested fixture, never from the incoming MEDIA row.
    if moved and active:
        raise ValueError("TBJM requires the fixed b10 policy")
    if moved:
        tag, build = "TBJM", "tbjm29"
    else:
        tag, build = ("TBJZ", "tbjz29") if active else ("TBJK", "tbjk29")
    # Both fixed layouts pay initial fills and forbid later replacements.
    return validate_fill(lines, physical=physical, active=True, tag=tag, build=build,
                         prompt=25, exchange=EXCHANGE if active else ())


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
