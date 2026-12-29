"""Verify both frozen expert-2 gate/up orders with identical traffic."""
try:
    from tinybrain_fanout_log import validate as fanout
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    fanout = run_path(str(Path(__file__).with_name("fanout_receipt.py")))["validate"]


def validate(lines, *, physical=True):
    return fanout(lines, physical=physical, pairs=True)
