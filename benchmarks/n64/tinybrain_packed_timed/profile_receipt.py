"""Two-position Q4 gate/up with one fully charged DOM1 window per arm."""
try:
    from tinybrain_fanout_log import validate as fanout
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    fanout = run_path(str(Path(__file__).with_name("fanout_receipt.py")))["validate"]


def validate(lines, *, physical=True):
    return fanout(lines, physical=physical, profile=True)
