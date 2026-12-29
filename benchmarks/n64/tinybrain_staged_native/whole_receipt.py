"""TBNW is streamed after tinybrain_staged_native_log."""
try:
    from tinybrain_staged_native_log import validate as _validate
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    _validate = run_path(str(Path(__file__).with_name("receipt.py")))["validate"]

def validate(lines, *, physical=True):
    return _validate(lines, physical=physical, direct=True, whole=True)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
