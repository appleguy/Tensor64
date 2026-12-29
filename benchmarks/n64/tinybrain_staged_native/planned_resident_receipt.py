"""TBPR ordinary b18. Stream after the same-pin TBRF decoder."""
try:
    from tinybrain_staged_resident_frequency_log import validate as frequency
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    frequency = run_path(str(Path(__file__).with_name("resident_frequency_receipt.py")))["validate"]


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(("TBPR,", "TBRF,"))]
    if (not physical or not rows or not rows[0].startswith("TBPR,MEDIA,build=tbpr28,")
            or any(s.startswith(("TBRF,", "TBPR,FAIL,", "TBPR,NO_CART,")) for s in rows)):
        raise ValueError("TBPR requires a physical planned-resident capture")

    # Only the guest identity changes on the wire. The plan supplies addresses
    # in the linked ROM. The receipt supplies actual masks, traffic and times.
    control = ["TBRF," + s[len("TBPR,"):] for s in rows]
    control[0] = control[0].replace("build=tbpr28,", "build=tbrf28,", 1)
    result = frequency(control, physical=True)
    result["media"]["build"] = "tbpr28"
    result["terminal"] = rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
