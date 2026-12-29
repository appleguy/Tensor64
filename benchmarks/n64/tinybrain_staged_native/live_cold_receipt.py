"""TBLK uses the TBLC aggregate contract with a distinct physical build."""
try:
    from tinybrain_live_resident_log import validate as control
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    control = run_path(str(Path(__file__).with_name("live_resident_receipt.py")))["validate"]


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(("TBLK,", "TBLC,", "TBLJ,", "TBRQ,"))]
    if (not physical or not rows or not rows[0].startswith("TBLK,MEDIA,build=tblk28,")
            or any(not s.startswith("TBLK,") for s in rows)):
        raise ValueError("expected TBLK physical capture")
    base = ["TBLC," + s[5:] for s in rows]
    base[0] = base[0].replace("build=tblk28,", "build=tblc28,", 1)
    result = control(base, physical=True)
    result["media"]["build"] = "tblk28"
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
