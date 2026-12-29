"""TBRS. Stream after the same-pin TBRF control. Fallback is nested in activation."""
import re
try:
    from tinybrain_staged_resident_frequency_log import validate as frequency
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    frequency = run_path(str(Path(__file__).with_name("resident_frequency_receipt.py")))["validate"]


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(("TBRS,", "TBRF,"))]
    if not physical or not rows or not rows[0].startswith("TBRS,MEDIA,build=tbrs28,"):
        raise ValueError("TBRS requires a physical sigmoid guest")
    control, counts = [], []
    for j, row in enumerate(rows):
        if row.startswith(("TBRF,", "TBRS,FAIL,", "TBRS,NO_CART,")):
            raise ValueError("TBRS failed or mixed capture")
        if row.startswith("TBRS,SIG,"):
            i = len(counts)
            match = re.fullmatch(rf"TBRS,SIG,i={i},rsp=([0-9]+),cpu=([0-9]+),fallback=([0-9]+)", row)
            if not match or not rows[j-1].startswith(f"TBRS,PROJ,i={i},"):
                raise ValueError("TBRS sigmoid phase order")
            counts.append(tuple(map(int, match.groups())))
        else:
            control.append("TBRF," + row[5:])
    control[0] = control[0].replace("build=tbrs28,", "build=tbrf28,", 1)
    result = frequency(control)
    if len(counts) != len(result["phases"]):
        raise ValueError("TBRS missing sigmoid phase")
    for phase, (rsp, cpu, fallback) in zip(result["phases"], counts):
        if ((rsp + cpu)*16 != phase["mix"]["projects"] or bool(cpu) != bool(fallback)
                or fallback > phase["operators"]["activation"]["wall"]):
            raise ValueError("TBRS activation count or duration")
        phase["sigmoid"] = dict(rsp=rsp, cpu=cpu, fallback=fallback)
    result["media"]["build"] = "tbrs28"
    result["terminal"] = rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
