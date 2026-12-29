"""TBRF. Same phase and mask accounting as TBRX, after its pinned module."""
try:
    from tinybrain_staged_resident_expert_log import validate as expert
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    expert=run_path(str(Path(__file__).with_name("resident_expert_receipt.py")))["validate"]


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBRF,")]
    if not physical or not rows or not rows[0].startswith("TBRF,MEDIA,build=tbrf28,"):
        raise ValueError("TBRF requires physical frequency guest")
    result=expert([s.replace("TBRF,","TBRX,",1).replace("build=tbrf28,","build=tbrx28,")
                   for s in rows])
    result["media"]["build"]="tbrf28"
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
