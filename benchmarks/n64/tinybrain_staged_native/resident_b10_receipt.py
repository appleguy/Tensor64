"""TB10/TBF0. Stream after the same-pin resident expert decoder."""
try:
    from tinybrain_staged_resident_expert_log import validate as expert
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    expert=run_path(str(Path(__file__).with_name("resident_expert_receipt.py")))["validate"]


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith(("TB10,","TBF0,"))]
    if not physical or not rows:
        raise ValueError("b10 physical records required")
    tag=rows[0][:4]
    build=tag.lower()+"28"
    if (not rows[0].startswith(f"{tag},MEDIA,build={build},") or
            any(not s.startswith(tag+",") for s in rows)):
        raise ValueError("b10 mixed build")
    result=expert([s.replace(tag+",","TBRX,",1).replace("build="+build+",","build=tbrx28,")
                   for s in rows],prompt=25)
    result["media"]["build"]=build
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
