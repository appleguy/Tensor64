"""TBZF uses the TBZE timing contract plus a single pre-heartbeat PI snapshot."""
import re

try:
    from tinybrain_sd_edges_log import validate as edges
except ModuleNotFoundError as exc:
    if exc.name != "tinybrain_sd_edges_log":
        raise
    from pathlib import Path
    from runpy import run_path
    edges = run_path(str(Path(__file__).with_name("sd_edges_receipt.py")))["validate"]

END = "TBZF,END,phase=4,drain=1,release=1"
NO_CART = "TBZF,NO_CART,issued=0"


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical and rows == [NO_CART]:
        return dict(physical=False, terminal=NO_CART)
    if (not physical or len(rows) != 278 or rows[-1] != END
            or rows[:2] != ["TBZF,READY,aux=54425a46", "TBZF,START,aux=54425a46"]
            or not rows[2].startswith("TBZF,MEDIA,build=tbzf29,")
            or any(not s.startswith("TBZF,") for s in rows)):
        raise ValueError("TBZF incomplete or mismatched capture")
    m = re.search(r",pi0=([08]),raw0=([01]),mask0=0,ack0=([01])$", rows[2])
    if not m or m.groups() not in (("0", "0", "0"), ("8", "1", "1")):
        raise ValueError("TBZF inconsistent inherited PI completion")
    base = ["TBZE," + s[5:] for s in rows]
    for i in (0, 1):
        base[i] = base[i].replace("54425a46", "54425a45")
    base[2] = base[2][:m.start()].replace("build=tbzf29,", "build=tbze29,", 1)
    result = edges(base)
    result["terminal"] = END
    result["media"].update(pi0=int(m[1]), raw0=int(m[2]), mask0=0, ack0=int(m[3]))
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
