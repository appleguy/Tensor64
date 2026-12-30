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
    return _validate(lines, physical, "TBZF", "54425a46", "tbzf29")


def validate_lean(lines, *, physical=True):
    """TBZN defers the in-arm framebuffer writes until a fault."""
    return _validate(lines, physical, "TBZN", "54425a4e", "tbzn29")


def validate_bands(lines, *, physical=True):
    """TBZB rotates 37/56 twice, excluding short transfers."""
    return _validate(lines, physical, "TBZB", "54425a42", "tbzb29")


def validate_gap(lines, *, physical=True):
    """TBZG observes each CMD17 before posting its successor."""
    return _validate(lines, physical, "TBZG", "54425a47", "tbzg29")


def _validate(lines, physical, tag, aux, build):
    end = tag + END[4:]
    no_cart = tag + NO_CART[4:]
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical and rows == [no_cart]:
        return dict(physical=False, terminal=no_cart)
    if (not physical or len(rows) != 278 or rows[-1] != end
            or rows[:2] != [f"{tag},READY,aux={aux}", f"{tag},START,aux={aux}"]
            or not rows[2].startswith(f"{tag},MEDIA,build={build},")
            or any(not s.startswith(tag + ",") for s in rows)):
        raise ValueError(f"{tag} incomplete or mismatched capture")
    if tag == "TBZG":
        prior = re.search(r",prior=([0-9]+)$", rows[2])
        if not prior or int(prior[1]) > 31:
            raise ValueError("TBZG missing or invalid initial SD status")
        rows[2] = rows[2][:prior.start()]
    m = re.search(r",pi0=([08]),raw0=([01]),mask0=0,ack0=([01])$", rows[2])
    if not m or m.groups() not in (("0", "0", "0"), ("8", "1", "1")):
        raise ValueError(f"{tag} inconsistent inherited PI completion")
    base = ["TBZE," + s[5:] for s in rows]
    for i in (0, 1):
        base[i] = base[i].replace(aux, "54425a45")
    base[2] = base[2][:m.start()].replace(f"build={build},", "build=tbze29,", 1)
    result = edges(base, profile={"TBZB": "bands", "TBZG": "gap"}.get(tag, "sizes"))
    if tag == "TBZG":
        result["media"]["prior"] = int(prior[1])
    result["terminal"] = end
    result["media"].update(pi0=int(m[1]), raw0=int(m[2]), mask0=0, ack0=int(m[3]))
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
