"""TBZE physical packet contents. END does not witness guest USB drain."""
try:
    from tinybrain_sd_sizes_log import validate as sizes
except ModuleNotFoundError as exc:
    if exc.name != "tinybrain_sd_sizes_log":
        raise
    from pathlib import Path
    from runpy import run_path
    sizes = run_path(str(Path(__file__).with_name("sd_sizes_receipt.py")))["validate"]

END = "TBZE,END,phase=4,drain=1,release=1"
NO_CART = "TBZE,NO_CART,issued=0"


def validate(lines, *, physical=True, profile="sizes"):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical and rows == [NO_CART]:
        return dict(physical=False, terminal=NO_CART)
    if (not physical or len(rows) != 278 or rows[-1] != END
            or rows[:2] != ["TBZE,READY,aux=54425a45", "TBZE,START,aux=54425a45"]
            or not rows[2].startswith("TBZE,MEDIA,build=tbze29,")
            or any(not s.startswith("TBZE,") for s in rows)):
        raise ValueError("TBZE incomplete or mismatched capture")

    # Only the outer identity changes. All size, timing and status rules still apply.
    base = ["TBZS," + s[5:] for s in rows]
    for i in (0, 1):
        base[i] = base[i].replace("54425a45", "54425a53")
    base[2] = base[2].replace("build=tbze29,", "build=tbzs29,", 1)
    return dict(sizes(base, profile=profile), terminal=END)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
