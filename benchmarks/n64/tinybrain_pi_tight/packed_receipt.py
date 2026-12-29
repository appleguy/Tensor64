"""Physical valid and sector-rounded PI lengths for the packed projection reader."""
try:
    from tinybrain_pi_tight_log import validate_plan
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_plan = run_path(str(Path(__file__).with_name("check_receipt.py")))["validate_plan"]


PACKETS = (
    ("q4_gate", 0, 28416), ("q4_gate_up", 1, 56832),
    ("q4_down", 0, 18944), ("q6_down", 1, 26880),
    ("q6_head128", 0, 80640), ("q6_head104", 1, 65520),
    ("q6_tail72", 0, 45360), ("q6_embedding", 1, 5040),
    ("q8_value", 0, 52224), ("q4_gate_up_other", 0, 56832),
)
PLAN = [(page, name, size, n) for name, page, size in PACKETS
        for n in dict.fromkeys((size, (size+511)//512*512))]
END = "V6PK,END,mode=boot,cases=32,errors=0,restored=1"


def geometry():
    # Keep each comparison on the same page and landing. Use the opposite
    # page-to-landing pairing from the native .386 reader.
    return [(0x12000200+(page<<17), (0x2ce280, 0x2e7d00)[page], n, 1)
            for page, _, _, n in PLAN]


def validate(lines, *, physical=True):
    return validate_plan(lines, physical, PLAN, geometry(), "V6PK", "v6pk28", END)
