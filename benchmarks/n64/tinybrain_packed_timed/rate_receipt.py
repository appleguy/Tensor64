"""Publisher-stride Q6 HALF, control and stock tuple on identical ROM bytes."""
try:
    from tinybrain_packed_control_log import check_windows
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    check_windows = run_path(str(Path(__file__).with_name("control_receipt.py")))["check_windows"]

END = "TBR4,END,cases=8,runs=8,bad=0,drain=1"


def validate(lines, *, physical=True):
    return check_windows(lines, physical, "TBR4", "tbr428", END, 0x010f0505, 0x000f0405,
                         65536, (0x33080, 0x430f0))
