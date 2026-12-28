"""Stream the guest with the accepted combined H6/HVS overlay and support."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "h6_probe", HERE.parent / "haidass_h6_unpack/probe.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def support():
    text = probe.emit("guest")
    start = text.index('#line 1 "crash_recovery.h"')
    stop = text.index("typedef struct {\n    unsigned begin, len0", start)
    span = text[start:stop].replace("HVS,", "H6W,")
    hook = '    restore_profile();\n    debugf("H6W,FAIL,'
    if span.count(hook) != 1:
        raise ValueError("changed donor failure hook")
    return "static bool restore_boot(void);\n" + span.replace(
        hook, '    restore_boot();\n' + hook
    )


def source(name):
    return (HERE / name).read_text()


stage, = sys.argv[1:]
if stage in {"host", "guest"}:
    code = source(stage + ".c").replace('#include "window.h"', source("window.h"))
    code = code.replace('#include "carrier.h"', source("carrier.h"))
    if stage == "guest":
        code = code.replace('#include "support.inc"', support())
    print(code, end="")
elif stage == "w8":
    print(probe.source(), end="")
elif stage == "Makefile":
    code = probe.emit(stage).replace("haidass_vocab_sum", "haidass_h6_window")
    print(code.replace("T64 Haidass Vocab", "T64 H6 Window"), end="")
else:
    print(probe.emit(stage), end="")
