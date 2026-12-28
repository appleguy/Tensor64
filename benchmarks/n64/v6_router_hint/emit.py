"""Stream the registered build, RSP kernel and hardened Count macro in place."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_value_rsp"
VALUE = "bdf68e12ddedf630a4cf638932140ec3ffd5d1f5"
COUNT = "8e8f8e8de95de2f7108ef13ee84cef6477397c1e"


def blob(pin, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{path}"], cwd=HERE, text=True
    )


def support(name):
    if (DONOR / "emit.py").read_text() != blob(VALUE, "v6_value_rsp/emit.py"):
        raise ValueError("V6R build donor changed")
    return subprocess.check_output([sys.executable, "-B", "emit.py", name], cwd=DONOR, text=True)


def emit(name):
    core = (HERE / "hint.inc").read_text()
    if name == "host":
        return core + (HERE / "host.inc").read_text()
    if name == "guest":
        sdk = "\n".join(support("sdk/" + f) for f in ("crash_recovery.h", "common/t64_status.h"))
        stamps = blob(COUNT, "v6_consumer_count/count.h").split("typedef struct { unsigned raw, early", 1)[0]
        return "\n".join(("#include <libdragon.h>\n#include <rsp.h>", sdk, stamps, core,
                          (HERE / "guest.inc").read_text()))
    if name == "rsp":
        return blob(VALUE, "v6_value_rsp/rsp.S")
    if name == "rules":
        return (support(name).replace("v6_value_rsp", "v6_router_hint")
                .replace("T64 V6 Value RSP", "T64 V6 Router Hint")
                .replace(" --align 524288 obj/carrier.bin", ""))
    return support(name)


if __name__ == "__main__":
    print(emit(sys.argv[1]))
