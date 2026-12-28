"""Stream new C units and approved unchanged Haidass PI/RSP helpers."""
from pathlib import Path
import importlib.util
import re
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
spec = importlib.util.spec_from_file_location("hpi", N64 / "haidass_pi_reissue/generate.py")
hpi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hpi)


def source(stage):
    if stage == "w8":
        return (N64 / "rsp/rsp_gemv_w8.S").read_text()
    if stage.startswith("sdk/"):
        return hpi.haf.emit.sdk(stage)
    if stage == "host":
        return (HERE / "host.c").read_text().replace(
            '#include "window.h"', (HERE / "window.h").read_text()
        )
    if stage != "guest":
        raise ValueError(stage)
    donor = hpi.haf.original("guest.c")
    parts = {
        "window.h": (HERE / "window.h").read_text(),
        "profile.inc": hpi.haf.part(donor, "static inline unsigned count_read", "extern const uint8_t control_start"),
        "recovery.inc": hpi.haf.part(donor, "static void hold(void)", "/* Own the actual arena"),
        "guard.inc": hpi.haf.part(donor, "static unsigned diff", "static void prepare"),
        "w8.inc": (N64 / "rsp/gemv_w8.c").read_text(),
        "gemv_w8.h": (N64 / "rsp/gemv_w8.h").read_text(),
    }

    def expand(match):
        name = match.group(1)
        if name in parts:
            return re.sub('^#include "([^"]+)"$', expand, parts[name], flags=re.M)
        return hpi.haf.emit.sdk(name)

    return re.sub('^#include "([^"]+)"$', expand, (HERE / "guest.c").read_text(),
                  flags=re.M).replace("HAC,", "HVW,")


if __name__ == "__main__":
    sys.stdout.write(source(sys.argv[1]))
