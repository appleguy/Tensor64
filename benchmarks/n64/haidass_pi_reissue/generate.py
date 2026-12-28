"""Stream the existing HAF oracle, profile and unchanged ScaledGemv_Batch source."""
from pathlib import Path
import importlib.util
import re
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
spec = importlib.util.spec_from_file_location("haf", N64/"haidass_acc_family/generate.py")
haf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(haf)


def source(stage):
    if stage == "batch":
        return (N64/"kernels/rsp_scaled_i4.S").read_text()
    if stage.startswith("sdk/"):
        return haf.emit.sdk(stage)
    if stage not in ("guest", "host", "branches"):
        raise ValueError(stage)
    donor = haf.original("guest.c")
    host = (N64/"sol5_pipeline_v1/main.c").read_text()
    parts = {
        "layout.h": (HERE/"layout.h").read_text(),
        "fixture.h": (N64/"haidass_acc_family/fixture.h").read_text(),
        "synthetic.inc": haf.part(haf.original("fixture.h"), "static void put16", "static void make_fixture"),
        "profile.inc": haf.part(donor, "static inline unsigned count_read", "extern const uint8_t control_start"),
        "recovery.inc": haf.part(donor, "static void hold(void)", "/* Own the actual arena"),
        "guard.inc": haf.part(donor, "static unsigned diff", "static void prepare"),
        "unpack.inc": haf.part(host, "static inline void unpack_dots", "static bool guards_ok"),
    }
    if stage == "branches":
        code = (HERE/"guest.c").read_text()
        parts["types.inc"] = haf.part(code,"enum { FIRST=", "static reading cases")
        parts["policy.inc"] = haf.part(code,"/* Count intervals", "static void measure")
    def include(match):
        name = match.group(1)
        if name in parts:
            return re.sub('^#include "([^"]+)"$', include, parts[name], flags=re.M)
        return haf.emit.sdk(name)
    s = re.sub('^#include "([^"]+)"$', include, (HERE/(stage+".c")).read_text(), flags=re.M)
    if stage == "guest":
        s = s.replace("HAC,", "HPI,")
        if s.count("HPI,IMAGE,") != 1 or s.count("HPI,FAIL,") != 1:
            raise ValueError("unexpected profile expansion")
    return s


if __name__ == "__main__":
    sys.stdout.write(source(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203
