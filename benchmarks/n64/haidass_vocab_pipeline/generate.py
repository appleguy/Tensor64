"""Use the sealed HVW source through Git, including its unchanged RSP overlay."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PIN = "7f4ad35f7ccd59c6ad40e65b01feab8e28d76d97"


def blob(path):
    return subprocess.check_output(["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/{path}"],
                                   cwd=HERE, text=True)


def window(name):
    return blob("haidass_vocab_window/" + name)


def subsection(text, start, end):
    index = text.index(start)
    return text[index:text.index(end, index)]


def source(stage):
    if stage in ("Makefile", "embed.S"):
        return window(stage).replace("haidass_vocab_window", "haidass_vocab_pipeline")
    if stage == "w8":
        return blob("rsp/rsp_gemv_w8.S")
    # The HVW emitter resolves the accepted SDK source pins itself. Ensure
    # the owning emitter is unchanged before using its established route.
    emitter = HERE.parent / "haidass_vocab_window/generate.py"
    if emitter.read_text() != window("generate.py"):
        raise ValueError("changed HVW emitter")
    if stage.startswith("sdk/"):
        return subprocess.check_output([sys.executable, "-B", str(emitter), stage], cwd=HERE, text=True)
    layout = window("window.h")
    layout = layout[:layout.index("typedef struct")] + layout[layout.index("static inline uint32_t fixture_mix"):]
    parts = {
        "schedule.h": (HERE / "schedule.h").read_text(),
        "window.h": layout,
    }
    if stage == "guest":
        guest = subprocess.check_output([sys.executable, "-B", str(emitter), "guest"], cwd=HERE, text=True)
        parts.update({
            "support.inc": subsection(guest, "\n#line 1 \"crash_recovery.h\"", "typedef struct {\n    unsigned begin, len0"),
        })
    elif stage != "host":
        raise ValueError(stage)

    def expand(match):
        return re.sub('^#include "([^"]+)"$', expand, parts[match.group(1)], flags=re.M)

    return re.sub('^#include "([^"]+)"$', expand, (HERE / (stage + ".c")).read_text(),
                  flags=re.M).replace("HVW,", "HVP,")


if __name__ == "__main__":
    sys.stdout.write(source(sys.argv[1]))
