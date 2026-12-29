"""Cold attention comparison without the production audit hooks."""
import importlib.util
import subprocess
import sys

import run as timed
from run import BASE, HERE

REV = "285541de0ac451ca355d20451ab54df1391bb843"
timed.NAME = "tinybrain_packed_attention_timed"
timed.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-attention-timed-20261228"
timed.END = "TBAT,END,cases=2,runs=4,bad=0,drain=1"


def guest(base):
    timing = (HERE/"timed.inc").read_text()
    prefix = base.source(BASE/"check.c").split("static unsigned run_case(")[0]
    head = timing[timing.index("static inline unsigned tbpt_count"):timing.index("static void finish_guest")]
    finish = (timing[timing.index("static void finish_guest"):timing.index("    for (unsigned i=0;i<used;")]
              + "    emit();\n" + timing[timing.index("    if (bad)\n"):timing.index("static bool timed_prepare")])
    finish = finish.replace("TBPT,", "TBAT,").replace("tbpt28", "tbat28").replace("cases=18,runs=5", "cases=2,runs=4")
    reader = att.reader_oracle()
    header = base.donor("tinybrain/v6_fp16_attention.h")
    if not reader.endswith(header):
        raise ValueError("reader header")
    fixture = base.source(BASE/"check_attention.inc").split("void tb_att_check(")[0]
    wrapper = (HERE/"attention.inc").read_text()
    return (prefix + "\n#include <rsp.h>\n" + head + reader[:-len(header)]
            + wrapper.replace("/* READER */", header).replace("/* REFERENCES */", fixture)
            .replace("/* HANDBACK */", finish))


if __name__ == "__main__":
    base = timed.donor()
    for f in ("run_attention.py", "attention.c", "attention.h", "attention.S",
              "attention_embed.S", "check_attention.inc"):
        if subprocess.check_output(["git", "show", f"{REV}:benchmarks/n64/{BASE.name}/{f}"],
                                   cwd=HERE) != (BASE/f).read_bytes():
            raise ValueError("attention source changed: "+f)
    spec = importlib.util.spec_from_file_location("att", BASE/"run_attention.py")
    att = importlib.util.module_from_spec(spec)
    sys.modules["run"] = base
    try:
        spec.loader.exec_module(att)
    finally:
        sys.modules["run"] = timed
    timed.guest = guest
    {"build": lambda: timed.build(base, attention=att), "ares": lambda: timed.ares(base),
     "guest": lambda: print(guest(base))}[sys.argv[1]]()
