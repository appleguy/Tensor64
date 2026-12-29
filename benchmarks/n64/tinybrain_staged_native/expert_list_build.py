"""One guarded, fresh-AUX L1 E2 gate/up comparison, without a model decode."""
import argparse
import json
from pathlib import Path
import subprocess

import build
from generate_v8_lookup import band_key
from mixed_build import configure
from planned_resident_build import manifest_entries
from resident_expert_build import expert_map

TARGET = "tinybrain_expert_list"
OUT = "/Volumes/NVM/T64-build/tinybrain-expert-list-20261229"


def oracle():
    code=(build.N64/"tinybrain_packed_timed/stage_oracle.py").read_bytes()
    words=json.loads(subprocess.check_output(
        ["fleet-ssh","-C","/mnt/d/t64/packed-v8-20261228","flux",
         "python3","-B","-","expert"],input=code))
    if len(words)!=1024:
        raise ValueError("incomplete expert outputs")
    return ",".join(f"0x{int(w,16):08x}u" for w in words)


def program(wrap=False,roll=False):
    entries=manifest_entries(build.EXTRA["v8_lookup_generated.h"])
    for r,base in ((5,93324),(6,104226)):
        for i in range(8):
            if entries[band_key(1,r,2,i*64)]!=(base+56*i,28416,28672,768,64,1):
                raise ValueError("expert LBA or packet geometry changed")
    aux=(build.HERE/"resident_follow_aux.inc").read_text().replace(
        "54425247","54425734" if roll else "54425738" if wrap else "5442454c")
    flags = "#define EL_WRAP\n#define EL_ROLL\n" if roll else "#define EL_WRAP\n" if wrap else ""
    return flags + (build.source(build.HERE/"expert_list.inc")
            .replace("EL_STARTUP",aux).replace("EL_EXPECTED",oracle())
            .replace("EL_MAP",expert_map()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","ares"))
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--wrap",action="store_true",help="two 80-job LIST sessions across slot 63")
    modes.add_argument("--roll",action="store_true",help="four rolling pages in alternating banks")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.output is None:
        args.output=Path(OUT.replace("-list-","-roll-" if args.roll else "-wrap-" if args.wrap else "-list-"))
    if args.output.parent!=Path(OUT).parent:
        parser.error("use a fresh SDK output directory")
    configure()
    build.MAC=str(args.output)
    build.NAME="tinybrain_expert_roll" if args.roll else "tinybrain_expert_wrap" if args.wrap else TARGET
    for name in ("v8_image_c.h","v8_image_c_ahead.h","v8_image_c_pages.h"):
        build.EXTRA[name]=(build.CORE/name).read_text()
    source=program(args.wrap,args.roll)
    if args.action=="ares":
        # Physical guests never probe ISViewer. Ares has no USB log.
        build.MAC+="-ares"
        source=source.replace("    debug_init_usblog();",
                              "    debug_init_isviewer();\n    debug_init_usblog();")
    def adapt(unit,data):
        if unit.name=="native.c":
            return source
        return data
    build.build(mixed=True,adapt=adapt)
    if args.action=="ares":
        build.ares("TBW4" if args.roll else "TBW8" if args.wrap else "TBEL")


if __name__=="__main__":
    main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
