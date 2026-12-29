"""Stream the standalone step5r2 clock probe to the existing mac.local SDK."""
from pathlib import Path
import subprocess
import sys
import build

PIN = "055c9ae3164d09202f37da2c076623be28862af2"
NAME = "tinybrain_sd_probe"
OUT = "/Volumes/NVM/T64-build/tinybrain-sd-probe-20261229"


def link(unit="sd_probe.c", title="TinyBrain SD Probe"):
    build.REF = build.CONTROLLER = PIN
    build.remote("mkdir", "-p", OUT+"/build", directory=str(Path(OUT).parent))
    build.remote("test", "!", "-e", NAME+".z64", directory=OUT)
    rules = subprocess.check_output(
        ["git","show",PIN+":benchmarks/n64/tinybrain_answer/Makefile"],
        cwd=build.N64, text=True).replace("tinybrain_answer", NAME).replace("TinyBrain Native Answer",title)
    units = {"probe": build.HERE/unit, "status": build.N64/"common/t64_status.c",
             "sc64aux": build.N64/"sc64aux.c", "crash_recovery": build.N64/"crash_recovery.c"}
    objects = " ".join("build/"+name+".o" for name in units)
    rules = rules[:rules.index("OBJECTS =")] + f"""
OBJECTS = {objects}
build/{NAME}.elf: $(OBJECTS)
.PHONY: $(OBJECTS)
$(OBJECTS):
	$(N64_CC) $(CPPFLAGS) $(N64_CFLAGS) -fstack-usage -pipe -x c -c - -o $@
""" + rules[rules.index(NAME+".z64:"):rules.index(".DELETE_ON_ERROR:")] + """
	$(N64_OBJDUMP) -d $< > cpu.lst
	zhash $@ $<
	wc -c $@
	chmod a-w $@ $<
"""
    def make(*args, data=None):
        build.remote("env", "N64_INST="+build.SDK, "TMPDIR="+OUT+"/build", "bash", "-ec",
                     'rules="$1"; shift; gmake -f <(printf "%s\\n" "$rules") "$@"',
                     "probe", rules, *args, directory=OUT, data=data)
    skip = []
    for name, unit in units.items():
        obj = "build/"+name+".o"
        make(obj, data=build.source(unit))
        skip.extend(("-o", obj))
    make(*skip, NAME+".z64")


if __name__ == "__main__":
    build.MAC, build.NAME = OUT, NAME
    {"build":link, "ares":lambda:build.ares("TBZP")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
