"""TBRF. Change only eligibility in TBRX's descending fanout / low ID ranking."""
import sys
import build
from resident_expert_build import expert, configure, check_lookup, edit


def by_count(data):
    return edit(data,"if (rh.phase==1) {\n        unsigned quota=",
                "if (rh.phase==1) {\n        last=used; /* all routed experts eligible */\n        unsigned quota=")


def frequency(unit,data):
    data=expert(unit,data)
    if unit.name!="native.c":
        return data
    return (by_count(data).replace("TBRX,","TBRF,").replace('"TBRX"','"TBRF"')
            .replace('"tbrx28"','"tbrf28"')
            .replace('"tinybrain_staged_resident_expert"','"tinybrain_staged_resident_frequency"'))


if __name__=="__main__":
    configure("all")
    check_lookup()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-resident-frequency-20261228"
    build.NAME="tinybrain_staged_resident_frequency"
    {"build":lambda:build.build(mixed=True,adapt=frequency)}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
