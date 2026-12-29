"""Physical TBRH build. No emulator probe into the save shadow."""
import sys
import build
from resident_build import resident, configure, edit, check_lookup


def usb_only(unit,data):
    data=resident(unit,data)
    if unit.name=="native.c":
        data=edit(data,"    debug_init_isviewer();\n","")
        data=edit(data,'"tinybrain_staged_resident"','"tinybrain_staged_resident_usb"')
    return data


if __name__=="__main__":
    configure("all")
    check_lookup()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-resident-usb-20261228"
    build.NAME="tinybrain_staged_resident_usb"
    {"build":lambda:build.build(mixed=True,adapt=usb_only)}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
