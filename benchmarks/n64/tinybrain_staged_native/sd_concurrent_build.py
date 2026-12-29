"""Link the isolated step5r2 comparison with the pinned probe SDK recipe."""
import sys
import build
import sd_probe_build as probe

if __name__ == "__main__":
    build.NAME=probe.NAME="tinybrain_sd_concurrent"
    build.MAC=probe.OUT="/Volumes/NVM/T64-build/tinybrain-sd-concurrent-20261229"
    if sys.argv[1]=="build":
        build.REF=build.CONTROLLER=probe.PIN
        driver=(build.CORE/"v8_image_c_sd_probe.h").read_text()
        build.EXTRA["v8_image_c_sd_probe.h"]=driver.replace(
            '#include "v8_image_c.h"',build.source(build.CORE/"v8_image_c.h"))
        probe.link("sd_concurrent.c","TinyBrain SD Concurrent")
    elif sys.argv[1]=="ares":
        build.ares("TBZC")
    else:
        raise SystemExit("expected build or ares")

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
