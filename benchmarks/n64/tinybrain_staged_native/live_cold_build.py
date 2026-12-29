"""TBLK: TBLC local policy with the SDK timeout selection off the hot SP poll."""
from pathlib import Path
import argparse

import build
import live_resident_build as control


def cold_wait(data):
    # The SDK's two limits are 250 * 46875 and 250 * 72000 Count ticks.
    # Keep the SDK comparison (including the strict >) for either console.
    signature = "static bool wait_sp(unsigned mask, unsigned target)"
    data = control.edit(data, signature, """static __attribute__((cold,noinline))
bool pk_timeout_expired(uint32_t elapsed)
{
    return elapsed > TICKS_FROM_MS(250);
}

""" + signature)
    return control.edit(data, "if (pk_count() - start > TICKS_FROM_MS(250))",
                        """const uint32_t elapsed = pk_count() - start;
        if (elapsed > 11718750u && pk_timeout_expired(elapsed))""")


def variant(unit, data):
    data = control.variant(unit, data, base=0x10100800)
    if unit.name == "packed_kernels.c":
        return cold_wait(data)
    if unit.name == "native.c":
        return (data.replace("TBLC,", "TBLK,").replace('"TBLC"', '"TBLK"')
                .replace('"tblc28"', '"tblk28"')
                .replace('"tinybrain_live_resident"', '"tinybrain_live_cold"'))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    if out.parent != Path("/Volumes/NVM/T64-build"):
        parser.error("use a fresh SDK output directly under /Volumes/NVM/T64-build")
    control.check_cart(0x10100800)
    control.configure("all")
    control.check_lookup()
    build.MAC, build.NAME = str(out), "tinybrain_live_cold"
    build.build(mixed=True, adapt=variant)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
