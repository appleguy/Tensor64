"""Opt-in V6KC. Relink the V6KV sweep out of reduce4's I-cache indices."""
import argparse
import json
from pathlib import Path
import subprocess

import emit
from check_receipt import validate


HERE = Path(__file__).resolve().parent
PIN = "2a45a70b96b7b86b95a5bfdfa25b98510c7f53ac"
ROOT = "/Volumes/NVM/T64-build"
BUILD = ROOT + "/v6-k3-color-20261228"

# The five status sections occupy 0x940 bytes with alignment, exactly the
# original sweep section. Other .text.* input sections retain linker order.
# Keep the stock .boot, .text, library, segment and data rules in force.
ORDER = """
        obj/guest.o(.text.outer .text.reduce4 .text.reduce6 .text.profile_pi_idle
                    .text.payload_byte .text.oracle_half .text.verify.isra.0
                    .text.prepare.isra.0 .text.project_stripe .text.profile_cart_read
                    .text.k_fixture .text.reference .text.pipe_profile_leave
                    .text.pipe_profile_recover .text.close_profile.part.0 .text.fail
                    .text.wait_slow .text.finish_pi .text.open_profile .text.reduce_exact
                    .text.reduce.isra.0)
        obj/t64_status.o(.text.get_phase_color .text.draw_glyph .text.draw_text.part.0
                         .text.draw_rect .text.boot_layout)
        obj/guest.o(.text.measure .text.startup.main)
        obj/sc64aux.o(.text.*)
        obj/crash_recovery.o(.text.*)
        obj/guest.o(.text.sweep)
"""


def launch(command, *, data=None):
    subprocess.run(command, cwd=HERE, input=data, text=True, check=True)


def link_order():
    # Generate a job-local linker input. The installed toolchain stays intact.
    launch(["fleet-ssh", "-C", BUILD, "mac.local", "python3 -B -"], data=f"""
from pathlib import Path
sdk = Path.home()/".local/share/n64-toolchain/mips64-elf/lib/n64.ld"
hook = "        *(.text.*)"
s = sdk.read_text()
if s.count(hook) != 1:
    raise ValueError("unrecognized .text fallback rule")
Path("obj/color.ld").write_text(s.replace(hook, {ORDER!r} + hook))
""")


def build():
    launch(["git", "diff", "--quiet", PIN, "--", "build.sh", "emit.py", "guest.inc", "host.inc",
            "fixture.inc", "project.inc", "value.inc", "ares.sh", "check_receipt.py"])
    # Use the original build and Ares commands with unique outputs. The old
    # pin is read only as the assembly, carrier and opcode comparator.
    driver = (HERE/"build.sh").read_text().replace("v6-k3-stripe-20261228", BUILD.split("/")[-1])
    driver = driver.replace("k3_stripe", "k3_color").replace("python3 -B emit.py", "python3 -B color.py")
    at = "python3 -B color.py host | build host"
    if driver.count(at) != 1:
        raise ValueError("missing host target")
    driver = driver.replace(at, "python3 -B color.py order\n" + at)
    driver += "\nrun 'chmod a-w v6_k3_color.z64 && zhash v6_k3_color.z64'\n"
    launch(["bash", "-ec", driver, str(HERE/"color.py")])


def generate(kind):
    src = emit.emit(kind)
    if kind == "rules":
        hook = "include $(N64_INST)/include/n64.mk"
        if src.count(hook) != 1:
            raise ValueError("unexpected SDK include")
        src = src.replace(hook, hook + """
N64_LDFLAGS := $(subst -Tn64.ld,-Tobj/color.ld,$(N64_LDFLAGS))
""").replace("v6_k3_stripe", "v6_k3_color").replace("T64 V6 K3 Stripe", "T64 V6 K3 Color")
    if kind == "guest":
        src = src.replace('"v6_k3_stripe"', r'"v6_k3_color\0"').replace("v6kvs28", "v6kvc28")
        src = src.replace("V6KV,", "V6KC,")
    return src


def ares():
    driver = (HERE/"ares.sh").read_text().replace("v6-k3-stripe-20261228", BUILD.split("/")[-1])
    driver = driver.replace("v6_k3_stripe", "v6_k3_color").replace("V6KV,", "V6KC,")
    launch(["bash", "-ec", driver, str(HERE/"color.py")])


def check(log):
    # Validate new identifiers before handing off to the common .189 check.
    lines = [x for x in log.read_text(errors="replace").splitlines() if x.startswith("V6KC,")]
    if not lines[1].startswith("V6KC,BOOT,build=v6kvc28,"):
        raise ValueError("wrong color boot")
    result = validate((x.replace("V6KC,", "V6KV,", 1).replace("v6kvc28", "v6kvs28") for x in lines),
                      "fallback")
    result.update(build="v6kvc28", terminal=lines[-1], timing_usable=False)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action")
    p.add_argument("log", nargs="?", type=Path)
    a = p.parse_args()
    if a.action == "build":
        build()
    elif a.action == "order":
        link_order()
    elif a.action == "ares":
        ares()
    elif a.action == "check":
        check(a.log)
    elif a.action == "audit":
        launch(["fleet-ssh", "-C", BUILD, "mac.local", "python3 -B -"],
               data=(HERE/"color_audit.py").read_text())
    else:
        print(generate(a.action), end="")


if __name__ == "__main__":
    main()

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.202
