"""Build or run the matched guest on the existing Mac toolchain."""
import subprocess
import sys

from emit import HERE, MAC_PIN, NAME, donor, donor_source, for_wide, module, once


def script(kind):
    old = sys.modules["emit"]
    try:
        sys.modules["emit"] = donor
        run = module("concurrent_run", HERE / "run.py", donor_source("run.py"))
        source = for_wide(run.script(kind))
    finally:
        sys.modules["emit"] = old
    if kind == "link":
        source = once(source, ".text.project_scheduled .text.project_groups_scheduled ", "")

        source = once(source, ' .text.softmax*)\n"""', ''' .text.softmax*)
        . = ALIGN(32);
        v_cache_origin = .;
        obj/guest.o(.text.project_scheduled)
        . = v_cache_origin + 0x4000;
        obj/guest.o(.text.project_wide)
"""''')
    if kind == "build":
        source = once(source, "python3 -B emit.py q4 | build q4",
                      "python3 -B emit.py q4 | build q4\nrun 'cmp obj/q4.bin ../v6-qkv-concurrent-20261228/obj/q4.bin'")
    return source


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "link":
        print(script(kind), end="")
    else:
        subprocess.run(["bash", "-ec", script(kind), NAME, str(HERE)], check=True)
