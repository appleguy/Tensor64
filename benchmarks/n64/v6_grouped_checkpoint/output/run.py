"""Build and emulate the paired output checkpoint image."""
import subprocess
import sys
from emit import HERE, NAME, base, derived, once, source


def script(kind):
    scope = {k: getattr(base, k) for k in ("HERE", "MAC_PIN", "NAME", "donor", "once", "pinned")}
    scope["__name__"] = "reducer_run"
    exec(once(source("run.py"), "from emit import HERE, MAC_PIN, NAME, donor, once, pinned", ""), scope)
    text = derived(scope["script"](kind))
    if kind == "link":
        # Same 16 KiB I-cache index as the control sweep. The initially
        # linked candidate overlapped the PI open/close code on a hit.
        text = once(text, "obj/guest.o(.text.reduce_normal_strip*)",
                    "obj/guest.o(.text.reduce_normal_strip*)\n"
                    "        . = ALIGN(0x4000) + 0xc40;\n"
                    "        obj/guest.o(.text.checked_sweep)")
    if kind == "build":
        text = once(text, " || test -w v6_output_checkpoint.z64", "")
        text += """
run 'cmp obj/q4.bin ../v6-qkv-reduce-20261228/obj/q4.bin &&
     cmp obj/carrier.bin ../v6-qkv-reduce-20261228/obj/carrier.bin'
"""
    if kind == "ares":
        text = once(text, "fallback,cases=10", "boot,cases=10")
    return text


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "link":
        print(script(kind), end="")
    else:
        subprocess.run(["bash", "-ec", script(kind), NAME, str(HERE)], check=True)
