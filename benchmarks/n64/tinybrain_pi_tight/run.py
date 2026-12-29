"""Stream a PI-only guest and the unmodified SDK recovery components to Mac."""
from pathlib import Path
import subprocess
import sys

PACKED = "--packed" in sys.argv
if PACKED:
    from packed_receipt import geometry
else:
    from check_receipt import geometry

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"v6_grouped_checkpoint"
PIN = "16302d338c3dfcffa89f530f183324bc725f50d0"
NAME = "tinybrain_pi_packed" if PACKED else "tinybrain_pi_tight"
MAC = "tinybrain-pi-packed-20261228" if PACKED else "tinybrain-pi-tight-r2-20261228"
BUILD = "/Volumes/NVM/T64-build/"+MAC


def donor(kind):
    return subprocess.check_output([sys.executable, "-B", "emit.py", kind], cwd=BASE, text=True)


def guest():
    text = donor("guest")
    header = text[:text.index("#ifndef T64_Q6_SCALE_H")]
    count = text[text.index("static inline unsigned count(void)"):text.index("static __attribute__((noinline)) void wait_slow")]
    boot = text[text.index("#ifndef T64_PI_DOM1"):text.index("/* Inserted before the .24.10")]
    plan = "typedef struct {unsigned src,dst,bytes;} job;\nstatic const job jobs[]={\n"
    plan += "".join(f"    {{{src:#x},{dst:#x},{n}}},\n" for src, dst, n, _ in geometry())
    plan += "};\nenum { CASES=sizeof jobs/sizeof jobs[0] };\n"
    body = (header+"#include <libdragon.h>\n#include <rsp.h>\n#include <string.h>\n"+count+
            boot.replace("V6GP,", "V6PT,")+plan+(HERE/"guest.inc").read_text())
    if PACKED:
        body = (body.replace("tinybrain_pi_tight", NAME).replace("V6PT", "V6PK")
                .replace("v6pt28", "v6pk28").replace("Tight PI", "Packed PI"))
    return body


def run(cmd, data=""):
    subprocess.run(["fleet-ssh", "-C", BUILD, "mac.local", cmd], input=data, text=True, check=True)


def build():
    subprocess.run(["fleet-ssh", "-C", "/Volumes/NVM/T64-build", "mac.local",
                    "mkdir -p "+BUILD+"/obj"], check=True)
    run(f"test ! -e {NAME}.z64")
    rules = (donor("rules").replace("v6_grouped_checkpoint", NAME)
             .replace("T64 V6 Group CP", "T64 Packed PI" if PACKED else "T64 Tight PI")
             .replace("obj/embed.o ", "").replace(" --align 524288 obj/carrier.bin", ""))
    for target, data in (("guest", guest()), ("sc64aux", donor("sdk/sc64aux.c")),
                         ("crash_recovery", donor("sdk/crash_recovery.c")),
                         ("status", donor("sdk/common/t64_status.c")), (NAME+".z64", "")):
        subprocess.run(["fleet-ssh", "-C", BUILD, "mac.local", "bash", "-ec",
                        'export TMPDIR="$PWD/obj"; make -B -f <(printf "%s\\n" "$1") "$2"',
                        NAME, rules, target], input=data, text=True, check=True)
    run(f"chmod a-w {NAME}.z64 obj/{NAME}.elf")


def ares():
    script = subprocess.check_output([sys.executable, "-B", "-c",
        'from run import script; print(script("ares"))'], cwd=BASE, text=True)
    script = (script.replace("v6-grouped-checkpoint-20261228", MAC)
              .replace("v6_grouped_checkpoint", NAME).replace("V6GP", "V6PK" if PACKED else "V6PT")
              .replace("boot,cases=10", "boot,cases=32"))
    subprocess.run(["bash", "-ec", script], check=True)


if __name__ == "__main__":
    for name in ("boot.inc", "emit.py", "run.py"):
        old = subprocess.check_output(["git", "cat-file", "blob",
            f"{PIN}:benchmarks/n64/v6_grouped_checkpoint/{name}"], cwd=HERE)
        if old != (BASE/name).read_bytes():
            raise ValueError("changed boot donor")
    {"build":build, "ares":ares, "guest":lambda:print(guest())}[sys.argv[1]]()
