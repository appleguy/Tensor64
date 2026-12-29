"""Build and check the USB successor without modifying the .340 fixture."""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PIN = "84375bc0889ee80d35a6807eef7dac9f9a0a80f3"
BUILD = "/Volumes/NVM/T64-build/tinybrain-affine-usb-20261228"
ROM = "tinybrain_affine_usb.z64"
AFFINE = "tinybrain_affine_native"


def repo_file(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:benchmarks/n64/{path}"],
                                   cwd=HERE, text=True)


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected a unique donor anchor: {old}")
    return source.replace(old, new, 1)


def donor():
    directory = HERE.parent / AFFINE
    for name in ("run.py", "fixture.h", "guest.c", "host.c", "native.S", "Makefile"):
        if (directory / name).read_text() != repo_file(PIN, f"{AFFINE}/{name}"):
            raise ValueError(f"Pinned .340 donor drift: {name}")
    scope = {"__file__": str(directory / "run.py"), "__name__": "pinned_affine"}
    exec(repo_file(PIN, f"{AFFINE}/run.py"), scope)
    scope.update(BUILD=BUILD, ROM=ROM)
    return scope


def guest(source, header, revision):
    source = source.replace("#include <libdragon.h>", "#include <libdragon.h>\n" + header, 1)
    source = f'#define BUILD_ID "{revision}"\n' + source
    source = once(source, "static void wait_for(", (HERE / "status.inc").read_text() +
                  "\nstatic void wait_for(")
    source = once(source, '            for (;;) {}', '            fail_idle();')
    source = once(source, "    debug_init_isviewer();", """    debug_init_isviewer();
    const bool usb = debug_init_usblog();
    t64_status_init(ROM_NAME, BUILD_ID);
    t64_status_update(&(t64_status_data){.phase="VERIFY", .reason="NATIVE Q4"});
    debugf("TBAQ,HOST,mode=%s,build=%s\\n", usb ? "usb" : "fallback", BUILD_ID);""")
    source = once(source, "        return 1;\n    }", "        fail_idle();\n    }")
    return once(source, '    debugf("TBAQ,END,cases=24,bad=%u\\n",failures);',
                '    debugf("TBAQ,END,cases=24,bad=%u\\n",failures);\n    print_idle(failures);')


def build(env):
    rev = subprocess.check_output(["git", "log", "-1", "--format=%h", "--", "."],
                                  cwd=HERE, text=True).strip()[:8]
    header = (HERE.parent / "common/t64_status.h").read_text()
    status = once((HERE.parent / "common/t64_status.c").read_text(),
                  '#include "t64_status.h"', header)
    mk = repo_file(PIN, f"{AFFINE}/Makefile").replace("tinybrain_affine_native", "tinybrain_affine_usb")
    mk = mk.replace("T64 Native Affine", "T64 Affine USB")
    mk = once(mk, "obj/guest.o obj/embed.o", "obj/guest.o obj/embed.o obj/status.o")
    mk += ("\n.PHONY: status\nstatus:\n"
           "\t$(N64_CC) $(N64_CFLAGS) -DT64_STATUS_NO_SCREENSHOTS=1 -x c -c - -o obj/status.o\n")

    def make(target, data=None):
        env["mac"]("bash", "-ec",
                   'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
                   'make -f <(printf "%s\\n" "$1") "N64_INST=$2" "$3"',
                   "affine-usb", mk, env["SDK"], target, data=data)

    subprocess.run(["fleet-ssh", "-C", "/Volumes/NVM/T64-build", "mac.local",
                    "mkdir", "-p", BUILD + "/obj"], check=True)
    make("native", repo_file(PIN, f"{AFFINE}/native.S"))
    make("embed", env["EMBED"])
    make("guest", guest(env["program"]("guest.c"), header, rev))
    make("status", status)
    make(ROM)


def ares(env):
    source = env["blob"]("v6_k3_stripe/ares.sh")
    source = (source.replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", BUILD)
              .replace("v6_k3_stripe", "tinybrain_affine_usb")
              .replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1",
                       "TBAQ,END,cases=24,bad=0")
              .replace('if b"V6KV,END," in tail and b"\\n" in tail.split(b"V6KV,END,")[-1]:',
                       'if b"TBAQ,IDLE," in tail and b"\\n" in tail.split(b"TBAQ,IDLE,")[-1]:')
              .replace("V6KV,FAIL,", "TBAQ,FAIL,")
              .replace('not in tail:', 'not in tail or b",idle=1,bad=0" not in tail:'))
    subprocess.run(["bash", "-ec", source], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "ares"))
    args = parser.parse_args()
    env = donor()
    (build if args.mode == "build" else ares)(env)
