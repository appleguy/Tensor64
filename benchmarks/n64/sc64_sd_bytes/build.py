"""Build a read-only TBSB witness in place with the joint service cross tools.

Usage: python3 -B build.py REPO OUT. OUT is a new directory under T64-build
on the Mac toolchain host. This program never calls a device operation.
"""
from pathlib import Path
import argparse
import json
import shlex
import subprocess
import sys

BASE = "d15a3d09b10f38927f883f4f5650f91a494a1fed"
HERE = Path(__file__).resolve().parent


def guest(stream, get):
    timing = get("tinybrain_packed_timed/timed.inc")
    gate = get("tinybrain_packed_timed/staged_gate.inc")
    share = get("tinybrain_packed_timed/staged_share.inc")
    part = stream.selected
    return "\n".join([
        "#include <libdragon.h>\n#include <string.h>",
        stream.expand("common/t64_status.h"), stream.expand("crash_recovery.h"),
        stream.expand("sc64aux.h"),
        part(timing, "static inline unsigned tbpt_count", "static void finish_guest"),
        part(gate, "#include <rsp.h>", "static _Alignas"),
        "static unsigned origin,epoch;",
        part(gate, "static volatile unsigned failure", "static bool transfer_once"),
        part(share, "enum { B = CART", "#ifndef SHARE_USE"),
        part(share, "typedef struct {", "static trial logbook"),
        part(share, "static bool stage_sd", "static bool audit_read"),
        part(share, "static void stop_list", "static bool consume"),
        (HERE/"guest.inc").read_text(),
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("out")
    args = ap.parse_args()
    if not args.out.startswith("sc64-sd-bytes-") or not args.out.replace("-", "").isalnum():
        ap.error("use a new sc64-sd-bytes-* build name")
    root = "/Volumes/NVM/T64-build"
    dest = root + "/" + args.out

    def get(name):
        return subprocess.check_output(["git","show",BASE+":benchmarks/n64/"+name],
                                       cwd=args.repo, text=True)

    def mac(cmd, src="", wd=dest):
        return subprocess.check_output(["fleet-ssh","-C",wd,"mac.local",cmd],input=src,text=True)

    folder = args.repo.resolve()/"benchmarks/n64/sc64_joint_service"
    sys.path.insert(0, str(folder))
    import stream
    if get("sc64_joint_service/stream.py") != (folder/"stream.py").read_text():
        raise ValueError("joint build helper changed")
    source = guest(stream,get)
    rules = (get("sc64_joint_service/Makefile")
             .replace("joint27","sdb28").replace("T64 Joint Service","T64 SD Bytes")
             .replace("sc64_joint_service","sc64_sd_bytes")
             .replace(" --offset 520192 obj/pattern.bin","").replace(".elf obj/pattern.bin",".elf"))
    mac("mkdir "+args.out+" && mkdir "+args.out+"/obj",wd=root)
    for target, text in (("guest",source), ("sc64aux",stream.expand("sc64aux.c")),
                         ("crash_recovery",stream.expand("crash_recovery.c")),
                         ("status",stream.expand("common/t64_status.c")),
                         ("sc64_sd_bytes.z64","")):
        cmd='export TMPDIR="$PWD/obj"; make -B -f <(printf "%s\\n" "$1") "$2"'
        print(mac(shlex.join(["bash","-ec",cmd,"sdb28",rules,target]),text),file=sys.stderr)
    checks = """
from pathlib import Path
import re
rom=Path("sc64_sd_bytes.z64").read_bytes()
assert rom[:4]==bytes.fromhex("80371240") and len(rom)<0x800000
assert rom[0x3c:0x3e]!=b"ED" and rom[0x3f]==0
for tag in (b"T64WORK1",b"T64STATUS1",b"sdb28",b"TBSB,READY,",b"TBSB,END,",b"sc64_sd_bytes"):
    assert tag in rom,tag
nm=Path("cpu.nm").read_text()
for name in ("main","sc64aux_poll","t64_crash_recovery_install","t64_status_init","debug_init_usblog"):
    assert re.search(r" "+name+"$",nm,re.M),name
print(len(rom))
"""
    size = int(mac("python3 -IB -",checks))
    hashes = mac("zhash sc64_sd_bytes.z64 obj/sc64_sd_bytes.elf").splitlines()
    print(json.dumps(dict(build=dest,base=BASE,support=stream.BASE,rom_bytes=size,
                          rom=hashes[0].split()[0],elf=hashes[1].split()[0],
                          aux="0x53444231",tag="sdb28"),indent=2))


if __name__ == "__main__":
    main()
