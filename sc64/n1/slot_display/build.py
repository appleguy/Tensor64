"""Build just the independent December 25 N1 display program, never a packed image."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

SOURCE = Path(os.environ.get("N1_SOURCE", "/Volumes/NVM/T64-build/holdout-sdvi-20261225-r4/narrow_control")).resolve()
BUILD = Path(os.environ.get("N1_BUILD", "/Volumes/NVM/T64-build/n1-display-slots-20261227")).resolve()
SDK = Path(os.environ.get("N1_SDK", "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain")).resolve()
REV = "7e8d2b177172db1021fbb5d6cf274dadb7cec359"
PACKED = "2770bfb7bb7912a15bcf4100a51463e75b047e2cc30877763b58355828b07e7e"
HASHES = {
    "token.c": "42fb9e926cc74501c5d419a99aad6765af1311ce3d75a9fba649d2debab2a68a",
    "n1_rsp.h": "e226ea973d95e926132c58e4592d33f2012d24c213e3f6649b98fc9522a5b727",
}
ARMS = ("P062", "P060", "W062", "W060")
PREFIX = 0x180000
END = 0x3D07800
GUEST = None


def zhash(data):
    if isinstance(data, Path):
        out = subprocess.check_output(["zhash", str(data)])
    else:
        out = subprocess.check_output(["zhash", "-"], input=data)
    return out.decode().split()[0]


def source(name):
    raw = subprocess.check_output(["git", "-C", SOURCE, "show", f"{REV}:{name}"])
    if zhash(raw) != HASHES[name]:
        raise ValueError(f"wrong source revision for {name}")
    return raw.decode()


def change(s, anchor, new):
    if s.count(anchor) != 1:
        raise ValueError(f"expected one instance of {anchor!r}")
    return s.replace(anchor, new)


def guest():
    s = source("token.c")
    s = change(s, '#include "n1_rsp.h"', '\n#line 1 "n1_rsp.h"\n' + source("n1_rsp.h") +
               '\n#line 1 "slots.h"\n' + GUEST + '\n#line 42 "token.c"')
    s = change(s, "placement_arm = io_read(PLACEMENT_SELECTOR);",
               "placement_arm = select_slots(io_read(PLACEMENT_SELECTOR));")
    s = change(s, "placement_arm != 'N' && placement_arm != 'P' && placement_arm != 'W'", "!placement_arm")
    s = change(s, '"62 expert slots"', 'eligible == 62 ? "62 expert slots" : "60 expert slots"')
    s = change(s, "    x_init(); pi_disarm();", r'''    if (!apply_slot_policy()) {
        debugf("ERR,slot allocation\nSAVE_DMA_COMPLETE,DONE\n"); while (1) {}
    }
    report_slots();
    x_init(); pi_disarm();''')
    # A completion marker denotes a stopped guest. Keep the verdict separate.
    start = s.index('debugf("STATUS,')
    end = s.index('debugf("SAVE_DMA_COMPLETE', start)
    return s[:start] + r'''debugf("STATUS,N1_DISPLAY_SLOTS,%s\n",
        !n1_err && steps == 58 && !x_tokens && !x_bad_total && !x_fail ? "passed" : "failed");
    ''' + s[end:]


def toolflags():
    # Ask the original SDK make rules for flags. Do not invoke the old build.
    recipe = f"N64_INST={SDK}\nBUILD_DIR=obj\ninclude {SDK}/include/n64.mk\n" + (
        "show:\n\t@echo $(N64_CFLAGS)\n\t@echo $(N64_LDFLAGS)\n")
    flags = subprocess.check_output(["make", "-sf", "-", "show"], input=recipe.encode())
    cflags, ldflags = (shlex.split(row) for row in flags.decode().splitlines())
    return cflags, ["-Wl," + s for s in ldflags]


def compile_guest():
    cflags, ldflags = toolflags()
    bindir = SDK / "bin"
    cross = str(bindir / "mips64-elf-")
    obj = Path("obj")
    obj.mkdir(exist_ok=True)
    stem = obj / "n1_slots"
    elf = stem.with_suffix(".elf")
    sym = Path(str(elf) + ".sym")
    payload = obj / "n1_slots.load"
    output = Path("n1_slots.z64")
    flags = ["-fno-fast-math", "-ffp-contract=off", "-fno-math-errno", "-Wno-unused-function",
             "-Wno-unused-variable", "-Wno-misleading-indentation", "-DN1_SDF=1", "-DN1_SDL",
             "-DX_CAP=62", "-DX_SECT=0", "-I" + str(SOURCE), "-I" + str(SOURCE / "inc")]
    subprocess.run([cross+"gcc", *cflags, *flags, "-x", "c", "-c", "-", "-o", stem.with_suffix(".o")],
                   input=('#line 1 "token.c"\n' + guest()).encode(), check=True)
    objects = [SOURCE / "obj" / (name + ".o") for name in
               ("sc64aux", "rsp_rows", "rsp_w8", "rsp_pair", "rsp_attn")]
    subprocess.run([cross+"g++", "-o", elf, stem.with_suffix(".o"), *objects,
                    "-lc", "-mabi=o64", *ldflags, "-Wl,--wrap,surface_alloc,--wrap,usb_write",
                    "-Wl,-Map=obj/n1_slots.map"], check=True)
    subprocess.run([bindir / "n64sym", elf, sym], check=True)
    # Generate the stripped load image directly. Leave status and AUX strings
    # inspectable in the small program, with no copied ELF or packed model.
    subprocess.run([cross+"objcopy", "--strip-all", elf, payload], check=True)
    subprocess.run([bindir / "n64elfcompress", "-o", obj, "-c", "0", payload], check=True)
    subprocess.run([bindir / "n64tool", "--title", "N1 display slots", "--toc", "--output", output,
                    "--align", "256", payload, "--align", "8", sym, "--align", "8"], check=True)
    symbols = ["main", "usblog_write", "__wrap_usb_write", "usb_sc64_write", "usb_sendheartbeat",
               "slots_for", "sc64aux_init", "__wrap_surface_alloc", "ld_step", "ld_irq"]
    with Path("linked.list").open("wb") as listing:
        for name in symbols:
            subprocess.run([cross+"objdump", "-d", "--disassemble="+name, elf],
                           stdout=listing, check=True)
    names = [*objects, *(SOURCE / name for name in (
        "n1.h", "n1_map.h", "sdlist.h", "sdf.h", "x_sect.h", "sc64aux.h",
        "inc/fatfs/ff.h", "inc/fatfs/ffconf.h", "inc/fatfs/diskio.h")),
        SDK / "mips64-elf/lib/libdragon.a", SDK / "include/n64.mk"]
    return output.resolve(), {str(p): zhash(p) for p in names + [elf, Path("linked.list")]}


def logical_hash(program, arm, packed):
    if arm not in ARMS or len(program) > PREFIX-4:
        raise ValueError("invalid selector or oversized executable")
    with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        proc.stdin.write(program)
        proc.stdin.write(bytes(PREFIX-4-len(program)))
        proc.stdin.write(arm.encode("ascii"))
        with packed.open("rb") as source_rom:
            source_rom.seek(PREFIX)
            while chunk := source_rom.read(1 << 20):
                proc.stdin.write(chunk)
        proc.stdin.close()
        digest = proc.stdout.read().decode().split()[0]
        if proc.wait():
            raise RuntimeError("logical zhash failed")
    return digest


def verify_payload(packed):
    if packed.stat().st_size != END or zhash(packed) != PACKED:
        raise ValueError("wrong historical N1 image")
    with packed.open("rb") as rom:
        def read_at(off, n):
            rom.seek(off)
            return rom.read(n)
        if read_at(PREFIX-4, 4) != bytes(4):
            raise ValueError("selector is occupied")
        for old, shadow in ((0x37F7188, 0x1E0000), (0x38012C8, 0x1EA200)):
            if read_at(old, 41280) != read_at(shadow, 41280):
                raise ValueError("USB overlap shadows differ")
        if read_at(0x3CC7450, 12) != bytes.fromhex("000000010000000a00000040"):
            raise ValueError("need one ten-ID prompt and 64 steps")


def build():
    if SOURCE == BUILD or SOURCE in BUILD.parents:
        raise ValueError("the historical checkout is read-only")
    if (BUILD / "composition.json").exists():
        raise ValueError("this build is already pinned; use oracle.py to verify it")
    BUILD.mkdir(parents=True, exist_ok=True)
    os.chdir(BUILD)
    os.environ["TMPDIR"] = str(BUILD)
    os.environ["N64_INST"] = str(SDK)
    os.environ["PATH"] = str(SDK / "bin") + os.pathsep + os.environ["PATH"]
    packed = SOURCE / "token-rom.z64"
    verify_payload(packed)
    path, inputs = compile_guest()
    body = path.read_bytes()
    if not body.startswith(b"\x80\x37\x12\x40") or b"SAVE_DMA_COMPLETE,DONE" not in body:
        raise RuntimeError("unexpected executable or missing terminal")
    descriptor = {
        "revision": REV, "source_zhash": HASHES, "inputs_zhash": inputs,
        "program": str(path), "program_bytes": len(body), "program_zhash": zhash(body),
        "zero_pad_until": PREFIX-4, "selector": "4 ASCII bytes at zero_pad_until",
        "tail_source": str(packed), "tail_source_zhash": PACKED, "tail_start": PREFIX,
        "tail_end_exclusive": END, "assembled_zhash": {
            arm: logical_hash(body, arm, packed) for arm in ARMS},
        "guest_usb_write_range": [0x3800000, 0x3800200],
        "sd_list_write_range": [0x3F00000, 0x3F08000],
    }
    Path("composition.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    print(json.dumps(descriptor, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", action="store_true", help="render the build entry for stdin on the build host")
    args = parser.parse_args()
    if args.pipe:
        here = Path(__file__)
        print(here.read_text().replace("GUEST = None\n", "GUEST = " + repr(here.with_name("slots.h").read_text()) + "\n", 1))
    elif GUEST is not None:
        build()
    else:
        parser.error("Use --pipe and feed the output to python3 -B - on the build host.")


if __name__ == "__main__":
    main()
