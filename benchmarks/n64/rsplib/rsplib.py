#!/usr/bin/env python3
"""Compose rsplib blocks into IMEM payloads.

  rsplib.py build --out DIR     (needs N64_INST and go)

Reads registry.json (blocks, drivers, units) and plans.json (which units share
a page).  Writes, under DIR:
  seq/<plan>/       paged payload for the sequencer shell + rsplib_plans.h
  rsp_rsplib_*.S    the same pages as libdragon rspq overlays + rsplib_rspq.h
  catalog.json      measured byte sizes of every block and page
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
STUB_BYTES = 16


def load(name):
    return json.loads((HERE / name).read_text())


# ---- slicers: turn existing kernel sources into blocks -----------------

def split_entries(src: str, spec: dict) -> dict:
    """head (shared) -> loop (per variant) -> drain (shared).

    Each entry of the generated v2 kernel is `head, .Lblk loop, # drain, tail,
    break`.  Head and tail are emitted once, which only holds while they are
    identical across variants, so a difference is an error.
    """
    lines = (HERE / spec["kernel"]).read_text().splitlines()
    heads, drains, loops = {}, {}, {}
    for variant, label in spec["entries"].items():
        start = lines.index(label + ":")
        end = next(i for i in range(start, len(lines)) if lines[i].strip() == "break")
        body = lines[start + 1:end]
        loop_at = next(i for i, ln in enumerate(body) if ln.startswith(".Lblk"))
        drain_at = next(i for i, ln in enumerate(body) if ln.strip().startswith("# drain"))
        heads[variant] = body[:loop_at]
        loops[variant] = body[loop_at:drain_at]
        drains[variant] = body[drain_at + 1:]
    for what, parts in (("head", heads), ("drain", drains)):
        if len({"\n".join(p) for p in parts.values()}) != 1:
            raise SystemExit(f"{src}: {what} differs between variants; give each its own block")
    first = next(iter(spec["entries"]))
    drain = f"rsplib_blk_{src}_drain"
    blocks = {
        f"{src}_head": heads[first] + ["    jr    v1", "    nop"],
        f"{src}_drain": drains[first] + ["    jr    ra", "    nop"],
    }
    for variant, body in loops.items():
        blocks[f"{src}_loop_{variant}"] = body + [f"    j     {drain}", "    nop"]
    return blocks


def whole_file(src: str, spec: dict) -> dict:
    """One block written directly to the ABI (no slicing)."""
    return {spec["name"]: (HERE / spec["file"]).read_text().splitlines()}


SLICERS = {"split_entries": split_entries, "whole": whole_file}


def make_blocks(reg: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for src, spec in reg["sources"].items():
        for name, body in SLICERS[spec["slicer"]](src, spec).items():
            text = f"rsplib_blk_{name}:\n" + "\n".join(body) + "\n"
            (out / f"{name}.inc").write_text(text)


# ---- page composition (identical for both shells) -----------------------

def page_parts(reg: dict, units: list[str]):
    drivers, blocks = [], []
    for u in units:
        unit = reg["units"][u]
        if unit["driver"] not in drivers:
            drivers.append(unit["driver"])
        blocks += [b for b in unit["blocks"] if b not in blocks]
    return drivers, blocks


def stub_value(v):
    return str(v) if isinstance(v, int) else f"%lo(rsplib_blk_{v})"


def page_body(reg: dict, units: list[str]) -> str:
    drivers, blocks = page_parts(reg, units)
    s = []
    for u in units:
        unit = reg["units"][u]
        st = unit["stub"]
        label = reg["drivers"][unit["driver"]]["label"]
        s += [f"rsplib_stub_{u}:",
              f"    addiu v0, $0, {stub_value(st['v0'])}",
              f"    addiu a0, $0, {stub_value(st['a0'])}",
              f"    j     {label}",
              f"    addiu v1, $0, {stub_value(st['v1'])}"]

    def part(kind, name, include):
        s.extend([f"rsplib_b_{kind}_{name}:", f'#include "{include}"', f"rsplib_e_{kind}_{name}:"])

    for d in drivers:
        part("driver", d, reg["drivers"][d]["file"])
    for b in blocks:
        part("block", b, f"{b}.inc")
    return "\n".join(s) + "\n"


# ---- toolchain -----------------------------------------------------------

class Tools:
    def __init__(self, blocks_dir: Path):
        inst = Path(os.environ["N64_INST"])
        self.bin = inst / "bin"
        self.flags = ["-march=mips1", "-mabi=32", "-Wa,--fatal-warnings",
                      f"-I{inst}/mips64-elf/include", f"-I{HERE}/abi", f"-I{HERE}", f"-I{blocks_dir}"]

    def run(self, tool, *args, **kw):
        return subprocess.run([str(self.bin / f"mips64-elf-{tool}"), *map(str, args)],
                              check=True, text=True, capture_output=kw.get("capture", False))

    def asm(self, src: Path, obj: Path):
        self.run("gcc", *self.flags, "-c", src, "-o", obj)

    def sizes(self, obj: Path) -> dict:
        syms = {}
        for line in self.run("nm", obj, capture=True).stdout.splitlines():
            f = line.split()
            if len(f) == 3 and f[2].startswith(("rsplib_b_", "rsplib_e_")):
                syms[f[2]] = int(f[0], 16)
        return {name[len("rsplib_b_"):]: syms["rsplib_e_" + name[len("rsplib_b_"):]] - at
                for name, at in syms.items() if name.startswith("rsplib_b_")}


# ---- sequencer shell -----------------------------------------------------

def build_seq(reg, plans, units_order, tools: Tools, out: Path, catalog: dict):
    res = plans["resident_bytes"]
    window = 4096 - res
    seq = out / "seq"
    seq.mkdir(parents=True, exist_ok=True)
    resident_o = seq / "seq_resident.o"
    tools.asm(HERE / "shell/seq_resident.S", resident_o)
    header = ["/* Generated by rsplib.py. */", "#ifndef RSPLIB_PLANS_H", "#define RSPLIB_PLANS_H",
              "#include <stdint.h>", "enum {"]
    header += [f"    RSPLIB_{u.upper()}," for u in units_order]
    header += ["    RSPLIB_UNIT_COUNT", "};", '#include "rsplib_seq.h"']
    table = []
    for plan, pages in plans["plans"].items():
        d = seq / plan
        d.mkdir(exist_ok=True)
        objs, word0 = [], {}
        for i, units in enumerate(pages):
            src = d / f"page_{i}.S"
            src.write_text(f'#include <rsp.inc>\n#include "rsplib_abi.inc"\n'
                           f"#define RSPLIB_ARG(n) (SEQ_REC + 4 + 4*(n))($0)\n"
                           f"#define RSPLIB_WORK SEQ_WORK\n"
                           f"    .set noreorder\n"
                           f'    .section .page,"ax",@progbits\n'
                           f"    .globl rsplib_page_{i}\nrsplib_page_{i}:\n"
                           + page_body(reg, units) + "    .balign 8\n")
            obj = d / f"page_{i}.o"
            tools.asm(src, obj)
            objs.append(obj)
            for slot, u in enumerate(units):
                word0[u] = (i << 16) | (res + STUB_BYTES * slot)
            for name, size in tools.sizes(obj).items():
                kind, key = name.split("_", 1)
                catalog[kind + "s"][key] = size
        ld = d / "link.ld"
        overlay = "".join(f"        .page_{i} {{ KEEP(*page_{i}.o(.page)) }}\n" for i in range(len(pages)))
        asserts = "".join(f'    ASSERT(SIZEOF(.page_{i}) <= {window}, "page {i} exceeds the window")\n'
                          for i in range(len(pages)))
        ld.write_text('OUTPUT_FORMAT("elf32-bigmips")\nOUTPUT_ARCH(mips)\nENTRY(_start)\nSECTIONS\n{\n'
                      "    .resident 0xA4001000 : AT(0) { KEEP(*seq_resident.o(.resident)) }\n"
                      f'    ASSERT(SIZEOF(.resident) <= {res}, "resident overlaps the window")\n'
                      f"    OVERLAY 0x{0xA4001000 + res:08X} : NOCROSSREFS AT({res})\n    {{\n{overlay}    }}\n"
                      f"{asserts}"
                      "    /DISCARD/ : { *(.MIPS.abiflags) *(.reginfo) *(.pdr) *(.gnu.attributes) }\n}\n")
        elf = d / "payload.elf"
        tools.run("gcc", "-march=mips1", "-mabi=32", "-nostdlib", "-nostartfiles",
                  f"-Wl,-T{ld}", "-o", elf, resident_o, *objs)
        whole = [{"name": "resident", "offset": 0, "size": res}]
        layout = {"schema_version": 1, "imem_base": "0xA4001000", "abi_version": 1,
                  "resident": {"section": ".resident", "reserved_bytes": res},
                  "window": {"offset": res, "size": window},
                  "protected_ranges": whole, "executing_ranges": whole,
                  "pages": [{"id": i + 1, "section": f".page_{i}", "entry": f"rsplib_page_{i}"}
                            for i in range(len(pages))]}
        (d / "layout.json").write_text(json.dumps(layout, indent=1))
        subprocess.run(["go", "run", "./pack", "-elf", str(elf), "-plan", str(d / "layout.json"),
                        "-out", str(d / "packed")], check=True, cwd=HERE.parent / "rsp_imem_paging",
                       env={**os.environ, "GO111MODULE": "off"})
        manifest = json.loads((d / "packed/manifest.json").read_text())
        for kind, fname in (("resident", "resident.bin"), ("blob", "pages.bin"), ("desc", "descriptors.bin")):
            data = (d / "packed" / fname).read_bytes()
            header.append(f"static const uint8_t rsplib_{plan}_{kind}[{len(data)}] __attribute__((aligned(16))) = {{")
            header += ["    " + "".join(f"0x{b:02x}," for b in data[i:i + 16]) for i in range(0, len(data), 16)]
            header.append("};")
        words = ", ".join(f"0x{word0[u]:08x}u" if u in word0 else "0xffffffffu" for u in units_order)
        header.append(f"static const uint32_t rsplib_{plan}_word0[RSPLIB_UNIT_COUNT] = {{{words}}};")
        table.append(f'    {{"{plan}", rsplib_{plan}_resident, rsplib_{plan}_blob, rsplib_{plan}_desc, '
                     f"rsplib_{plan}_word0, sizeof rsplib_{plan}_resident, sizeof rsplib_{plan}_blob, {len(pages)}}},")
        catalog["resident_bytes"] = manifest["resident"]["bytes"]
        catalog["seq_plans"][plan] = {
            "window": window,
            "pages": [{"units": u, "bytes": m["bytes"], "sha256": m["sha256"][:16]}
                      for u, m in zip(pages, manifest["pages"])]}
    header += [f"#define RSPLIB_PLAN_COUNT {len(table)}",
               "static const rsplib_plan_t rsplib_plans[RSPLIB_PLAN_COUNT] = {", *table, "};", "#endif"]
    (seq / "rsplib_plans.h").write_text("\n".join(header) + "\n")


# ---- libdragon rspq shell ------------------------------------------------

def build_rspq(reg, plans, units_order, out: Path):
    names, rows, plan_names = [], [], []
    for plan, pages in plans["plans"].items():
        where = {}
        for i, units in enumerate(pages):
            name = f"rsp_rsplib_{plan}_{i}"
            cmds = "".join(f"    RSPQ_DefineCommand rsplib_stub_{u}, RSPLIB_CMD_BYTES\n" for u in units)
            (out / f"{name}.S").write_text(
                '#include <rsp_queue.inc>\n#include "rsplib_abi.inc"\n'
                "#define RSPLIB_ARG(n) CMD_ADDR(4*(n), RSPLIB_CMD_BYTES)\n"
                "#define RSPLIB_WORK %lo(RSPLIB_STATE)\n"
                f"    .data\n    RSPQ_BeginOverlayHeader\n{cmds}    RSPQ_EndOverlayHeader\n"
                "    RSPQ_BeginSavedState\n    .align 4\nRSPLIB_STATE: .ds.b RSPLIB_WORK_BYTES\n"
                "    RSPQ_EndSavedState\n    .text\n    .set noreorder\n" + page_body(reg, units))
            for cmd, u in enumerate(units):
                where[u] = (len(names), cmd)
            names.append(name)
        rows.append("    {" + ", ".join("{%d, %d}" % where.get(u, (-1, -1)) for u in units_order) + "},")
        plan_names.append(plan)
    h = ["/* Generated by rsplib.py.  Include once. */", "#include <libdragon.h>", '#include "seq/rsplib_plans.h"']
    h += [f"DEFINE_RSP_UCODE({n});" for n in names]
    h += [f"#define RSPLIB_OVL_COUNT {len(names)}", f"#define RSPLIB_RSPQ_PLAN_COUNT {len(plan_names)}",
          "static rsp_ucode_t *const rsplib_ovl[RSPLIB_OVL_COUNT] = {" + ", ".join("&" + n for n in names) + "};",
          "static const char *const rsplib_rspq_plan_name[] = {" + ", ".join(f'"{p}"' for p in plan_names) + "};",
          "/* [plan][unit] = {index into rsplib_ovl, command number} */",
          "static const int8_t rsplib_rspq_cmd[RSPLIB_RSPQ_PLAN_COUNT][RSPLIB_UNIT_COUNT][2] = {", *rows, "};"]
    (out / "rsplib_rspq.h").write_text("\n".join(h) + "\n")
    (out / "rspq_objs.mk").write_text("RSPLIB_OVL := " + " ".join(names) + "\n")


def build(out: Path):
    reg, plans = load("registry.json"), load("plans.json")
    units_order = list(reg["units"])
    out.mkdir(parents=True, exist_ok=True)
    blocks_dir = out / "blocks"
    make_blocks(reg, blocks_dir)
    catalog = {"stub_bytes": STUB_BYTES, "resident_bytes": 0, "drivers": {}, "blocks": {},
               "units": {u: {k: reg["units"][u][k] for k in ("driver", "blocks", "evidence")} for u in units_order},
               "seq_plans": {}}
    build_seq(reg, plans["seq"], units_order, Tools(blocks_dir), out, catalog)
    build_rspq(reg, plans["rspq"], units_order, out)
    (out / "catalog.json").write_text(json.dumps(catalog, indent=1) + "\n")
    print(f"resident {catalog['resident_bytes']} B; drivers {catalog['drivers']}; blocks {catalog['blocks']}")
    for plan, p in catalog["seq_plans"].items():
        print(f"  {plan:8s} " + "  ".join(f"[{'+'.join(u.split('_')[-1] for u in g['units'])}] {g['bytes']}" for g in p["pages"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    build(args.out.resolve())


if __name__ == "__main__":
    main()
