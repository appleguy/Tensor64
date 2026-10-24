"""Read-only RSP ELF/Ares per-PC inner-loop profiler cross-check (not physical)."""
from __future__ import annotations
from collections import defaultdict
import csv
import json
from pathlib import Path
import struct

def text_words(path: Path) -> tuple[int, tuple[int, ...]]:
    b = path.read_bytes()
    if b[:6] != bytes.fromhex("7f454c460102"):
        raise ValueError("requires ELF32 big-endian (RSP)")
    shoff = struct.unpack_from(">I", b, 0x20)[0]
    shents, shn, namesidx = struct.unpack_from(">HHH", b, 0x2e)
    sections = [struct.unpack_from(">10I", b, shoff + shents * i) for i in range(shn)]
    ns = sections[namesidx]
    names = b[ns[4]: ns[4] + ns[5]]
    for sec in sections:
        name = names[sec[0]:].split(b"\0")[0]
        if name == b".text":
            off, size, addr = sec[4], sec[5], sec[3]
            if size % 4:
                raise ValueError("unaligned section")
            return addr & 0xfff, struct.unpack_from(">" + "I" * (size // 4), b, off)
    raise ValueError("missing .text")

def backwards(base: int, words: tuple[int, ...]) -> list[tuple[int, int, int]]:
    loops = []
    for i, ins in enumerate(words):
        opc = ins >> 26
        # BNE/BGTZ/BEQZ/BLEZ, MIPS I type, relative from branch+4.
        if opc not in (4, 5, 6, 7):
            continue
        disp = struct.unpack(">h", struct.pack(">H", ins & 65535))[0]
        dest = base + 4 * (i + 1 + disp)
        pc = base + i * 4
        if dest < pc and dest >= base:
            loops.append((pc, dest, ins))
    return loops

def profile(elf: Path, tsv: Path, backedge_pc: int) -> dict:
    base, words = text_words(elf)
    loops = {pc:(start,opcode) for pc,start,opcode in backwards(base,words)}
    if backedge_pc not in loops:
        raise ValueError(f"no branch at PC {backedge_pc:x}; backedges={list(hex(x) for x in loops)}")
    start, _ = loops[backedge_pc]
    i0 = (start-base)//4
    i1 = (backedge_pc-base)//4 + 2  # branch delay slot
    rows = {}
    with tsv.open() as f:
        for x in csv.DictReader(f, delimiter="\t"):
            k = (int(x["pc"],16), int(x["instruction"],16))
            if k in rows:
                raise ValueError(f"duplicate profile row: {k}")
            rows[k] = {v:int(x[v]) for v in ("count","clocks","stalls","dual")}
    items = [(base+4*i, words[i], rows.get((base+4*i, words[i])))
             for i in range(i0,i1)]
    branch = rows.get((backedge_pc, words[(backedge_pc-base)//4]))
    if not branch or not branch["count"]:
        raise ValueError("missing branch normalization count")
    count = branch["count"]
    hit = [r for _,_,r in items if r]
    totals = {field:sum(r[field] for r in hit) for field in ("count","clocks","stalls","dual")}
    # Profiler clocks are triple units, exactly as analyze_rsp_profile.py.
    cycles = totals["clocks"] // 3
    return {
        "label":"EMULATOR-Ares-per-PC",
        "backedge_pc":hex(backedge_pc), "target_pc":hex(start),
        "elf_instruction_words":i1-i0, "matched_profile_rows":len(hit),
        "branch_executions":count, "cycles_per_inner":cycles/count,
        "dual_per_inner":totals["dual"]/count,
        "stalls_per_inner":totals["stalls"]/count,
        "dual_issue_pct":100*totals["dual"]/cycles if cycles else 0,
        "stalls_pct":100*totals["stalls"]/cycles if cycles else 0,
        "total_clocks_div3":cycles,
        "normalization":"sum per-PC clocks/3 divided by branch count; pairs are counted on first PC",
        "scope_warning":"Per-PC key lacks IMEM image ID; same-PC/same-opcode collisions from other overlays possible",
    }

def main():
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--elf", type=Path, required=True)
    a.add_argument("--profile", type=Path, required=True)
    a.add_argument("--backedge-pc", type=lambda x:int(x,0), required=True)
    args=a.parse_args()
    print(json.dumps(profile(args.elf,args.profile,args.backedge_pc),indent=2))

if __name__ == "__main__":
    main()
