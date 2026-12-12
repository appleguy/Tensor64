#!/usr/bin/env python3
"""Measure C2K rspq miss vs hit costs in Ares with exact linked payloads."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import build_cdb3_console as build
from scripts.c2k_rsp_link_audit import OVERLAYS, audit, get_blobs
from scripts.c2k_rsp_resident import replace_once
from scripts.check_cdb3_ares import run_ares
from scripts.rebuild_c2k_rsp_resident import RECEIPT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ares", type=Path, default=Path.home() / "T64-build/ares.app/Contents/MacOS/ares")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--run-only", action="store_true")
    p.add_argument("--verify-log", type=Path, help="verify an existing execution log against the linked probe")
    args = p.parse_args()
    base, out = args.baseline.resolve(), args.out.resolve()
    receipt = json.loads((base / RECEIPT).read_text())
    linked = base / f"c2k-cdb3-{receipt['rom_mode']}-20261210.elf"
    base_rom = Path(receipt["rom"])
    if build.digest(base_rom) != receipt["rom_sha256"]:
        raise ValueError("baseline ROM changed")
    control = audit(linked, base_rom)
    num = {ovl: len(control["blobs"][ovl]["commands"]) for ovl in OVERLAYS}
    elf = out / "c2k-cdb3-emu-20261210.elf"
    rom = out / "c2k-cdb3-emu-20261210.z64"
    if not args.run_only and not args.verify_log:
        work, source = out / "build", out / "source"
        out.mkdir(parents=True)
        shutil.copytree(base / "source", source)
        (work / "obj/fsroot").mkdir(parents=True)
        (work / "obj/fsroot/probe.txt").write_text("C2K rspq swap probe\n")
        cdir = source / build.b.CORE
        fixture = Path(__file__).resolve().parent.parent / "benchmarks/n64/rsp_imem_paging/c2k_rsp_swap_probe.c"
        ids = ", ".join(str(num[ovl]) for ovl in OVERLAYS)
        (cdir / "main.c").write_text(replace_once(fixture.read_text(), "noop[2] = {2, 2}",
                                                  "noop[2] = {" + ids + "}"))
        for ovl in OVERLAYS:
            src = cdir / (ovl + ".S")
            text, n = re.subn(r"(?m)^RSPQ_EndOverlayHeader$", " RSPQ_DefineCommand JrRa,16\nRSPQ_EndOverlayHeader",
                              src.read_text())
            if n != 1:
                raise ValueError(f"descriptor anchor drift: {src}")
            src.write_text(text)
        build.build_rom(source, work, build.INST, receipt["config_sha256"], True, True,
                        extra_make=("DFS_FILES=probe.txt",), rsp_residency="swap-probe")
    old, new = get_blobs(linked), get_blobs(elf)
    if old["rsp_queue"] != new["rsp_queue"]:
        raise ValueError("probe changed the base queue")
    for ovl in OVERLAYS:
        offs = len(old["rsp_queue"][1]) + 16 + 2*num[ovl]
        at, ad = old[ovl]
        bt, bd = new[ovl]
        changes = [i for i, (a, b) in enumerate(zip(ad, bd, strict=True)) if a != b]
        if at != bt or changes != [offs, offs+1] or bd[offs+2:offs+4] != b"\0\0":
            raise ValueError(f"{ovl}: probe changed more than the exact two metadata bytes ({changes})")
    layout = audit(elf, rom)
    build.write_json(out / "c2k-swap-probe-linked-layout-20261210.json", layout)
    if args.build_only:
        return
    log = out / "c2k-swap-probe-ares-20261210.log"
    if args.verify_log:
        log = args.verify_log
    else:
        run_ares(rom, args.ares.resolve(), log, 180, wait_for_slot=True)
    text = log.read_text()
    if (f"ROM_SHA256={layout['rom_sha256']}" not in text.splitlines()
            or "STATUS,heldout_x5_v6,passed" not in text.splitlines()
            or "\nERROR," in text):
        raise ValueError("unbound or failed swap probe")
    samples = defaultdict(dict)
    for s, k, t in re.findall(r"(?m)^T64BENCH,C2K_SWAP,(\d+),(\d+),(\d+)$", text):
        samples[int(s)][int(k)] = int(t)
    if set(samples) != set(range(64)) or any(set(v) != set(range(4)) for v in samples.values()):
        raise ValueError("missing or ambiguous Ares samples")
    per_kind = {k: [samples[s][k] for s in range(64)] for k in range(4)}
    def stats(xs):
        q1, _, q3 = statistics.quantiles(xs, method="inclusive")
        return dict(median=statistics.median(xs), p25=q1, p75=q3, min=min(xs), max=max(xs))
    def diff(miss, hit):
        return stats([(a-b) for a, b in zip(per_kind[miss], per_kind[hit], strict=True)])
    delta = dict(gemv_to_attention=diff(1, 3), attention_to_gemv=diff(2, 0))
    build.write_json(out / "c2k-swap-probe-ares-20261210.json",
                     dict(evidence="EMU", exact_parent_overlay_payloads=True, samples_per_kind=64,
                          parent_rom_sha256=receipt["rom_sha256"],
                          ares_sha256=next(ln.split("=", 1)[1] for ln in text.splitlines()
                                           if ln.startswith("ARES_SHA256=")),
                          execution_log=str(log),
                          pairs_cp0_ticks={k: stats(v) for k, v in zip(("AA","AB","BA","BB"), per_kind.values())},
                          miss_minus_same_destination_hit_cp0_ticks=delta,
                          miss_minus_same_destination_hit_rsp_cycles={
                              k: {metric: value * 4/3 for metric, value in s.items()}
                              for k, s in delta.items()},
                          rom_sha256=layout["rom_sha256"]))
    print(log)


if __name__ == "__main__":
    main()
