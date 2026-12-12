#!/usr/bin/env python3
"""Run stock and resident attention against a scalar oracle on live Ares RSP."""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import build_cdb3_console as build
from scripts.c2k_rsp_link_audit import audit, get_blobs
from scripts.c2k_rsp_resident import replace_once
from scripts.check_cdb3_ares import run_ares
from scripts.rebuild_c2k_rsp_resident import RECEIPT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("production", type=Path, help="baseline control")
    p.add_argument("candidate", type=Path, help="dual or paired candidate, same mode")
    p.add_argument("output", type=Path)
    p.add_argument("--ares", type=Path, default=Path.home() / "T64-build/ares.app/Contents/MacOS/ares")
    run = p.add_mutually_exclusive_group()
    run.add_argument("--build-only", action="store_true")
    run.add_argument("--verify-log", type=Path)
    a = p.parse_args()
    base, candidate, out = a.production.resolve(), a.candidate.resolve(), a.output.resolve()
    receipt = json.loads((candidate / RECEIPT).read_text())
    control = json.loads((base / RECEIPT).read_text())
    mode = control["rom_mode"]
    if mode not in ("sd", "emu") or mode != receipt["rom_mode"] or any(
        receipt[k] != control[k] for k in ("config_sha256", "manifest_sha256", "ctx")
    ):
        p.error("parents require the same mode and model")
    def arm(rec):
        return rec["speed_options"].get("rsp_residency", rec.get("rsp_residency", "baseline"))
    if arm(control) != "baseline" or arm(receipt) not in ("dual", "paired"):
        p.error("expected the resident dual or paired arm")
    source, work = out / "source", out / "build"
    if not a.verify_log:
        out.mkdir(parents=True)
        shutil.copytree(candidate / "source", source)
        (work / "obj/fsroot").mkdir(parents=True)
        (work / "obj/fsroot/probe.txt").write_text("C2K attention parity probe\n")
        cdir = source / build.b.CORE
        fixture = Path(__file__).resolve().parent.parent / "benchmarks/n64/rsp_imem_paging/c2k_rsp_attn_parity.c"
        shutil.copyfile(fixture, cdir / "main.c")
        make = cdir / "Makefile"
        token = "$(BUILD_DIR)/rsp_scaled_i4.o"
        make.write_text(replace_once(make.read_text(), token, token + " $(BUILD_DIR)/rsp_attention_kv.o"))
        build.build_rom(source, work, build.INST, receipt["config_sha256"], True, True,
                              extra_make=("DFS_FILES=probe.txt",), rsp_residency="attn-parity")
    rom = out / "c2k-cdb3-emu-20261210.z64"
    elf = rom.with_suffix(".elf")
    layout = audit(elf, rom)
    linked = get_blobs(elf)
    for parent, rec, ovl in ((base, control, "rsp_attention_kv"), (candidate, receipt, "rsp_scaled_i4")):
        image = parent / f"c2k-cdb3-{mode}-20261210.z64"
        if audit(image.with_suffix(".elf"), image)["rom_sha256"] != rec["rom_sha256"]:
            raise ValueError(f"unbound parent: {image}")
        if linked[ovl] != get_blobs(image.with_suffix(".elf"))[ovl]:
            raise ValueError(f"fixture kernel drift: {ovl}")
    if a.build_only:
        print(rom)
        return
    log = a.verify_log or out / "c2k-attention-parity-ares-20261210.log"
    if not a.verify_log:
        run_ares(rom, a.ares.resolve(), log, 180, wait_for_slot=True)
    rows = log.read_text().splitlines()
    if (rows.count("ROM_SHA256=" + layout["rom_sha256"]) != 1
            or rows.count("STATUS,heldout_x5_v6,passed") != 1
            or any(row.startswith(("ERROR,", "T64BENCH,CRASH")) for row in rows)):
        raise ValueError("invalid Ares completion or probe hash")
    if rows.count("T64BENCH,C2K_ATTN_PARITY,passed=36") != 1:
        raise ValueError("wrong number of successful test cases")
    build.write_json(out / "c2k-attention-parity-ares-20261210.json",
                     dict(evidence="EMU", case_count=36, exact_stock_and_candidate_linked_kernel_payloads=True,
                          exact_scalar_parity=True, control_sha256=control["rom_sha256"],
                          candidate_sha256=receipt["rom_sha256"], execution_log=str(log), rom_sha256=build.digest(rom)))
    print(log)


if __name__ == "__main__":
    main()
