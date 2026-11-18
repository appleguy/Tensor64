#!/usr/bin/env python3
"""Build the held-out X5 v5 ROMs (G2 combo schedule + sd8_hold + 4-token steady-state mode) at FFN 1024 and 1344.

Build and host tests only: this script never opens the physical console, cart, USB, serial or SD card.
Start point: X5 v4 (scripts/build_heldout_x5_v4.py). FFN width is a parameter (base.MAT_SHAPE wg/wu (F,512),
wd (512,F); -DE_F_CFG), with host oracle extended to 4 steady-state positions per width."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np

import scripts.build_heldout_x5_pingpong_v3 as base
import scripts.build_w7_overlap_v1 as w7

CORE, N64 = base.CORE, base.N64
OWN = "benchmarks/n64/heldout_x5_v5/"
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r2")
SOURCE_REF = "8e73370"
OWN_FILES = ["x5v5_main.c", "x5v5_common.h", "x5v5_chain.h", "x5v5_ring_sched.h", "x5v5_trace.h", "x5v5_engram.h",
             "host_oracle.c", "Makefile", "test_x5v5_sched.c", "test_x5v5_engram.c", "host_engram_oracle.c"]
SCRIPT_FILES = ["scripts/build_heldout_x5_v5.py", "scripts/run_heldout_x5_v5_physical.py",
                "experiments/t64_quality/verify_heldout_x5_v5.py", "experiments/t64_quality/test_heldout_x5_v5.py"]
CASES = ["p5", "p5_sd8_deferred", "p5_sd8_hold",
         "p5_steady", "p5_sd8_deferred_steady", "p5_sd8_hold_steady"]
WIDTHS = {
    1024: {"dir": "f1024", "limit": 7_597_480, "cases": CASES},
    1344: {"dir": "f1344", "limit": 8_357_228, "cases": CASES},
}
SD_CASES = ["p5_sd8_deferred", "p5_sd8_hold", "p5_sd8_deferred_steady", "p5_sd8_hold_steady"]
STEADY_CASES = ["p5_steady", "p5_sd8_deferred_steady", "p5_sd8_hold_steady"]
STUB_CASES: list[str] = []
TRACE_MAIN_CAP, TRACE_ISR_CAP = 16384, 2048
ENGRAM_PROJ_CODES = 512 * 512 // 2
ENGRAM_PROJ_BYTES = ENGRAM_PROJ_CODES + 512 * 512 // 256
RUNTIME_STATE_ESTIMATE = 512_000


def set_ffn_width(f: int) -> None:
    """Retarget the shared v3 generators in place (they read base.MAT_SHAPE at call time)."""
    base.MAT_SHAPE["wg"] = (f, 512)
    base.MAT_SHAPE["wu"] = (f, 512)
    base.MAT_SHAPE["wd"] = (512, f)


def engram_proj_blob(seed: int) -> bytes:
    rng = np.random.default_rng(seed + 7)
    codes, scales = base.rand_mat(rng, 512, 512, 0.5 / np.sqrt(512))
    blob = codes + scales
    if len(codes) != ENGRAM_PROJ_CODES or len(blob) != ENGRAM_PROJ_BYTES:
        raise ValueError("engram projection layout changed")
    return blob


def add_stage_hook(header: str, core: str) -> tuple[str, str]:
    """Stage begin/end hook inside the SOL5 TICK macro."""
    old_decl = "extern const char *const e_stage_names[S_NSTAGE];"
    if header.count(old_decl) != 1:
        raise ValueError("pinned header stage-name declaration changed")
    header = header.replace(old_decl, old_decl + "\nextern void (*e_stage_hook)(unsigned stage, unsigned begin);")
    old_tick = ("#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; __VA_ARGS__; "
                "if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)")
    if core.count(old_tick) != 1:
        raise ValueError("pinned TICK macro changed")
    new_tick = ("void (*e_stage_hook)(unsigned stage, unsigned begin) = 0;\n"
                "#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; "
                "if (e_stage_hook) e_stage_hook(stage, 1); __VA_ARGS__; if (e_stage_hook) e_stage_hook(stage, 0); "
                "if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)")
    return header, core.replace(old_tick, new_tick)


def staged_source(source: Path) -> dict[str, str]:
    hashes = base.stage_sources(source, SOURCE_REF)
    core_h, core_c = source / CORE / "e2e_core.h", source / CORE / "e2e_core.c"
    header, core = w7.add_schedule_hooks(core_h.read_text(), core_c.read_text())
    header, core = add_stage_hook(header, core)
    core_h.write_text(header); core_c.write_text(core)
    hashes["x5v5_patched_e2e_core.h"] = w7.sha256(header.encode())
    hashes["x5v5_patched_e2e_core.c"] = w7.sha256(core.encode())
    for name in OWN_FILES:
        data = (ROOT / OWN / name).read_bytes()
        target = source / CORE / name
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
        hashes[OWN + name] = w7.sha256(data)
    geo = (ROOT / N64 / "sd_probe_geometry.h").read_bytes()
    (source / N64).mkdir(parents=True, exist_ok=True); (source / N64 / "sd_probe_geometry.h").write_bytes(geo)
    hashes[N64 + "sd_probe_geometry.h"] = w7.sha256(geo)
    (source / N64 / "common").mkdir(parents=True, exist_ok=True)
    for cname in ("t64_status.c", "t64_status.h"):
        cdata = (ROOT / N64 / "common" / cname).read_bytes()
        (source / N64 / "common" / cname).write_bytes(cdata)
        hashes[N64 + "common/" + cname] = w7.sha256(cdata)
    for name in ("hardware_telemetry.c", "hardware_telemetry.h", "sc64aux.c", "sc64aux.h", "crash_recovery.c", "crash_recovery.h"):
        live, staged = ROOT / N64 / name, source / N64 / name
        if not staged.exists() or staged.read_bytes() != live.read_bytes():
            raise ValueError(f"staged {name} differs from the current live source")
        hashes[f"staged_equal_live:{name}"] = w7.sha256(live.read_bytes())
    rev = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", N64 + "sc64aux.c"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", "f9f8d2a", rev], cwd=ROOT, check=True)
    hashes["sc64aux_source_revision"] = rev
    return hashes


def compile_oracle(source: Path, work: Path, f: int) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("host C compiler is unavailable")
    cdir = source / CORE
    out = work / f"host_oracle_f{f}"
    subprocess.run([cc, "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off", f"-DE_F_CFG={f}", "-DE_LOOPS_CFG=4",
                    "-I" + str(cdir), str(cdir / "host_oracle.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(out)],
                   check=True, cwd=ROOT)
    return out


def host_expected_4tok(exe: Path, weights: bytes, prompts: bytes, name: str, d: Path, f: int) -> list[dict[str, Any]]:
    wp, pp = d / f"{name}.bin", d / "prompts.bin"
    wp.write_bytes(weights); pp.write_bytes(prompts)
    cp = subprocess.run([str(exe), str(wp), str(pp)], check=True, capture_output=True, text=True)
    lines = [line.strip().split() for line in cp.stdout.strip().splitlines() if line.strip()]
    if len(lines) != 4:
        raise ValueError(f"host oracle returned {len(lines)} lines, expected 4: {cp.stdout!r}")
    res = []
    for line in lines:
        if len(line) != 2:
            raise ValueError(f"host oracle line malformed: {line!r}")
        res.append({"token_id": int(line[0]), "logits_crc32": line[1].lower()})
    # Assert existing v4 last-position values do not change:
    # F1024: 1441 5cd33d22; F1344: 3734 474aa5a4
    v4_expected = {1024: (1441, "5cd33d22"), 1344: (3734, "474aa5a4")}
    exp_tok, exp_crc = v4_expected[f]
    if res[3]["token_id"] != exp_tok or res[3]["logits_crc32"] != exp_crc:
        raise ValueError(f"host oracle F{f} position 127 changed: got {res[3]}, expected token {exp_tok} crc {exp_crc}")
    return res


def write_expected_header(path: Path, expected: dict[str, list[dict[str, Any]]], cases: list[str]) -> str:
    lines = ["#ifndef X5V5_EXPECTED_H", "#define X5V5_EXPECTED_H", "#include <stdbool.h>", "#include <stdint.h>",
             "#include <string.h>", "#define T64_X5V5_REPS 1",
             "static bool x5v5_expected(const char *name, unsigned rep, unsigned tok_idx, unsigned *id, uint32_t *crc) {",
             "    if (rep != 0) return false;"]
    for case in cases:
        toks = expected[case]
        lines.append(f"    if (strcmp(name, {json.dumps(case)}) == 0) {{")
        if len(toks) == 1:
            lines.append("        if (tok_idx != 0) return false;")
            lines.append(f"        *id = {toks[0]['token_id']}u; *crc = 0x{toks[0]['logits_crc32']}u; return true;")
        else:
            lines.append("        switch (tok_idx) {")
            for j, t in enumerate(toks):
                lines.append(f"            case {j}: *id = {t['token_id']}u; *crc = 0x{t['logits_crc32']}u; return true;")
            lines.append("            default: return false;")
            lines.append("        }")
        lines.append("    }")
    lines.extend(["    return false;", "}", "#endif"])
    data = "\n".join(lines) + "\n"
    path.write_text(data)
    return w7.sha256(data.encode())


def layer_geometry(assets: dict[str, bytes]) -> dict[str, Any]:
    layers = []
    for key in ("x5g3_core_a.bin", "x5g3_core_b.bin", "x5g3_core_c.bin"):
        layers.extend(struct.unpack_from(">II", assets[key], 16 + i * 8) for i in range(2))
    sizes = [length for _, length in layers]
    cpu_off = 0
    for name in base.ENTRY_MATS:
        rows, cols = base.MAT_SHAPE[name]
        cpu_off = base.align(cpu_off + rows * cols // 2)
        cpu_off = base.align(cpu_off + rows * cols // 256)
    slot_bytes = base.align(max(sizes))
    return {"layer_bytes": sizes, "layer_bytes_sum_per_token": sum(sizes), "slot_bytes": slot_bytes, "slots": 3,
            "ring_bytes": 3 * slot_bytes, "cpu_read_offset": cpu_off,
            "slot_rule": "load k -> slot k%3; slot reusable after load k-3's last pass (loop 1) ends"}


def build_width(out: Path, f: int, inputs: dict[str, Any], source_hashes: dict[str, str], prompts_src: Path,
                inst: Path, seed: int) -> dict[str, Any]:
    cfg = WIDTHS[f]; cases = cfg["cases"]
    out.mkdir(parents=True, exist_ok=False)
    source, work, oracle_dir = out / "source", out / "build", out / "oracle"
    source.mkdir(); work.mkdir(); oracle_dir.mkdir()
    fsroot = work / "obj/fsroot"; fsroot.mkdir(parents=True)
    assets = {"x5_resident.bin": inputs["x5_resident"], "x5g3_core_a.bin": inputs["x5_core_a"],
              "x5g3_core_b.bin": inputs["x5_core_b"], "x5g3_core_c.bin": inputs["x5_core_c"],
              "engram_proj.bin": engram_proj_blob(seed), "prompts.bin": inputs["prompts"]}
    for name, data in assets.items():
        (fsroot / name).write_bytes(data)
    hashes = dict(source_hashes)
    hashes.update(staged_source(source))
    cdir = source / CORE
    (cdir / "main.c").write_bytes((ROOT / OWN / "x5v5_main.c").read_bytes())
    hashes["selected_main"] = w7.sha256((cdir / "main.c").read_bytes())
    oracle = compile_oracle(source, work, f)
    tokens_4 = host_expected_4tok(oracle, inputs["x5_full"], inputs["prompts"], f"x5g3_f{f}", oracle_dir, f)
    expected = {}
    for case in cases:
        if case in STEADY_CASES:
            expected[case] = tokens_4
        else:
            expected[case] = [tokens_4[3]]
    hashes["generated_expected_header"] = write_expected_header(cdir / "x5v5_expected.h", expected, cases)
    for name, data in assets.items():
        hashes[f"asset:{name}"] = w7.sha256(data)
    hashes["source_prompts.json"] = w7.sha256(prompts_src.read_bytes())
    inst_s = str(inst)
    if not (Path(inst_s) / "bin/n64tool").is_file() or not (Path(inst_s) / "include/n64.mk").is_file():
        raise RuntimeError(f"native libdragon toolchain missing at {inst_s!r}")
    toolchain = {"prefix": inst_s,
                 "n64tool_sha256": w7.zhash(Path(inst_s) / "bin/n64tool"),
                 "mips64_elf_gcc_sha256": w7.zhash(Path(inst_s) / "bin/mips64-elf-gcc"),
                 "libdragon_archive_sha256": w7.zhash(Path(inst_s) / "mips64-elf/lib/libdragon.a"),
                 "n64_mk_sha256": w7.zhash(Path(inst_s) / "include/n64.mk")}
    env = dict(os.environ, N64_INST=inst_s)
    env["PATH"] = str(Path(inst_s) / "bin") + os.pathsep + env.get("PATH", "")
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    build_id = f"t64rom1:x5v5f{f}{fingerprint[:18]}"
    cmd = ["make", "-f", str(cdir / "Makefile"), "-j4", f"PROJECT_ROOT={source}", "BUILD_DIR=obj", f"ROM_BUILD_ID={build_id}",
           f"X5V5_F={f}", f"X5V5_RDRAM_LIMIT={cfg['limit']}", "all"]
    subprocess.run(cmd, cwd=work, env=env, check=True)
    rom_path, elf_path = work / "e2e_decoder_v1.z64", work / "obj/e2e_decoder_v1.elf"
    if not rom_path.is_file() or not elf_path.is_file():
        raise RuntimeError("native build did not produce a ROM and ELF")
    subprocess.run([sys.executable, str(ROOT / "benchmarks/n64/patch_telemetry_rom_header.py"), str(rom_path)], cwd=ROOT, check=True)
    image = bytearray(rom_path.read_bytes())
    image[:4] = bytes.fromhex("801f0705")
    rom_path.write_bytes(image)
    if len(image) >= base.SC64_CART_SIZE or image[0x3B:0x3E] != b"NZL" or build_id.encode() not in image:
        raise ValueError("ROM header, size, or build id check failed")
    final_rom, final_elf = out / f"x5v5_f{f}.z64", out / f"x5v5_f{f}.elf"
    shutil.copyfile(rom_path, final_rom); shutil.copyfile(elf_path, final_elf)
    alias = subprocess.run([sys.executable, str(ROOT / "scripts/check_icache_alias.py"), "--elf", str(final_elf),
                            "--pair", "attention:lrintf", "--nm", str(inst / "bin/mips64-elf-nm")],
                           cwd=ROOT, capture_output=True, text=True)
    (out / "icache_alias_check.txt").write_text(alias.stdout + alias.stderr)
    if alias.returncode:
        raise RuntimeError("I-cache alias check failed:\n" + alias.stdout + alias.stderr)
    audit = subprocess.run([sys.executable, str(ROOT / "scripts/audit_icache_hotset.py"), "--elf", str(final_elf),
                            "--toolchain-prefix", str(inst / "bin/mips64-elf-")], cwd=ROOT, capture_output=True, text=True)
    (out / "icache_hotset_audit.txt").write_text(audit.stdout + audit.stderr)
    if audit.returncode:
        raise RuntimeError("I-cache hot-set audit failed:\n" + audit.stdout + audit.stderr)
    layout = w7.find_asset_layout(bytes(image), assets)
    geometry = layer_geometry(assets)
    trace_bytes = (TRACE_MAIN_CAP + TRACE_ISR_CAP) * 8
    static_state = 2 * 8 * 512 + 512 * 4 + 512 * 4 + 2 * 1344 * 2
    estimate = (len(assets["x5_resident.bin"]) + geometry["ring_bytes"] + ENGRAM_PROJ_BYTES + trace_bytes + static_state
                + RUNTIME_STATE_ESTIMATE)
    if estimate >= cfg["limit"]:
        raise ValueError(f"F{f} conservative live-asset/state estimate {estimate} exceeds RDRAM limit {cfg['limit']}")
    plan = {}
    for case in cases:
        plan[case] = {"transfers": 6 * len(inputs["prompt_ids"]),
                      "pi_bytes": geometry["layer_bytes_sum_per_token"] * len(inputs["prompt_ids"]), "max_dma_in_flight": 1}
    manifest = {
        "schema": "tensor64-x5v5-build-v1", "ffn": f, "rom_name": f"x5v5_f{f}", "rom_build_id": build_id,
        "rom_bytes": len(image), "rom_sha256": None, "elf_sha256": w7.zhash(final_elf), "source_ref": SOURCE_REF,
        "source_hashes": hashes, "seed": seed, "toolchain": toolchain, "expected": expected, "case_ids": cases,
        "sd_cases": [c for c in cases if c in SD_CASES], "steady_cases": [c for c in cases if c in STEADY_CASES],
        "stub_cases": [c for c in cases if c in STUB_CASES],
        "trace_cases": list(cases), "notrace_case": None,
        "trace": {"event_bytes": 8, "main_cap": TRACE_MAIN_CAP, "isr_cap": TRACE_ISR_CAP,
                  "transport": "USB debugf X5TR lines (hex, 16 events/line); SRAM telemetry carries counts and CRC32 of the 8-byte BE records"},
        "engram": {"lookups": 8, "orders": [2, 3], "heads": 4, "sector_bytes": 512, "entry_bytes": 128, "row": "32B INT4 + BE FP16 scale",
                   "start_lba": 8192, "last_lba": 524288, "proj_asset": "engram_proj.bin", "proj_sha256": w7.sha256(assets["engram_proj.bin"])},
        "repetitions_per_case": 1, "context_tokens": 128, "plan": plan,
        "geometry": geometry, "rdram_limit_bytes": cfg["limit"],
        "rdram_estimate_kind": "conservative input-asset bytes + engram projection + trace buffers + 512000 B state allowance; physical high-water is emitted by the ROM",
        "rdram_estimated_bytes": estimate, "asset_layout": layout, "estimated_session_seconds": 0,
        "sram_payload_budget_bytes": 31_900,
        "build_command": cmd, "build_flags": ["-O2", "-fno-fast-math", "-ffp-contract=off", "N64_ROM_ELFCOMPRESS=0",
                                              f"-DE_F_CFG={f}", "-DE_LOOPS_CFG=4", f"-DX5V5_RDRAM_LIMIT={cfg['limit']}"],
        "physical_upload_performed": False, "physical_measurement_taken": False,
        "alias_check": "scripts/check_icache_alias.py --pair attention:lrintf (icache_alias_check.txt)",
        "hotset_audit": "scripts/audit_icache_hotset.py (icache_hotset_audit.txt)",
    }
    manifest["estimated_session_seconds"] = 60 + 100 * len(cases) + 60
    (out / "expected.json").write_text(json.dumps({"schema": "tensor64-x5v5-expected-v1", "ffn": f, "cases": expected,
                                                    "prompt_ids": inputs["prompt_ids"]}, indent=2, sort_keys=True) + "\n")
    manifest["expected_sha256"] = w7.sha256((out / "expected.json").read_bytes())
    manifest["rom_sha256"] = w7.zhash(final_rom)
    manifest["rom_file"], manifest["elf_file"] = final_rom.name, final_elf.name
    manifest["build_inputs_sha256"] = w7.sha256(json.dumps(hashes, sort_keys=True).encode())
    w7.json_write(out / "manifest.json", manifest)
    shutil.copyfile(prompts_src, out / "source_prompts.json")
    (out / "engram_proj.bin").write_bytes(assets["engram_proj.bin"])
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--widths", type=int, nargs="+", choices=sorted(WIDTHS), default=sorted(WIDTHS))
    ap.add_argument("--prompts", type=Path, default=base.PRIVATE / "e2e_L30_v1/prompts_v1.json")
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--n64-inst", type=Path, default=Path("/Users/tech/.local/share/n64-toolchain"))
    ap.add_argument("--allow-dirty", action="store_true", help="skip the committed-sources check (host experiments only)")
    a = ap.parse_args()
    if not a.allow_dirty:
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", OWN] + SCRIPT_FILES, cwd=ROOT, text=True).strip()
        if dirty:
            raise RuntimeError("refusing to build from dirty or untracked X5 v5 sources; commit them first:\n" + dirty)
    if not a.prompts.is_file():
        raise FileNotFoundError(f"prompt input missing: {a.prompts}")
    root = a.output_root.expanduser()
    for f in a.widths:
        if (root / WIDTHS[f]["dir"]).exists():
            raise ValueError(f"output exists; refusing to overwrite: {root / WIDTHS[f]['dir']}")
    root.mkdir(parents=True, exist_ok=True)
    builder_hashes = {"builder_script": w7.sha256(Path(__file__).read_bytes())}
    for rel in SCRIPT_FILES[1:]:
        builder_hashes[rel] = w7.sha256((ROOT / rel).read_bytes()) if (ROOT / rel).exists() else "absent"
    results = {}
    for f in a.widths:
        set_ffn_width(f)
        inputs = base.generate_inputs(a.seed, a.prompts)
        results[f"f{f}"] = build_width(root / WIDTHS[f]["dir"], f, inputs, dict(builder_hashes), a.prompts, a.n64_inst, a.seed)
    summary = {k: {"rom_sha256": v["rom_sha256"], "rom_build_id": v["rom_build_id"], "rom_bytes": v["rom_bytes"],
                   "rdram_estimated_bytes": v["rdram_estimated_bytes"], "cases": v["case_ids"]} for k, v in results.items()}
    w7.json_write(root / "build_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
