#!/usr/bin/env python3
"""Build W7 ROM A/B and host oracles. This script never opens the physical console or cart."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import scripts.build_heldout_x5_pingpong_v3 as base

CORE = base.CORE
N64 = base.N64
OWN = "benchmarks/n64/w7_overlap_v1/"
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/w7_overlap_v1")
RDRAM_LIMIT = 7_597_480
ROM_NAMES = {"a": "w7_overlap_a", "b": "w7_overlap_b"}
CASES_A = ["ctrl_resident", "p1_head_pipe", "p2_ffn_chunk", "p3_cpu_share", "p6_head_ffn", "p3_cpu_rows32"]
CASES_B = ["x5g3_ring_cr", "p5_ring_irq"]
PLAN_A = {
    "ctrl_resident": {"gemv_cmds": 66, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 91},
    "p1_head_pipe": {"gemv_cmds": 66, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 259},
    "p2_ffn_chunk": {"gemv_cmds": 138, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 115},
    "p3_cpu_share": {"gemv_cmds": 90, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 115, "cpu_rows": 1344},
    "p6_head_ffn": {"gemv_cmds": 138, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 283},
    "p3_cpu_rows32": {"gemv_cmds": 66, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 91, "cpu_rows": 2112},
}
CPU_ROWS = {
    "p3_cpu_share": {"wq": 192, "wk": 0, "wv": 0, "wo": 192, "wg": 384, "wu": 384, "wd": 192,
                      "macs_per_token": 786_432, "target_exact_1_32_macs": 798_720},
    "p3_cpu_rows32": {"wq": 384, "wk": 96, "wv": 96, "wo": 384, "wg": 384, "wu": 384, "wd": 384,
                       "macs_per_token": 1_277_952, "target": "32 CPU rows for every body GEMV invocation"},
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def zhash(path: Path) -> str:
    try:
        cp = subprocess.run(["zhash", str(path)], check=True, capture_output=True, text=True)
        return cp.stdout.split()[0]
    except Exception:
        return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def repack_chunks(sections: dict[str, bytes], rows: int, cols: int, chunk_rows: int) -> tuple[bytes, bytes]:
    from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles, unpack_tiles
    original_codes, original_scales = unpack_tiles(sections["codes"], sections["scales"], rows, cols)
    code_parts, scale_parts = [], []
    for start in range(0, rows, chunk_rows):
        end = start + chunk_rows
        cb, sb = pack_tiles(original_codes[start:end], original_scales[start // 8:end // 8])
        check_codes, check_scales = unpack_tiles(cb, sb, chunk_rows, cols)
        if not (check_codes == original_codes[start:end]).all() or not (check_scales == original_scales[start // 8:end // 8]).all():
            raise ValueError(f"chunk repack changed logical values rows={start}:{end}")
        code_parts.append(cb); scale_parts.append(sb)
    return b"".join(code_parts), b"".join(scale_parts)


def p2_blob(control_sections: dict[str, bytes]) -> bytes:
    sections = dict(control_sections)
    for layer in range(3):
        for name in ("wg", "wu"):
            rows, cols = base.MAT_SHAPE[name]
            key = f"L{layer}.{name}"
            code, scale = repack_chunks({"codes": sections[key + ".codes"], "scales": sections[key + ".scales"]}, rows, cols, 256)
            sections[key + ".codes"], sections[key + ".scales"] = code, scale
    return base.make_t64_blob(sections, 3)


def p3_blob(control_sections: dict[str, bytes]) -> bytes:
    from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles, unpack_tiles
    sections = dict(control_sections)
    for layer in range(3):
        for name, (rows, cols) in base.MAT_SHAPE.items():
            key = f"L{layer}.{name}"
            logical, scales = unpack_tiles(sections[key + ".codes"], sections[key + ".scales"], rows, cols)
            split = rows - 32
            head_c, head_s = pack_tiles(logical[:split], scales[:split // 8])
            tail_c, tail_s = pack_tiles(logical[split:], scales[split // 8:])
            hc, hs = unpack_tiles(head_c, head_s, split, cols)
            tc, ts = unpack_tiles(tail_c, tail_s, 32, cols)
            if not (hc == logical[:split]).all() or not (hs == scales[:split // 8]).all():
                raise ValueError(f"P3 RSP block mismatch: {key}")
            if not (tc == logical[split:]).all() or not (ts == scales[split // 8:]).all():
                raise ValueError(f"P3 32-row block mismatch: {key}")
            sections[key + ".codes"] = head_c + tail_c
            sections[key + ".scales"] = head_s + tail_s
    return base.make_t64_blob(sections, 3)


def add_schedule_hooks(header: str, core: str) -> tuple[str, str]:
    old_backend = "    bool (*token_end)(void *ctx, e_model *model);\n} e_backend;"
    new_backend = ("    bool (*token_end)(void *ctx, e_model *model);\n"
                   "    bool (*attention_core)(void *ctx, void *state, unsigned layer);\n"
                   "    bool (*ffn_gate_up)(void *ctx, const void *model, void *state, unsigned layer);\n} e_backend;")
    if header.count(old_backend) != 1:
        raise ValueError("could not add W7 backend hook fields exactly once")
    header = header.replace(old_backend, new_backend)

    # W7's attention dispatcher grows when the optional overlap callback is added. Keep its entry
    # away from the libm lrintf I-cache index range; the ELF alias check below enforces the result.
    attention_marker = "static bool attention(e_state *s, const e_backend *be, unsigned l) {"
    if core.count(attention_marker) != 1:
        raise ValueError("could not align the pinned attention function exactly once")
    core = core.replace(attention_marker,
                        "static bool __attribute__((aligned(4096))) attention(e_state *s, const e_backend *be, unsigned l) {")

    start_marker = "    TICK(s, S_AKEY, ok = be->key_dots(be->ctx ? be->ctx : s, l, s->qcodes, s->kdots));"
    end_marker = "    TICK(s, S_AFIN,"
    if core.count(start_marker) != 1 or core.count(end_marker) != 1:
        raise ValueError("pinned attention body changed before W7 hook patch")
    start = core.index(start_marker); end = core.index(end_marker, start)
    original = core[start:end]
    replacement = ("    if (be->attention_core) {\n"
                   "        ok = be->attention_core(be->ctx, s, l);\n"
                   "        if (!ok) return false;\n"
                   "    } else {\n" + original + "    }\n")
    core = core[:start] + replacement + core[end:]

    old_ffn = ("            if (!gemv_with_quant(s, be, &W[M_WG], &s->quant, s->gate) || !gemv_with_quant(s, be, &W[M_WU], &s->quant, s->up)) return -1;\n"
               "            TICK(s, S_ACT, {\n"
               "                t64_swiglu(s->gate, s->up, E_F, s->ff);\n"
               "            });")
    new_ffn = ("            if (be->ffn_gate_up) {\n"
               "                if (!be->ffn_gate_up(be->ctx, m, s, layer)) return -1;\n"
               "            } else {\n" + old_ffn + "\n            }")
    if core.count(old_ffn) != 1:
        raise ValueError("pinned FFN gate/up block changed before W7 hook patch")
    core = core.replace(old_ffn, new_ffn)
    return header, core


def staged_source(source: Path, ref: str) -> dict[str, str]:
    hashes = base.stage_sources(source, ref)
    core_h = source / CORE / "e2e_core.h"
    core_c = source / CORE / "e2e_core.c"
    header, core = add_schedule_hooks(core_h.read_text(), core_c.read_text())
    core_h.write_text(header); core_c.write_text(core)
    hashes["w7_patched_e2e_core.h"] = sha256(header.encode())
    hashes["w7_patched_e2e_core.c"] = sha256(core.encode())
    own_files = ["w7a_main.c", "w7b_main.c", "w7_common.h", "w7_pipe.h", "w7_ring_sched.h", "w7_chain.h",
                 "host_oracle.c", "host_pipe_check.c", "Makefile"]
    for name in own_files:
        data = (ROOT / OWN / name).read_bytes()
        target = source / CORE / name
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
        hashes[OWN + name] = sha256(data)
    for name in ("hardware_telemetry.c", "hardware_telemetry.h", "sc64aux.c", "sc64aux.h", "crash_recovery.c", "crash_recovery.h"):
        live = ROOT / N64 / name
        staged = source / N64 / name
        if not staged.exists() or staged.read_bytes() != live.read_bytes():
            raise ValueError(f"staged {name} differs from the current live source")
        hashes[f"staged_equal_live:{name}"] = sha256(live.read_bytes())
    rev = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", N64 + "sc64aux.c"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", "f9f8d2a", rev], cwd=ROOT, check=True)
    hashes["sc64aux_source_revision"] = rev
    return hashes


def compile_host(source: Path, work: Path) -> tuple[Path, Path]:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("host C compiler is unavailable")
    cdir = source / CORE
    common = [cc, "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off", "-I" + str(cdir)]
    oracle = work / "host_oracle"
    pipe = work / "host_pipe_check"
    subprocess.run(common + [str(cdir / "host_oracle.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(oracle)], check=True, cwd=ROOT)
    subprocess.run(common + [str(cdir / "host_pipe_check.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(pipe)], check=True, cwd=ROOT)
    return oracle, pipe


def host_expected(exe: Path, weights: bytes, prompts: bytes, name: str, d: Path) -> dict[str, Any]:
    wp, pp = d / f"{name}.bin", d / "prompts.bin"
    wp.write_bytes(weights); pp.write_bytes(prompts)
    cp = subprocess.run([str(exe), str(wp), str(pp)], check=True, capture_output=True, text=True)
    parts = cp.stdout.strip().split()
    if len(parts) != 2:
        raise ValueError(f"host oracle returned malformed result: {cp.stdout!r}")
    return {"token_id": int(parts[0]), "logits_crc32": parts[1].lower()}


def run_pipe_checks(exe: Path, weights: dict[str, bytes], prompts: bytes, expected: dict[str, Any], work: Path) -> list[str]:
    names = {"control": "weights.bin", "p1": "weights.bin", "p2": "weights_p2.bin", "p3": "weights_p3.bin",
             "p6": "weights_p2.bin", "p3_cpu_rows32": "weights_p3.bin"}
    log = []
    for case, file_name in names.items():
        path = work / "obj/fsroot" / file_name
        exp = expected["control"]
        started = time.monotonic()
        cp = subprocess.run([str(exe), case, str(path), str(work / "obj/fsroot/prompts.bin"), "128",
                             str(exp["token_id"]), exp["logits_crc32"]], check=True, capture_output=True, text=True)
        log.append(f"{cp.stdout.strip()} elapsed_s={time.monotonic()-started:.3f}")
    return log


def write_expected_header(path: Path, prefix: str, expected: dict[str, Any], cases: list[str]) -> str:
    lines = [f"#ifndef {prefix}_EXPECTED_H", f"#define {prefix}_EXPECTED_H", "#include <stdbool.h>",
             "#include <stdint.h>", "#include <string.h>", "#define T64_W7_REPS 1",
             "static bool w7_expected(const char *name, unsigned rep, unsigned *id, uint32_t *crc) {",
             "    if (rep != 0) return false;"]
    for case in cases:
        value = expected[case]
        lines.append(f"    if (strcmp(name, {json.dumps(case)}) == 0) {{ *id = {value['token_id']}u; *crc = 0x{value['logits_crc32']}u; return true; }}")
    lines.extend(["    return false;", "}", "#endif"])
    data = "\n".join(lines) + "\n"
    path.write_text(data)
    return sha256(data.encode())


def find_asset_layout(rom: bytes, assets: dict[str, bytes]) -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    for name, data in assets.items():
        if len(data) < 256:
            raise ValueError(f"asset is too short for unique full-content check: {name}")
        # W7's control/P2/P3 blobs share long embedding prefixes. Locate each uncompressed DFS asset by full content.
        offset = rom.find(data)
        if offset < 0 or rom.find(data, offset + 1) >= 0:
            raise ValueError(f"asset not uniquely located in ROM by full content: {name}")
        found[name] = {"rom_offset": offset, "bytes": len(data)}
    return found


def create_build(out: Path, rom: str, inputs: dict[str, Any], source_hashes: dict[str, str],
                 expected_all: dict[str, Any], prompts_src: Path, reps: int, inst: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=False)
    source, work, oracle_dir = out / "source", out / "build", out / "oracle"
    source.mkdir(); work.mkdir(); oracle_dir.mkdir()
    fsroot = work / "obj/fsroot"; fsroot.mkdir(parents=True)
    if rom == "a":
        assets = {"weights.bin": inputs["control"], "weights_p2.bin": inputs["weights_p2"],
                  "weights_p3.bin": inputs["weights_p3"], "prompts.bin": inputs["prompts"]}
        cases, main_name, header_name = CASES_A, "w7a_main.c", "w7a_expected.h"
        expected = {case: expected_all["control"] for case in cases}
        plan = PLAN_A
        p3_rows = CPU_ROWS
    else:
        assets = {"x5_resident.bin": inputs["x5_resident"], "x5g3_core_a.bin": inputs["x5_core_a"],
                  "x5g3_core_b.bin": inputs["x5_core_b"], "x5g3_core_c.bin": inputs["x5_core_c"],
                  "prompts.bin": inputs["prompts"]}
        cases, main_name, header_name = CASES_B, "w7b_main.c", "w7b_expected.h"
        expected = {"x5g3_ring_cr": expected_all["x5g3"], "p5_ring_irq": expected_all["x5g3"]}
        layer_sizes = [struct.unpack_from(">II", assets[key], 16 + i * 8)[1]
                       for key in ("x5g3_core_a.bin", "x5g3_core_b.bin", "x5g3_core_c.bin") for i in range(2)]
        plan = {case: {"transfers": 6 * len(inputs["prompt_ids"]), "pi_bytes": sum(layer_sizes) * len(inputs["prompt_ids"]),
                       "max_dma_in_flight": 1} for case in cases}
        p3_rows = {}
    for name, data in assets.items():
        (fsroot / name).write_bytes(data)
    source_hashes.update(staged_source(source, "8e73370"))
    cdir = source / CORE
    (cdir / "main.c").write_bytes((ROOT / OWN / main_name).read_bytes())
    source_hashes["selected_main"] = sha256((cdir / "main.c").read_bytes())
    exp_hash = write_expected_header(cdir / header_name, "W7", expected, cases)
    source_hashes["generated_expected_header"] = exp_hash
    for name, data in assets.items():
        source_hashes[f"asset:{name}"] = sha256(data)
    source_hashes["source_prompts.json"] = sha256(prompts_src.read_bytes())
    (cdir / "Makefile").write_bytes((ROOT / OWN / "Makefile").read_bytes())
    makefile = cdir / "Makefile"

    # Host arithmetic checks cover the complete prompt before either ROM is compiled.
    oracle, pipe = compile_host(source, work)
    oracle_expected = host_expected(oracle, inputs["control"], inputs["prompts"], "control", oracle_dir)
    if oracle_expected != expected_all["control"]:
        raise ValueError("control host oracle changed between input generation and ROM build")
    pipe_weights = {"weights.bin": inputs["control"], "weights_p2.bin": inputs["weights_p2"],
                    "weights_p3.bin": inputs["weights_p3"]}
    pipe_results = []
    if rom == "a":
        pipe_results = run_pipe_checks(pipe, pipe_weights, inputs["prompts"], expected_all, work)

    inst_s = str(inst)  # Preserve the owner toolchain path, including spaces.
    if not (Path(inst_s) / "bin/n64tool").is_file() or not (Path(inst_s) / "include/n64.mk").is_file():
        raise RuntimeError(f"native libdragon toolchain missing at {inst_s!r}")
    toolchain = {
        "prefix": inst_s,
        "n64tool_sha256": zhash(Path(inst_s) / "bin/n64tool"),
        "mips64_elf_gcc_sha256": zhash(Path(inst_s) / "bin/mips64-elf-gcc"),
        "libdragon_archive_sha256": zhash(Path(inst_s) / "mips64-elf/lib/libdragon.a"),
        "n64_mk_sha256": zhash(Path(inst_s) / "include/n64.mk"),
    }
    env = dict(os.environ, N64_INST=inst_s)
    env["PATH"] = str(Path(inst_s) / "bin") + os.pathsep + env.get("PATH", "")
    source_fingerprint = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    build_id = "t64rom1:w7" + rom + source_fingerprint[:20]
    subprocess.run(["make", "-f", str(makefile), "-j4", f"PROJECT_ROOT={source}", f"BUILD_DIR=obj",
                    f"ROM_BUILD_ID={build_id}", f"W7_ROM={rom}", "all"], cwd=work, env=env, check=True)
    rom_path = work / "e2e_decoder_v1.z64"
    elf_path = work / "obj/e2e_decoder_v1.elf"
    if not rom_path.is_file() or not elf_path.is_file():
        raise RuntimeError(f"native {rom.upper()} build did not produce a ROM and ELF")
    subprocess.run([sys.executable, str(ROOT / "benchmarks/n64/patch_telemetry_rom_header.py"), str(rom_path)], cwd=ROOT, check=True)
    image = bytearray(rom_path.read_bytes())
    image[:4] = bytes.fromhex("801f0705")
    rom_path.write_bytes(image)
    if len(image) >= base.SC64_CART_SIZE or image[0x3B:0x3E] != b"NZL" or build_id.encode() not in image:
        raise ValueError(f"ROM {rom.upper()} header, size, or build id check failed")
    final_rom = out / f"w7_overlap_{rom}.z64"
    final_elf = out / f"w7_overlap_{rom}.elf"
    shutil.copyfile(rom_path, final_rom); shutil.copyfile(elf_path, final_elf)
    alias = subprocess.run([sys.executable, str(ROOT / "scripts/check_icache_alias.py"), "--elf", str(final_elf),
                            "--pair", "attention:lrintf", "--nm", str(inst / "bin/mips64-elf-nm")],
                           cwd=ROOT, capture_output=True, text=True)
    (out / "icache_alias_check.txt").write_text(alias.stdout + alias.stderr)
    if alias.returncode:
        raise RuntimeError("I-cache alias check failed:\n" + alias.stdout + alias.stderr)
    audit = subprocess.run([sys.executable, str(ROOT / "scripts/audit_icache_hotset.py"), "--elf", str(final_elf),
                            "--toolchain-prefix", str(inst / "bin/mips64-elf-")],
                           cwd=ROOT, capture_output=True, text=True)
    (out / "icache_hotset_audit.txt").write_text(audit.stdout + audit.stderr)
    if audit.returncode:
        raise RuntimeError("I-cache hot-set audit failed:\n" + audit.stdout + audit.stderr)
    layout = find_asset_layout(bytes(image), assets)
    if rom == "a":
        estimate_bytes = max(len(assets["weights.bin"]), len(assets["weights_p2.bin"]), len(assets["weights_p3.bin"])) + 512_000
    else:
        core_layers = []
        for key in ("x5g3_core_a.bin", "x5g3_core_b.bin", "x5g3_core_c.bin"):
            blob = assets[key]
            core_layers.extend(struct.unpack(">II", blob[16 + i * 8:24 + i * 8]) for i in range(2))
        max_layer = max(length for _, length in core_layers)
        estimate_bytes = len(assets["x5_resident.bin"]) + 3 * base.align(max_layer) + 512_000
    if estimate_bytes >= RDRAM_LIMIT:
        raise ValueError(f"ROM {rom.upper()} conservative live-asset/state estimate exceeds RDRAM limit: {estimate_bytes}")
    manifest = {
        "schema": "tensor64-w7-overlap-build-v1", "rom": rom, "rom_name": ROM_NAMES[rom],
        "rom_build_id": build_id, "rom_bytes": len(image), "rom_sha256": None,
        "elf_sha256": zhash(final_elf), "source_ref": "8e73370",
        "source_hashes": source_hashes, "seed": inputs["control_seed"], "toolchain": toolchain,
        "expected": expected, "case_ids": cases,
        "repetitions_per_case": reps, "context_tokens": 128, "prefill_tokens": 127,
        "generated_tokens": 1, "plan": plan, "p3_cpu_rows_decode": p3_rows,
        "p4_plan": {"combinations": ["R", "Cm", "P", "R+Cm", "R+P", "Cm+P", "R+Cm+P"], "windows_per_combination": 5},
        "rdram_limit_bytes": RDRAM_LIMIT, "rdram_estimate_kind": "conservative input-asset bytes plus 512000 B static/state allowance; physical high-water is emitted by ROM and not measured by this builder",
        "rdram_estimated_bytes": estimate_bytes, "asset_layout": layout,
        "estimated_session_seconds": {"a": 560, "b": 310}[rom],
        "estimated_sram_payload_bytes": {"a": 11_000, "b": 18_000}[rom],
        "sram_payload_budget_bytes": 31_900,
        "host_pipe_checks": pipe_results,
        "build_command": ["make", "-f", str(makefile), "-j4", f"PROJECT_ROOT={source}", "BUILD_DIR=obj",
                           f"ROM_BUILD_ID={build_id}", f"W7_ROM={rom}", "all"],
        "build_flags": ["-O2", "-fno-fast-math", "-ffp-contract=off", "N64_ROM_ELFCOMPRESS=0",
                        "-DE_F_CFG=1024", "-DE_LOOPS_CFG=4"],
        "physical_upload_performed": False, "physical_measurement_taken": False,
        "alias_check": "scripts/check_icache_alias.py --pair attention:lrintf (recorded by build receipt)",
        "hotset_audit": "scripts/audit_icache_hotset.py <ELF> (recorded by build receipt)",
    }
    json_write(out / "expected.json", {"schema": "tensor64-w7-overlap-expected-v1", "rom": rom,
                                         "cases": expected, "prompt_ids": inputs["prompt_ids"]})
    manifest["expected_sha256"] = sha256((out / "expected.json").read_bytes())
    manifest["rom_sha256"] = zhash(final_rom)
    manifest["rom_file"] = final_rom.name; manifest["elf_file"] = final_elf.name
    manifest["build_inputs_sha256"] = sha256(json.dumps(source_hashes, sort_keys=True).encode())
    json_write(out / "manifest.json", manifest)
    shutil.copyfile(prompts_src, out / "source_prompts.json")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", choices=("a", "b"), help="build only one ROM in an existing output root")
    ap.add_argument("--build-b-name", default="build_b_v1", help="ROM B output directory name")
    ap.add_argument("--prompts", type=Path, default=base.PRIVATE / "e2e_L30_v1/prompts_v1.json")
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--n64-inst", type=Path, default=Path("/Users/tech/.local/share/n64-toolchain"))
    a = ap.parse_args()
    if a.reps != 1:
        raise ValueError("W7's frozen HIL plan requires --reps 1")
    if a.output_root.expanduser().exists() and not a.only:
        raise ValueError(f"output root already exists; refusing to overwrite: {a.output_root}")
    if a.only == "b" and (a.output_root.expanduser() / a.build_b_name).exists():
        raise ValueError(f"ROM B output already exists; refusing to overwrite: {a.output_root / a.build_b_name}")
    own_paths = [OWN, "scripts/build_w7_overlap_v1.py", "scripts/run_w7_overlap_v1_physical.py",
                 "experiments/t64_quality/verify_w7_overlap_v1.py", "experiments/t64_quality/test_w7_overlap_v1.py"]
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--"] + own_paths, cwd=ROOT, text=True).strip()
    if dirty:
        raise RuntimeError("refusing to build from dirty or untracked W7 sources; commit them first:\n" + dirty)
    if not a.prompts.is_file():
        raise FileNotFoundError(f"prompt input missing: {a.prompts}")
    a.output_root = a.output_root.expanduser()
    a.output_root.parent.mkdir(parents=True, exist_ok=True)
    inputs = base.generate_inputs(a.seed, a.prompts)
    inputs["weights_p2"] = p2_blob(inputs["sections"]["control"])
    inputs["weights_p3"] = p3_blob(inputs["sections"]["control"])
    oracle_tag = a.build_b_name if a.only == "b" else "input_oracle"
    oracle_work = a.output_root.parent / (a.output_root.name + "." + oracle_tag + ".input_oracle")
    oracle_work.mkdir(parents=True, exist_ok=False)
    stage = oracle_work / "source"; stage.mkdir()
    source_hashes = staged_source(stage, "8e73370")
    source_hashes["w7a_main"] = sha256((ROOT / OWN / "w7a_main.c").read_bytes())
    source_hashes["w7b_main"] = sha256((ROOT / OWN / "w7b_main.c").read_bytes())
    source_hashes["host_pipe_check"] = sha256((ROOT / OWN / "host_pipe_check.c").read_bytes())
    source_hashes["builder_script"] = sha256(Path(__file__).read_bytes())
    source_hashes["physical_runner_script"] = sha256((ROOT / "scripts/run_w7_overlap_v1_physical.py").read_bytes())
    source_hashes["capture_verifier_script"] = sha256((ROOT / "experiments/t64_quality/verify_w7_overlap_v1.py").read_bytes())
    source_hashes["host_test_script"] = sha256((ROOT / "experiments/t64_quality/test_w7_overlap_v1.py").read_bytes())
    oracle_bin, _ = compile_host(stage, oracle_work)
    fsroot = oracle_work / "obj/fsroot"; fsroot.mkdir(parents=True)
    (fsroot / "prompts.bin").write_bytes(inputs["prompts"])
    expected_all = {
        "control": host_expected(oracle_bin, inputs["control"], inputs["prompts"], "control", oracle_work),
        "x5g3": host_expected(oracle_bin, inputs["x5_full"], inputs["prompts"], "x5g3", oracle_work),
    }
    (oracle_work / "control.bin").write_bytes(inputs["control"])
    (oracle_work / "weights_p2.bin").write_bytes(inputs["weights_p2"])
    (oracle_work / "weights_p3.bin").write_bytes(inputs["weights_p3"])
    # Build work directories are private; the temporary oracle is kept beside the requested output for reproducibility.
    a.output_root.mkdir(parents=True, exist_ok=True)
    build_a = None
    if a.only != "b":
        build_a = create_build(a.output_root / "build_a_v1", "a", inputs, dict(source_hashes), expected_all,
                               a.prompts, a.reps, a.n64_inst)
    build_b = None
    if a.only != "a":
        build_b = create_build(a.output_root / a.build_b_name, "b", inputs, dict(source_hashes), expected_all,
                               a.prompts, a.reps, a.n64_inst)
    input_name = "input_manifest.json" if not a.only else f"input_manifest_{a.only}_{a.build_b_name}.json"
    json_write(a.output_root / input_name, {"schema": "tensor64-w7-overlap-inputs-v1", "seed": a.seed,
                                                         "expected": expected_all,
                                                         "weights_p2_sha256": sha256(inputs["weights_p2"]),
                                                         "weights_p3_sha256": sha256(inputs["weights_p3"]),
                                                         "prompts_sha256": sha256(inputs["prompts"]),
                                                         "oracle_work": str(oracle_work)})
    print(json.dumps({"build_a": build_a, "build_b": build_b, "input_manifest": str(a.output_root / input_name)},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
