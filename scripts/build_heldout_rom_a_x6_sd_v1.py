#!/usr/bin/env python3
"""Build the held-out random-pack SOL5 ROM pair; no console/cart access."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N64_INST_DEFAULT = Path("/Users/tech/.local/share/n64-toolchain")
BASE_BUILDER = ROOT / "scripts/build_sol5_pipeline_v1.py"
SYNTHETIC_PACK = ROOT / "experiments/t64_quality/e2e_decoder_v1/make_synthetic_blob_v1.py"
FAMILY_SOURCE = ROOT / "benchmarks/n64/heldout_rom_a_x6_sd_v1"
OVERLAY = ROOT / "benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S"
HWM_LIMIT = 7_597_480
SC64_CART_BYTES = 0x03FE0000
PROMPT_IDS = [((i * 37) + 11) % 8192 for i in range(128)]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_record(case_ids: list[str]) -> dict:
    return {"prompts": [{"name": case_id, "ids": PROMPT_IDS.copy()} for case_id in case_ids]}


def patch_base_builder(text: str, repo: Path) -> str:
    """Reuse the accepted SOL5 builder with only this ROM's source/toolchain inputs."""
    text = text.replace(
        "ROOT=Path(__file__).resolve().parents[1]",
        f"ROOT=Path({str(repo)!r})",
        1,
    )
    text = text.replace(
        "HARNESS=ROOT/'benchmarks/n64/sol5_pipeline_v1/main.c'",
        "HARNESS=ROOT/'benchmarks/n64/heldout_rom_a_x6_sd_v1/main.c'",
        1,
    )
    text = text.replace(
        "N64+n for n in ['hardware_telemetry.c','hardware_telemetry.h','sc64aux.c','sc64aux.h','crash_recovery.c','crash_recovery.h','rsp/gemv_i4.h']",
        "N64+n for n in ['hardware_telemetry.c','hardware_telemetry.h','sc64aux.c','sc64aux.h','crash_recovery.c','crash_recovery.h','rsp/gemv_i4.h','sd_probe_geometry.h']",
        1,
    )
    gate = "    subprocess.run([str(ROOT/'scripts/check_upstream_main_only.sh')],cwd=ROOT,check=True)\n"
    text = text.replace(gate, "    # Main-only guard was run at the family-builder unit start.\n", 1)
    text = text.replace("inst=a.n64_inst.resolve()", "inst=a.n64_inst", 1)
    if "HARNESS=ROOT/'benchmarks/n64/heldout_rom_a_x6_sd_v1/main.c'" not in text:
        raise ValueError("could not bind base SOL5 builder to the family harness")
    if "inst=a.n64_inst.resolve()" in text:
        raise ValueError("base builder still resolves N64_INST")
    return text


def expected_case_ids(ffn: int) -> list[str]:
    if ffn == 1024:
        return ["ctrl_f1024", "engram_sd"]
    if ffn == 1344:
        return ["x6_f1344"]
    raise ValueError(f"unsupported held-out FFN width: {ffn}")


def build_one(
    *,
    ffn: int,
    seed: int,
    out: Path,
    n64_inst: Path,
    runtime: Path,
    patched_builder: Path,
    repo_head: str,
) -> dict:
    cases = expected_case_ids(ffn)
    pack = out.parent / f"random_pack_f{ffn}"
    prompts = out.parent / f"prompts_f{ffn}.json"
    env = os.environ.copy()
    env["T64_E2E_F"] = str(ffn)
    env["T64_E2E_LOOPS"] = "4"
    env["TMPDIR"] = "/Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/tmp"
    env["N64_INST"] = str(n64_inst)  # keep the caller's symlink path; do not resolve it
    env["E2E_SHAPE_CFLAGS"] = f"-DE_F_CFG={ffn} -DE_LOOPS_CFG=4"
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, str(SYNTHETIC_PACK), "--seed", str(seed), "--output", str(pack)],
                   cwd=ROOT, env=env, check=True)
    prompts.write_text(json.dumps(prompt_record(cases), indent=2) + "\n")

    # The SOL5 builder's host-oracle compile is a direct clang invocation. Add
    # the same compile-time shape used by the N64 build for the held-out width.
    builder_text = patched_builder.read_text()
    builder_for_width = runtime / f"build_sol5_pipeline_v1_f{ffn}.py"
    if ffn != 1024:
        old = "subprocess.run(['clang','-std=c17'"
        new = f"subprocess.run(['clang','-DE_F_CFG={ffn}','-DE_LOOPS_CFG=4','-std=c17'"
        if builder_text.count(old) != 1:
            raise ValueError("could not bind host oracle compiler shape")
        builder_text = builder_text.replace(old, new, 1)
    builder_for_width.write_text(builder_text)

    subprocess.run([
        sys.executable, str(builder_for_width),
        "--output", str(out),
        "--source-ref", "8e73370",
        "--gemv-overlay", str(OVERLAY),
        "--export-dir", str(pack),
        "--prompts", str(prompts),
        "--n64-inst", str(n64_inst),
    ], cwd=ROOT, env=env, check=True)

    manifest_path = out / "manifest.json"
    meta = json.loads(manifest_path.read_text())
    rom_path = out / "e2e_decoder_v1.z64"
    elf_path = out / "e2e_decoder_v1.elf"
    rom = rom_path.read_bytes()
    weights = (pack / "weights.bin").read_bytes()
    prompt_bin = (out / "native/obj/fsroot/prompts.bin").read_bytes()
    weights_off = rom.find(weights[:1024])
    prompts_off = rom.find(prompt_bin)
    if weights_off < 0 or rom.find(weights[:1024], weights_off + 1) >= 0:
        raise ValueError("weights payload is missing or duplicated in the ROM image")
    if prompts_off < 0 or rom.find(prompt_bin, prompts_off + 1) >= 0:
        raise ValueError("prompt payload is missing or duplicated in the ROM image")
    if len(rom) > SC64_CART_BYTES:
        raise ValueError("ROM image exceeds SummerCart64 cart_size 0x3FE0000")

    # Add the isolated ROM's source and shape identity, then derive the final
    # build ID before its final link. The weights hash also binds the geometry.
    meta["source_sha256"]["benchmarks/n64/heldout_rom_a_x6_sd_v1/main.c"] = sha256(
        (FAMILY_SOURCE / "main.c").read_bytes())
    meta["source_sha256"]["benchmarks/n64/heldout_rom_a_x6_sd_v1/sol5_video.h"] = sha256(
        (FAMILY_SOURCE / "sol5_video.h").read_bytes())
    shape_flags = f"-DE_F_CFG={ffn} -DE_LOOPS_CFG=4"
    meta["source_sha256"]["build_shape_flags"] = sha256(shape_flags.encode())
    meta["shape_flags"] = shape_flags
    meta["ffn"] = ffn
    meta["loops"] = 4
    meta["harness"] = "sol5_full_context_v1"
    meta["full_context"] = 128
    meta["video_heartbeat_hz"] = 1
    meta["case_ids"] = cases
    meta["family_seed"] = seed
    meta["gemv_overlay"] = "rsp_gemv_pipeline_cached_wait.S"
    meta["gemv_overlay_sha256"] = sha256(OVERLAY.read_bytes())
    meta["context_protocol"] = {"context": 128, "prompt_tokens": 128, "gen_tokens": 1,
                                 "prompt_token_ids_sha256": sha256(b"".join(struct.pack(">H", x) for x in PROMPT_IDS))}
    meta["pi_profile"] = {"lat": 5, "pwd": 5, "pgs": 15, "rls": 1,
                           "scope": "post_dfs_and_assets; restored before idle"}
    meta["rdram_hwm_limit_bytes"] = HWM_LIMIT
    delta_params = 3 * 3 * 512 * max(0, ffn - 1024)
    delta_weights = (delta_params // 2) + (delta_params // 256)
    delta_state = max(0, ffn - 1024) * (3 * 4 + 2) + (max(0, ffn - 1024) // 64) * 4
    meta["rdram_highwater_projection"] = {
        "class": "ANALYTIC_FROM_MEASURED_BASELINE_NOT_PHYSICAL",
        "baseline_bytes": 6_498_368,
        "added_weight_bytes": delta_weights,
        "added_state_bytes": delta_state,
        "projected_bytes": 6_498_368 + delta_weights + delta_state + (512 if ffn == 1024 else 0),
        "limit_bytes": HWM_LIMIT,
    }
    meta["cart_sdram_layout"] = {
        "cart_size_bytes": SC64_CART_BYTES,
        "rom_image": {"offset": 0, "bytes": len(rom), "address_start": 0x10000000,
                       "address_end_exclusive": 0x10000000 + len(rom)},
        "weights_bin": {"rom_offset": weights_off, "bytes": len(weights),
                        "cart_address_start": 0x10000000 + weights_off,
                        "cart_address_end_exclusive": 0x10000000 + weights_off + len(weights)},
        "prompts_bin": {"rom_offset": prompts_off, "bytes": len(prompt_bin),
                        "cart_address_start": 0x10000000 + prompts_off,
                        "cart_address_end_exclusive": 0x10000000 + prompts_off + len(prompt_bin)},
        "additional_banks_cores_experts": [],
        "save_area": "separate SC64 SRAM mapping; outside ROM/cart SDRAM image",
    }
    meta["physical_upload_performed"] = False
    meta["physical_measurement_taken"] = False
    meta["family_builder_commit_sha"] = repo_head
    fp = sha256(json.dumps(meta["source_sha256"], sort_keys=True).encode())
    build_id = "t64rom1:e2e" + fp[:20]

    env["PATH"] = str(n64_inst / "bin") + os.pathsep + env.get("PATH", "")
    source = out / "source"
    native = out / "native"
    # The accepted base builder performs a first link with its pre-family
    # source fingerprint. Remove that build tree and its absolute .d paths so
    # every object in this final ROM is rebuilt with the family build ID.
    obj_dir = native / "obj"
    if obj_dir.exists():
        shutil.rmtree(obj_dir)
    stale_rom = native / "e2e_decoder_v1.z64"
    if stale_rom.exists():
        stale_rom.unlink()
    fsroot = obj_dir / "fsroot"
    fsroot.mkdir(parents=True)
    (fsroot / "weights.bin").write_bytes(weights)
    (fsroot / "prompts.bin").write_bytes(prompt_bin)
    subprocess.run([
        "make", "-f", str(source / "benchmarks/n64/e2e_decoder_v1/Makefile"), "-j4",
        f"PROJECT_ROOT={source}", f"ROM_BUILD_ID={build_id}", "all",
    ], cwd=native, env=env, check=True)
    shutil.copyfile(native / "e2e_decoder_v1.z64", rom_path)
    shutil.copyfile(native / "obj/e2e_decoder_v1.elf", elf_path)
    subprocess.run([sys.executable, str(ROOT / "benchmarks/n64/patch_telemetry_rom_header.py"), str(rom_path)],
                   cwd=ROOT, check=True)
    data = bytearray(rom_path.read_bytes())
    data[:4] = bytes.fromhex("801f0705")
    rom_path.write_bytes(data)
    if build_id.encode() not in data or data[0x3B:0x3E] != b"NZL":
        raise ValueError("final ROM header/build identity is absent")
    meta.update({"rom_build_id": build_id, "source_fingerprint": fp,
                 "rom_sha256": sha256(bytes(data)), "elf_sha256": sha256(elf_path.read_bytes()),
                 "rom_bytes": len(data), "weights_rom_offset": weights_off,
                 "prompts_rom_offset": prompts_off, "source_commit": meta["baseline_source_commit"],
                 "commit_sha": repo_head, "physical_upload_performed": False,
                 "physical_measurement_taken": False})
    manifest_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n64-inst", type=Path, default=N64_INST_DEFAULT)
    ap.add_argument("--seed", type=int, default=20261019)
    args = ap.parse_args()
    subprocess.run([str(ROOT / "scripts/check_upstream_main_only.sh")], cwd=ROOT, check=True)
    out = args.output.expanduser()
    if out.exists():
        raise SystemExit(f"create-only build directory already exists: {out}")
    if not out.is_absolute() or " " in str(out):
        raise SystemExit("--output must be an absolute path without spaces for the libdragon makefiles")
    if not (args.n64_inst / "bin/n64tool").is_file():
        raise SystemExit(f"native libdragon toolchain not found at {args.n64_inst}")
    out.mkdir(parents=True)
    runtime = Path("/Volumes/NVM/AI Agent Runtime/state/zd/20261019-193431-1cee/build")
    runtime.mkdir(parents=True, exist_ok=True)
    Path("/Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/tmp").mkdir(parents=True, exist_ok=True)
    base_text = patch_base_builder(BASE_BUILDER.read_text(), ROOT)
    patched_builder = runtime / "build_sol5_pipeline_v1_family.py"
    patched_builder.write_text(base_text)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    built = []
    for ffn in (1024, 1344):
        built.append(build_one(ffn=ffn, seed=args.seed, out=out / ("control" if ffn == 1024 else "x6"),
                               n64_inst=args.n64_inst, runtime=runtime,
                               patched_builder=patched_builder, repo_head=head))
    result = {"schema": "tensor64-heldout-rom-a-x6-sd-build-v1", "build_root": str(out),
              "source_commit": built[0]["source_commit"], "build_commit": head, "cases": built,
              "physical_upload_performed": False, "physical_measurement_taken": False}
    (out / "family_manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"build_root": str(out), "roms": [
        {"ffn": x["ffn"], "rom_sha256": x["rom_sha256"], "rom": str(out / ("control" if x["ffn"] == 1024 else "x6") / "e2e_decoder_v1.z64")}
        for x in built]}, indent=2))


if __name__ == "__main__":
    main()
