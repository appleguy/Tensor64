#!/usr/bin/env python3
"""Create-only native build of the e2e decoder v1 ROM. Never touches the console, SC64, GPU or WRX80."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, struct, subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "benchmarks/n64/e2e_decoder_v1"
RSP = ROOT / "benchmarks/n64/resident_block_rsp_v2"
KERNELS = ROOT / "benchmarks/n64/kernels"
N64 = ROOT / "benchmarks/n64"
INPUTS = ([SRC / n for n in ("Makefile", "main.c", "e2e_core.c", "e2e_core.h", "attention_partials.h", "stage_format.h")]
          + [KERNELS / n for n in ("t64_kernels.h", "gemv_i4.c", "norm_quant.c", "swiglu.c", "rope.c", "attn_gqa.c", "head_argmax.c", "kv_store.c", "utils.c")]
          + [RSP / "rsp_scaled_i4.S", RSP / "rsp_attention_kv.S"]
          + [N64 / "hardware_telemetry.c", N64 / "hardware_telemetry.h", N64 / "sc64aux.c", N64 / "sc64aux.h", N64 / "crash_recovery.c", N64 / "crash_recovery.h", N64 / "rsp/gemv_i4.h"])


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_weights(weights: bytes, manifest: dict) -> None:
    if hashlib.sha256(weights).hexdigest() != manifest["blob_sha256"]:
        raise ValueError("weights.bin SHA-256 does not match export manifest")


def build_context(manifest: dict, experimental: bool) -> int:
    context = 256 if experimental else 128
    if manifest.get("context_positions", 128) != context:
        raise ValueError("export context does not match requested build context")
    return context


def prompts_bin(prompts_json: Path, gen: int, context: int = 128) -> bytes:
    P = json.loads(prompts_json.read_text())["prompts"]
    if not P or gen < 1:
        raise ValueError("prompts and generation count must be nonempty")
    out = b"T64PRM01" + struct.pack(">II", len(P), gen)
    for p in P:
        ids = p["ids"]
        if not ids or len(ids) + gen > context:
            raise ValueError(f"prompt and generation exceed {context}-position context or prompt is empty")
        if any(type(i) is not int or not 0 <= i < 8192 for i in ids):
            raise ValueError("prompt token outside vocabulary")
        body = b"".join(struct.pack(">H", i) for i in ids)
        out += struct.pack(">I", len(ids)) + body + b"\0" * ((-len(body)) % 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-dir", type=Path, required=True, help="dir with weights.bin and manifest.json")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ffn", type=int, default=1024, help="FFN width (-DE_F_CFG); must match the weights blob")
    ap.add_argument("--loops", type=int, default=4, help="recurrent loops (-DE_LOOPS_CFG); must match the weights blob")
    ap.add_argument("--experimental-context-256", action="store_true", help="enable experimental segmented 256-position attention")
    ap.add_argument("--gate", choices=["pa", "pc"], help="deployed-pipeline gate variant")
    ap.add_argument("--rsp-opt", choices=["opp1", "opp2", "opp5", "all"], help="RSP microcode optimization variant")
    ap.add_argument("--engram-tables", type=Path, help="optional path to packed Engram tables blob to stage at 8 MiB (0x800000)")
    ap.add_argument("--n64-inst", type=Path, default=Path.home() / ".local/share/n64-toolchain")
    a = ap.parse_args()
    subprocess.run([str(ROOT / "scripts/check_upstream_main_only.sh")], cwd=ROOT, check=True)
    weights = (a.export_dir / "weights.bin").read_bytes()
    wman = json.loads((a.export_dir / "manifest.json").read_text())
    verify_weights(weights, wman)
    # A v2 blob makes the guest read Engram rows from cart 0x10800000; without staged tables it reads past the ROM end.
    if weights[:8] == b"T64E2E02" and not a.engram_tables:
        raise SystemExit("Engram v2 weights require --engram-tables (T64ENG02 table staged at 8 MiB)")
    if a.engram_tables and a.engram_tables.expanduser().read_bytes()[:8] != b"T64ENG02":
        raise SystemExit("--engram-tables is not a T64ENG02 table")
    context = build_context(wman, a.experimental_context_256)
    pbin = prompts_bin(a.prompts, a.gen, context)
    hashes = {str(f.relative_to(ROOT)): sha(f) for f in INPUTS}
    hashes["weights.bin"] = hashlib.sha256(weights).hexdigest()
    hashes["prompts.bin"] = hashlib.sha256(pbin).hexdigest()
    shape_flags = f"-DE_F_CFG={a.ffn} -DE_LOOPS_CFG={a.loops}"
    if a.experimental_context_256:
        shape_flags += " -DE_CTX_CFG=256 -DT64_EXPERIMENTAL_SEGMENTED_ATTENTION=1"
        hashes["context_flags"] = shape_flags
    if a.gate == "pa":
        shape_flags += " -DT64_GATE_PA=1"
        hashes["gate"] = "pa"
    elif a.gate == "pc":
        shape_flags += " -DT64_GATE_PC=1"
        hashes["gate"] = "pc"
    rsp_flags = ""
    if a.rsp_opt == "opp1":
        rsp_flags = "-DT64_RSP_OPP1=1"
        hashes["rsp_opt"] = "opp1"
    elif a.rsp_opt == "opp2":
        rsp_flags = "-DT64_RSP_OPP2=1"
        hashes["rsp_opt"] = "opp2"
    elif a.rsp_opt == "opp5":
        rsp_flags = "-DT64_RSP_OPP5=1"
        hashes["rsp_opt"] = "opp5"
    elif a.rsp_opt == "all":
        rsp_flags = "-DT64_RSP_OPP1=1 -DT64_RSP_OPP2=1 -DT64_RSP_OPP5=1"
        hashes["rsp_opt"] = "all"
    if rsp_flags:
        hashes["rsp_flags"] = rsp_flags
    if (a.ffn, a.loops) != (1024, 4) or a.gate: hashes["shape_flags"] = shape_flags
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    build_id = "t64rom1:e2e" + fingerprint[:20]
    out = a.output.expanduser().resolve(); out.mkdir(parents=True, exist_ok=False)
    inst = a.n64_inst.expanduser()
    if not (inst / "bin/n64tool").is_file(): raise RuntimeError("native toolchain absent")
    env = dict(os.environ, N64_INST=str(inst)); env["PATH"] = str(inst / "bin") + os.pathsep + env.get("PATH", "")
    rom, elf = out / "e2e_decoder_v1.z64", out / "e2e_decoder_v1.elf"
    with tempfile.TemporaryDirectory(prefix="t64-e2e-v1-") as scratch:
        staged = Path(scratch) / "source"; work = Path(scratch) / "work"; work.mkdir()
        for f in INPUTS:
            dest = staged / f.relative_to(ROOT)
            if f.parent == RSP: dest = staged / "benchmarks/n64/e2e_decoder_v1" / f.name
            dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, dest)
        fsroot = work / "obj/fsroot"; fsroot.mkdir(parents=True)
        (fsroot / "weights.bin").write_bytes(weights); (fsroot / "prompts.bin").write_bytes(pbin)
        subprocess.run(["make", "-f", str(staged / "benchmarks/n64/e2e_decoder_v1/Makefile"), "-j4",
                        f"PROJECT_ROOT={staged}", f"ROM_BUILD_ID={build_id}", f"E2E_SHAPE_CFLAGS={shape_flags}",
                        f"E2E_RSP_FLAGS={rsp_flags}", "all"], cwd=work, env=env, check=True)
        shutil.copyfile(work / rom.name, rom); shutil.copyfile(work / "obj" / elf.name, elf)
        shutil.copytree(work, out / "build")
    subprocess.run(["python3", str(N64 / "patch_telemetry_rom_header.py"), str(rom)], check=True)
    data = bytearray(rom.read_bytes()); data[:4] = bytes.fromhex("801f0705"); rom.write_bytes(data)
    if data[0x3b:0x3e] != b"NZL" or data.count(build_id.encode()) != 1: raise RuntimeError("ROM identity/header absent")
    woff = data.find(weights[:1024])
    if woff < 0 or data.find(weights[:1024], woff + 1) >= 0: raise RuntimeError("weights not found exactly once in ROM")
    if woff % 16: raise RuntimeError(f"weights.bin ROM offset {woff:#x} not 16-byte aligned")
    if a.engram_tables:
        tables = a.engram_tables.expanduser().resolve().read_bytes()
        t_sha = hashlib.sha256(tables).hexdigest()
        t_crc = f"{__import__('zlib').crc32(tables) & 0xffffffff:08x}"
        STAGING_OFFSET = 0x800000  # 8 MiB (Cartridge address 0x10800000)
        if len(data) > STAGING_OFFSET:
            raise RuntimeError(f"base ROM size {len(data)} exceeds staging offset {STAGING_OFFSET:#x}")
        data += b"\0" * (STAGING_OFFSET - len(data))
        data += tables
        rom.write_bytes(data)
    meta = {"schema": "tensor64-e2e-decoder-build-v1", "rom_build_id": build_id, "rom_sha256": sha(rom), "elf_sha256": sha(elf),
            "rom_bytes": len(data), "weights_rom_offset": woff, "source_sha256": hashes, "source_fingerprint": fingerprint,
            "weights_sha256": hashes["weights.bin"], "weights_crc32": f"{__import__('zlib').crc32(weights) & 0xffffffff:08x}",
            "prompts_sha256": hashes["prompts.bin"], "prompts_crc32": f"{__import__('zlib').crc32(pbin) & 0xffffffff:08x}",
            "n_prompts": len(json.loads(a.prompts.read_text())["prompts"]), "gen_tokens": a.gen, "ffn": a.ffn, "loops": a.loops,
            "context_positions": context, "experimental_segmented_attention": a.experimental_context_256,
            "checkpoint_sha256": wman["checkpoint_sha256"],
            "commit_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "gcc": subprocess.check_output([str(inst / "bin/mips64-elf-gcc"), "--version"], text=True).splitlines()[0],
            "cflags": "-O2 -fno-fast-math -ffp-contract=off", "physical_upload_performed": False, "physical_measurement_taken": False,
            "aux_policy": "sc64aux_init (CART IRQ) + sc64aux_poll between tokens and in the terminal idle loop; HALT/REBOOT honored"}
    if a.engram_tables:
        meta["engram_tables_sha256"] = t_sha
        meta["engram_tables_crc32"] = t_crc
        meta["engram_tables_rom_offset"] = STAGING_OFFSET
        meta["engram_tables_bytes"] = len(tables)
    if a.gate:
        meta["gate"] = a.gate
    if a.rsp_opt:
        meta["rsp_opt"] = a.rsp_opt
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(a.prompts, out / "prompts.json")
    print(json.dumps({"ROM": str(rom), "ELF": str(elf), "manifest": str(out / "manifest.json"), "ROM_SHA256": meta["rom_sha256"], "build_id": build_id}, indent=2))


if __name__ == "__main__":
    main()
