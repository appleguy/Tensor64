#!/usr/bin/env python3
"""Stage C2K CDB3, run its fixed-point CPU oracle, and optionally build N64 ROMs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import build_heldout_x5_v6 as b  # noqa: E402

ASSETS = ["x5_resident.bin", "x5_aux.bin"] + [f"x5_g{g}.bin" for g in range(5)]
TABLE = "engram_tables.bin"
TOK_SHA = "7f2324a941e383dbc766e852b9be4a3c178a5e1184935401d55bac2b916672f9"
MOE_E, MOE_EXPERT, F = 10, 640, 704
GROUPS, LOOPS, VOCAB, CTX, DECODE = 5, 2, 2048, 128, 64
INST = Path("/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "mac.local"]


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def check_export(export: Path, tok: Path, base_lba: int) -> dict:
    if digest(tok) != TOK_SHA:
        raise ValueError("not the training-pinned C2K 2048-token tokenizer")
    m = json.loads((export / "manifest.json").read_text())
    cfg = m["config"]
    pins = dict(vocab_size=VOCAB, d_model=512, n_heads=8, n_kv_heads=2, head_dim=64,
                n_groups=GROUPS, n_physical_layers=2, loops=LOOPS, kv_share_loops=False,
                shared_ffn_hidden=F, num_experts=MOE_E, expert_ffn_hidden=MOE_EXPERT,
                moe_route_source="prev_token_early", moe_top1_raw_gate=True, engram_after_step=0,
                rms_norm_eps=1e-6, top_k=1, route_mode="per_layer", use_moe=True)
    if m["schema"] != "t64-cdb3-x5v6-v1" or cfg["max_seq_len"] < CTX:
        raise ValueError("unsupported C2K schema or context")
    for key, expected in pins.items():
        if cfg[key] != expected:
            raise ValueError(f"unexpected C2K config {key}={cfg[key]!r}, expected {expected!r}")
    for name in (*ASSETS, TABLE):
        p = export / name
        if p.stat().st_size != m["files"][name]["bytes"] or digest(p) != m["files"][name]["sha256"]:
            raise ValueError(f"manifest and file disagree for {name}")
    table_bytes = m["files"][TABLE]["bytes"]
    if table_bytes % 512 or base_lba < 1 or base_lba + table_bytes // 512 > 2**32:
        raise ValueError("invalid SD address range")
    return m


def read_prompt(path: Path) -> list[int]:
    data = path.read_bytes()
    if len(data) < 22:
        raise ValueError("truncated prompt")
    magic, n, parts, length = struct.unpack_from(">8sIII", data)
    if ((magic, n, parts) != (b"T64PRM01", 1, 1) or not 1 <= length <= CTX - DECODE + 1
            or len(data) != 20 + 2 * length):
        raise ValueError("expected one BE16 C2K prompt, 1–65 input tokens")
    ids = list(struct.unpack_from(f">{length}H", data, 20))
    if max(ids) >= VOCAB:
        raise ValueError("prompt ID exceeds the C2K vocabulary")
    return ids


def layout(m: dict, base_lba: int) -> tuple[str, list[dict]]:
    records = m["records"]
    n = m["files"]["x5_aux.bin"]["bytes"]
    k, v = (records[f"engram.{p}_proj"] for p in ("k", "v"))
    if n != 477248 or any((d["file"], d["codes_offset"], d["scales_offset"],
                          d["codes_bytes"], d["scales_bytes"]) !=
                         ("x5_aux.bin", off, off + 131072, 131072, 1024)
                         for d, off in [(k, 213056), (v, 345152)]):
        raise ValueError("unexpected C2K aux layout")
    lines = ["#pragma once", f"#define CDB3_AUX_BYTES {n}u", f"#define CDB3_K_CODES {k['codes_offset']}u",
             f"#define CDB3_V_CODES {v['codes_offset']}u", f"#define CDB3_DECODE_TOKENS {DECODE}u",
             f"#define CDB3_SD_BASE_LBA {base_lba}u",
             f"#define CDB3_SD_SECTORS {m['files'][TABLE]['bytes'] // 512}u",
             "static const uint32_t cdb3_table_layout[8][6] = {"]
    tables = []
    cur = 0
    for i in range(8):
        d = records[f"engram.tables.{i}"]
        order = 2 + i // 4
        rows, dim = d["shape"]
        mult = d["hash_multipliers"]
        size = (rows + 6) // 7 * 512
        if ((d["file"], d["bits"], d["head"], d["order"], d["offset"], d["bytes"],
             d["row_bytes"], d["rows_per_sector"], d["sector_bytes"], dim)
                != (TABLE, 8, i % 4, order, cur, size, 66, 7, 512, 64)
                or rows <= 0 or len(mult) != order + 1
                or any(not 0 <= v < 2**32 for v in mult)):
            raise ValueError(f"unsupported Engram row layout for table {i}")
        lines.append("    {" + ", ".join(f"{x}u" for x in [cur // 512, rows, *mult]) + "},")
        tables.append(d)
        cur += size
    if cur != m["files"][TABLE]["bytes"]:
        raise ValueError("wrong Engram total extent")
    lines.append("};\n")
    return "\n".join(lines), tables


def stage_source(out: Path, export: Path, prompt: Path, header: str, emu: bool) -> tuple[Path, Path]:
    source, work = out / "source", out / "build"
    fsroot = work / "obj/fsroot"
    fsroot.mkdir(parents=True, exist_ok=True)
    hashes = b.staged_source(source, moe_e=MOE_E, cdb3=True, vocab=VOCAB, ctx=CTX)
    cdir = source / b.CORE
    # Preserve the shared source's EMU conditionals in both modes. X5V6_EMU
    # itself is selected by Make, and remains off for a physical ROM.
    (cdir / "main.c").write_bytes(b.staged_main_bytes(vi_off=False, a2=True, emu=True))
    (cdir / "x5v6_cdb3_layout.h").write_text(header)
    b.write_expected_header(cdir / "x5v6_expected.h", {}, [])
    for name in ASSETS:
        staged = f"x5v6_core_{name[4]}.bin" if name.startswith("x5_g") else name
        shutil.copyfile(export / name, fsroot / staged)
    shutil.copyfile(prompt, fsroot / "prompts.bin")
    if not emu:
        for name in ("cdb3_sd_index.bin", "cdb3_sd_sectors.bin"):
            (fsroot / name).unlink(missing_ok=True)
    hashes.update({str(p.relative_to(source)): digest(p) for p in cdir.iterdir() if p.is_file()})
    write_json(out / "c2k-stage-hashes-20261210.json", hashes)
    return source, work


def run_oracle(source: Path, work: Path, export: Path, prompt: Path) -> list[dict]:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("host C compiler unavailable")
    cdir = source / b.CORE
    exe = work / "host_cdb3"
    subprocess.run([cc, "-O3", "-march=native", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
                    f"-DE_F_CFG={F}", "-DE_D_CFG=512", "-DE_LOOPS_CFG=4",
                    f"-DX5V6_G={GROUPS}", f"-DX5V6_R={LOOPS}", f"-DX5V6_MOE_E={MOE_E}",
                    f"-DX5V6_MOE_EXPERT={MOE_EXPERT}", "-DX5V6_MOE_ROUTER_GEMV=0",
                    "-DX5V6_A2=1", "-DX5V6_CDB3=1", f"-DX5V6_VOCAB={VOCAB}", f"-DX5V6_CTX={CTX}",
                    str(cdir / "host_cdb3.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(exe)],
                   check=True)
    args = [str(export / name) for name in ["x5_resident.bin"] + ASSETS[2:] + ["x5_aux.bin"]]
    cp = subprocess.run([str(exe), *args, str(prompt), str(export / TABLE)], check=True,
                        stdout=subprocess.PIPE, text=True)
    (work.parent / "c2k-host-oracle-20261210.log").write_text(cp.stdout)
    rows = [ln.split() for ln in cp.stdout.splitlines()]
    if len(rows) != DECODE:
        raise RuntimeError(f"HOST oracle returned {len(rows)} outputs, expected {DECODE}")
    return [dict(pos=int(i), input=int(x), token_id=int(y), logits_crc32=crc, engram_crc32=mem)
            for i, x, y, crc, mem in rows]


def pack_sector_replay(export: Path, work: Path, ids: list[int], tables: list[dict]) -> int:
    """Use a separate hash implementation to find original sectors to give Ares."""
    prev, older = VOCAB, VOCAB
    sectors = set()
    for token in ids:
        hist = [VOCAB if token == 0 or prev == 0 else older, VOCAB if token == 0 else prev, token]
        for d in tables:
            order, mult = d["order"], d["hash_multipliers"]
            h = 0
            for x, factor in zip(hist[-order:], mult):
                h ^= x * factor & 0xffffffff
            h = ((h ^ (h >> 15)) * mult[order]) & 0xffffffff
            row = (h ^ (h >> 13)) % d["shape"][0]
            sectors.add(d["offset"] // 512 + row // 7)
        older, prev = hist[1], token
    fsroot = work / "obj/fsroot"
    sorted_sectors = sorted(sectors)
    (fsroot / "cdb3_sd_index.bin").write_bytes(struct.pack(f">{len(sectors)}I", *sorted_sectors))
    with (export / TABLE).open("rb") as f, (fsroot / "cdb3_sd_sectors.bin").open("wb") as dest:
        for lba in sorted_sectors:
            f.seek(lba * 512)
            block = f.read(512)
            if len(block) != 512:
                raise ValueError(f"short table at LBA {lba}")
            dest.write(block)
    return len(sectors)


def build_rom(source: Path, work: Path, inst: Path, cfg_sha: str, emu: bool, remote: bool) -> Path:
    tag = "emu" if emu else "sd"
    build_id = f"t64rom1:cdb3g5l2moe10f704:{tag}"

    def cmd(src: Path) -> list[str]:
        return ["make", "-B", "-j4", "-f", str(src / b.CORE / "Makefile"),
                f"PROJECT_ROOT={src}", "BUILD_DIR=obj", f"ROM_BUILD_ID={build_id}",
                f"T64_SOURCE_SHA={cfg_sha[:12]}", "X5V6_PROD=0", "X5V6_STATUS_SMALL=1",
                f"X5V6_F={F}", "X5V6_D=512", f"X5V6_G={GROUPS}", f"X5V6_R={LOOPS}",
                "X5V6_ENGRAM_REAL=0", f"X5V6_MOE_E={MOE_E}", f"X5V6_MOE_EXPERT={MOE_EXPERT}",
                "X5V6_MOE_ROUTER_GEMV=0", "X5V6_SD_BRAM=0", "X5V6_RDRAM_LIMIT=8357228",
                "X5V6_A2=1", "X5V6_CDB3=1", f"X5V6_CDB3_CONFIG_SHA={cfg_sha}",
                f"X5V6_VOCAB={VOCAB}", f"X5V6_CTX={CTX}", f"X5V6_EMU={int(emu)}", "all"]

    rom_path = work / "e2e_decoder_v1.z64"
    if remote:
        host_info = subprocess.check_output(SSH + ["hostname; uname -s"], text=True).splitlines()
        if len(host_info) != 2 or host_info[1] != "Darwin" or not host_info[0].startswith("mac."):
            raise RuntimeError(f"unexpected Mac Pro build host: {host_info}")
        job = Path(subprocess.check_output(SSH + [
            "mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/t64-cdb3-20261210.XXXXXXXX"], text=True).strip())
        subprocess.run(["rsync", "-a", str(source), f"mac.local:{job}/"], check=True)
        subprocess.run(["rsync", "-a", "--relative", "./obj/fsroot/", f"mac.local:{job}/build/"],
                       cwd=work, check=True)
        env = "N64_INST=" + shlex.quote(str(inst)) + " PATH=" + shlex.quote(str(inst / "bin")) + ':"$PATH"'
        run = f"cd {shlex.quote(str(job / 'build'))} && {env} {shlex.join(cmd(job / 'source'))}"
        subprocess.run(SSH + [run], check=True)
        subprocess.run(["scp", "-q", f"mac.local:{job}/build/e2e_decoder_v1.z64", str(rom_path)], check=True)
        subprocess.run(["scp", "-q", f"mac.local:{job}/build/obj/e2e_decoder_v1.elf",
                        str(work.parent / f"c2k-cdb3-{tag}-20261210.elf")], check=True)
    else:
        env = dict(os.environ, N64_INST=str(inst), PATH=str(inst / "bin") + os.pathsep + os.environ["PATH"])
        subprocess.run(cmd(source), cwd=work, env=env, check=True)
        shutil.copyfile(work / "obj/e2e_decoder_v1.elf", work.parent / f"c2k-cdb3-{tag}-20261210.elf")
    image = bytearray(rom_path.read_bytes())
    if image[:4] != bytes.fromhex("80371240") or build_id.encode() not in image:
        raise ValueError("native build produced an unexpected ROM")
    if len(image) >= b.base.SC64_CART_SIZE:
        raise ValueError(f"ROM uses {len(image)} B, exceeds the SC64 cart limit")
    image[0x3B:0x3E] = b"NZL"
    if not emu:
        image[:4] = bytes.fromhex("801f0705")  # fast cart PI header; keep standard magic for Ares
    result = work.parent / f"c2k-cdb3-{tag}-20261210.z64"
    result.write_bytes(image)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True, help="training-pinned C2K tokenizer.json")
    pg = ap.add_mutually_exclusive_group(required=True)
    pg.add_argument("--prompts", type=Path, help="one T64PRM01 C2K prompt file")
    pg.add_argument("--prompt-text", help="encode with tokenizers, prefixing C2K BOS (ID 0)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rom", choices=("emu", "sd"), help="optionally build a ROM")
    ap.add_argument("--mac-toolchain", action="store_true", help="build remotely on mac.local")
    ap.add_argument("--inst", type=Path, default=INST, help="native libdragon prefix")
    ap.add_argument("--sd-base-lba", type=int, help="required for physical ROM, matching raw table placement")
    a = ap.parse_args()
    if a.rom == "sd" and a.sd_base_lba is None:
        ap.error("--rom sd requires the raw Engram table starting LBA")
    a.export, a.out = a.export.resolve(), a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    base_lba = 8192 if a.sd_base_lba is None else a.sd_base_lba
    m = check_export(a.export, a.tokenizer, base_lba)
    if a.prompt_text is not None:
        from tokenizers import Tokenizer
        ids = [0] + Tokenizer.from_file(str(a.tokenizer)).encode(a.prompt_text).ids
        a.prompts = a.out / "c2k-prompt-20261210.bin"
        a.prompts.write_bytes(struct.pack(f">8sIII{len(ids)}H", b"T64PRM01", 1, 1, len(ids), *ids))
    a.prompts = a.prompts.resolve()
    ids = read_prompt(a.prompts)
    header, tables = layout(m, base_lba)
    cfg_sha = hashlib.sha256(json.dumps(m["config"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source, work = stage_source(a.out, a.export, a.prompts, header, a.rom == "emu")
    tokens = run_oracle(source, work, a.export, a.prompts)
    print(f"HOST integer oracle: {len(tokens)} output IDs", flush=True)
    receipt = dict(config_sha256=cfg_sha, manifest_sha256=digest(a.export / "manifest.json"),
                   tokenizer_sha256=TOK_SHA, prompt_sha256=digest(a.prompts), prompt_ids=ids,
                   decode=tokens, rom_mode=a.rom, sd_base_lba=base_lba)
    if a.rom == "emu":
        receipt["replay_unique_sectors"] = pack_sector_replay(
            a.export, work, ids + [r["token_id"] for r in tokens[:-1]], tables)
    dest = a.out / "c2k-runtime-build-receipt-20261210.json"
    write_json(dest, receipt)
    if a.rom:
        rom = build_rom(source, work, a.inst, cfg_sha, a.rom == "emu", a.mac_toolchain)
        receipt.update(rom=str(rom), rom_bytes=rom.stat().st_size, rom_sha256=digest(rom))
        write_json(dest, receipt)
        print(rom)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
