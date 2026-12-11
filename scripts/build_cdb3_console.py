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
GROUPS, LOOPS, VOCAB, CTX, DECODE = 5, 2, 2048, 256, 64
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
        raise ValueError(f"expected one BE16 C2K prompt, 1–{CTX - DECODE + 1} input tokens")
    ids = list(struct.unpack_from(f">{length}H", data, 20))
    if max(ids) >= VOCAB:
        raise ValueError("prompt ID exceeds the C2K vocabulary")
    return ids


def read_prompts(paths: list[Path]) -> tuple[list[list[int]], int]:
    prompts = [read_prompt(p) for p in paths]
    length = len(prompts[0])
    if len({len(p) for p in prompts}) != 1 or not 1 <= len(prompts) <= 16:
        raise ValueError("prompts must share one length and number 1..16")
    return prompts, length


def prompt_blob(prompts: list[list[int]]) -> bytes:
    length = len(prompts[0])
    return struct.pack(f">8sIII{len(prompts) * length}H", b"T64PRM01", len(prompts), 1,
                       length, *(x for p in prompts for x in p))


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


PROBE_ENGRAM_OFF_PROMPT = 3   # prompt 3 runs the v2 Engram block skipped (probe builds only)


def patch_probe_core(core: str) -> str:
    """Insert the per-stage probe marks into the staged e2e_core.c.

    Only probe builds get this text, so ship ROMs keep the patched core byte for
    byte. e_probe_mark() is inert unless the driver arms a step."""
    def one(text: str, old: str, new: str) -> str:
        if text.count(old) != 1:
            raise ValueError(f"probe core anchor drift: {old[:60]!r}")
        return text.replace(old, new)
    core = one(core, '#include "e2e_core.h"\n', '#include "e2e_core.h"\n#include "e2e_probe.h"\n')
    core = one(core,
               "            if (g == 0 && r == 0 && l == 0) {\n                const e_mat ek =",
               "            if (g == 0 && r == 0 && l == 0 && !e_engram_off) {\n"
               "                e_probe_mark(E_PM_ENG_PRE, s);\n                const e_mat ek =")
    core = one(core,
               "                if (!quantize(s->engram_mem, E_D, &s->quant) ||\n"
               "                    !gemv_with_quant(s, be, &ek, &s->quant, s->a) ||\n"
               "                    !gemv_with_quant(s, be, &ev, &s->quant, s->down)) return -1;\n",
               "                if (!quantize(s->engram_mem, E_D, &s->quant)) return -1;\n"
               "                e_probe_mark(E_PM_ENG_Q, s);\n"
               "                if (!gemv_with_quant(s, be, &ek, &s->quant, s->a) ||\n"
               "                    !gemv_with_quant(s, be, &ev, &s->quant, s->down)) return -1;\n"
               "                e_probe_mark(E_PM_ENG_GEMV, s);\n")
    core = one(core,
               "                rms_norm(s->a, x5v6_cdb3_eng_norm[1], s->o);\n",
               "                rms_norm(s->a, x5v6_cdb3_eng_norm[1], s->o);\n"
               "                e_probe_mark(E_PM_ENG_NORM, s);\n")
    core = one(core,
               "                x5v6_cdb3_add_gated(s->x, s->down, gate, E_D);\n",
               "                x5v6_cdb3_add_gated(s->x, s->down, gate, E_D);\n"
               "                e_probe_mark(E_PM_ENG_ADD, s);\n")
    return core


def stage_source(out: Path, export: Path, prompts_blob: bytes, header: str, emu: bool,
                 probe: bool = False) -> tuple[Path, Path]:
    source, work = out / "source", out / "build"
    fsroot = work / "obj/fsroot"
    fsroot.mkdir(parents=True, exist_ok=True)
    hashes = b.staged_source(source, moe_e=MOE_E, cdb3=True, vocab=VOCAB, ctx=CTX)
    cdir = source / b.CORE
    if probe:
        core_path = cdir / "e2e_core.c"
        core_path.write_text(patch_probe_core(core_path.read_text()))
        hashes["probe:patched_e2e_core.c"] = digest(core_path)
    if emu:
        # One live record per generated token, so a divergence at pos >127 is readable even when the
        # replay pack lacks the divergent token's Engram sector and the run stops at the row read.
        x5m = cdir / "x5v6_main.c"
        text = x5m.read_text()
        anchor = "        next = (unsigned)token;\n        if (logits) {"
        if text.count(anchor) != 1:
            raise ValueError("cdb3 live-token anchor drift")
        text = text.replace(anchor, "        next = (unsigned)token;\n"
            "        if (logits) cdb3_log(\"T64BENCH,CDB3_LIVE,prompt=%u,pos=%u,in=%u,id=%u\\n\","
            " prompt_index, i, input, next);\n        if (logits) {")
        x5m.write_text(text)
        hashes["x5v6_main_cdb3_live"] = digest(x5m)
    # Preserve the shared source's EMU conditionals in both modes. X5V6_EMU
    # itself is selected by Make, and remains off for a physical ROM.
    (cdir / "main.c").write_bytes(b.staged_main_bytes(vi_off=False, a2=True, emu=True))
    (cdir / "x5v6_cdb3_layout.h").write_text(header)
    b.write_expected_header(cdir / "x5v6_expected.h", {}, [])
    for name in ASSETS:
        staged = f"x5v6_core_{name[4]}.bin" if name.startswith("x5_g") else name
        shutil.copyfile(export / name, fsroot / staged)
    (fsroot / "prompts.bin").write_bytes(prompts_blob)
    if not emu:
        for name in ("cdb3_sd_index.bin", "cdb3_sd_sectors.bin"):
            (fsroot / name).unlink(missing_ok=True)
    hashes.update({str(p.relative_to(source)): digest(p) for p in cdir.iterdir() if p.is_file()})
    write_json(out / "c2k-stage-hashes-20261210.json", hashes)
    return source, work


def run_oracle(source: Path, work: Path, export: Path, prompt_paths: list[Path],
               probe: bool = False) -> list[list[dict]]:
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
                    str(cdir / "host_cdb3.c"), str(cdir / "e2e_core.c"), str(cdir / "e2e_probe.c"),
                    "-DE_PROBE_HOST=1", "-lm", "-o", str(exe)],
                   check=True)
    args = [str(export / name) for name in ["x5_resident.bin"] + ASSETS[2:] + ["x5_aux.bin"]]
    out = []
    for p, prompt in enumerate(prompt_paths):
        env = dict(os.environ)
        if probe:
            env["CDB3_PROBE"] = "1"
            env["CDB3_PROMPT_INDEX"] = str(p)
            if p == PROBE_ENGRAM_OFF_PROMPT:
                env["CDB3_ENGRAM_OFF"] = "1"
        cp = subprocess.run([str(exe), *args, str(prompt), str(export / TABLE)], check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        (work.parent / f"c2k-host-oracle-20261210-p{p}.log").write_text(cp.stdout)
        if probe:
            bad = [ln for ln in cp.stderr.splitlines()
                   if ln and not ln.startswith(("P,", "K,", "M,", "PDONE,"))]
            if bad:
                raise RuntimeError(f"unexpected host probe output: {bad[:3]}")
            (work.parent / f"c2k-host-oracle-20261210-p{p}.probe.log").write_text(cp.stderr)
        rows = [ln.split() for ln in cp.stdout.splitlines()]
        if len(rows) != DECODE:
            raise RuntimeError(f"HOST oracle prompt {p} returned {len(rows)} outputs, expected {DECODE}")
        out.append([dict(prompt=p, pos=int(i), input=int(x), token_id=int(y), logits_crc32=crc,
                         engram_crc32=mem)
                    for i, x, y, crc, mem in rows])
    return out


def pack_sector_replay(export: Path, work: Path, prompts: list[list[int]], gen: list[list[int]],
                       tables: list[dict]) -> int:
    """Use a separate hash implementation to find original sectors to give Ares."""
    sectors = set()
    for ids, produced in zip(prompts, gen):
        prev, older = VOCAB, VOCAB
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
        for token in produced:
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


def build_rom(source: Path, work: Path, inst: Path, cfg_sha: str, emu: bool, remote: bool,
              probe: bool = False) -> Path:
    tag = "emu" if emu else "sd"
    build_id = f"t64rom1:cdb3g5l2moe10f704:{tag}"

    def cmd(src: Path) -> list[str]:
        return ["make", "-B", "-j4", "-f", str(src / b.CORE / "Makefile"),
                f"PROJECT_ROOT={src}", "BUILD_DIR=obj", f"ROM_BUILD_ID={build_id}",
                f"T64_SOURCE_SHA={cfg_sha[:12]}", "X5V6_PROD=0", "X5V6_STATUS_SMALL=1",
                f"X5V6_F={F}", "X5V6_D=512", f"X5V6_G={GROUPS}", f"X5V6_R={LOOPS}",
                "X5V6_ENGRAM_REAL=" + ("0" if emu else "1"), f"X5V6_MOE_E={MOE_E}", f"X5V6_MOE_EXPERT={MOE_EXPERT}",
                "X5V6_MOE_ROUTER_GEMV=0", "X5V6_SD_BRAM=0", "X5V6_RDRAM_LIMIT=8357228",
                "X5V6_A2=1", "X5V6_CDB3=1", f"X5V6_CDB3_CONFIG_SHA={cfg_sha}",
                f"X5V6_VOCAB={VOCAB}", f"X5V6_CTX={CTX}", f"X5V6_EMU={int(emu)}", "all"] + (
                ["X5V6_PROBE=1"] if probe else [])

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
    pg.add_argument("--prompts", type=Path, nargs="+", help="one or more T64PRM01 C2K prompt files (equal length)")
    pg.add_argument("--prompt-text", action="append", help="encode with tokenizers, prefixing C2K BOS (ID 0); repeatable")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rom", choices=("emu", "sd"), help="optionally build a ROM")
    ap.add_argument("--mac-toolchain", action="store_true", help="build remotely on mac.local")
    ap.add_argument("--inst", type=Path, default=INST, help="native libdragon prefix")
    ap.add_argument("--sd-base-lba", type=int, help="required for physical ROM, matching raw table placement")
    ap.add_argument("--probe", action="store_true",
                    help="emit per-stage state CRCs over the debug channel and skip Engram on prompt 3")
    a = ap.parse_args()
    if a.rom == "sd" and a.sd_base_lba is None:
        ap.error("--rom sd requires the raw Engram table starting LBA")
    a.export, a.out = a.export.resolve(), a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    base_lba = 8192 if a.sd_base_lba is None else a.sd_base_lba
    m = check_export(a.export, a.tokenizer, base_lba)
    if a.prompt_text is not None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(a.tokenizer))
        a.prompts = []
        for i, text in enumerate(a.prompt_text):
            ids = [0] + tok.encode(text).ids
            p = a.out / f"c2k-prompt-{i}-20261210.bin"
            p.write_bytes(struct.pack(f">8sIII{len(ids)}H", b"T64PRM01", 1, 1, len(ids), *ids))
            a.prompts.append(p)
    a.prompts = [p.resolve() for p in a.prompts]
    prompts, prompt_len = read_prompts(a.prompts)
    header, tables = layout(m, base_lba)
    cfg_sha = hashlib.sha256(json.dumps(m["config"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source, work = stage_source(a.out, a.export, prompt_blob(prompts), header, a.rom == "emu", probe=a.probe)
    decoded = run_oracle(source, work, a.export, a.prompts, probe=a.probe)
    print(f"HOST integer oracle: {sum(map(len, decoded))} output IDs across {len(decoded)} prompts", flush=True)
    receipt = dict(config_sha256=cfg_sha, manifest_sha256=digest(a.export / "manifest.json"),
                   tokenizer_sha256=TOK_SHA, prompt_sha256=[digest(p) for p in a.prompts],
                   prompts=[dict(path=str(p), ids=ids) for p, ids in zip(a.prompts, prompts)],
                   prompt_len=prompt_len, ctx=CTX, decode_tokens=DECODE, decode=decoded,
                   rom_mode=a.rom, sd_base_lba=base_lba,
                   probe=dict(enabled=a.probe, engram_off_prompt=PROBE_ENGRAM_OFF_PROMPT if a.probe else None,
                              host_stage_logs=([str(a.out / f"c2k-host-oracle-20261210-p{p}.probe.log")
                                                for p in range(len(a.prompts))] if a.probe else [])))
    if a.rom == "emu":
        receipt["replay_unique_sectors"] = pack_sector_replay(
            a.export, work, prompts, [[r["token_id"] for r in rows] for rows in decoded], tables)
    dest = a.out / "c2k-runtime-build-receipt-20261210.json"
    write_json(dest, receipt)
    if a.rom:
        rom = build_rom(source, work, a.inst, cfg_sha, a.rom == "emu", a.mac_toolchain, probe=a.probe)
        receipt.update(rom=str(rom), rom_bytes=rom.stat().st_size, rom_sha256=digest(rom))
        write_json(dest, receipt)
        print(rom)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
