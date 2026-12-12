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
from scripts import c2k_rsp_resident  # noqa: E402
from scripts import cdb3_rom_layout as romlayout  # noqa: E402
from scripts import check_icache_alias as icache  # noqa: E402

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


def stage_source(out: Path, export: Path, prompts_blob: bytes, header: str, emu: bool, opt: dict,
                 probe: bool = False) -> tuple[Path, Path]:
    source, work = out / "source", out / "build"
    fsroot = work / "obj/fsroot"
    fsroot.mkdir(parents=True, exist_ok=True)
    ovl = opt["overlap_attn"] or opt["overlap_ffn"]
    hashes = b.staged_source(source, moe_e=MOE_E, cdb3=True, vocab=VOCAB, ctx=CTX,
                             cdb3_ovl=ovl, cdb3_ovl_ffn=opt["overlap_ffn"], align_quantizer=ovl or opt["pi_fast"])
    cdir = source / b.CORE
    if probe:
        core_path = cdir / "e2e_core.c"
        core_path.write_text(patch_probe_core(core_path.read_text()))
        hashes["probe:patched_e2e_core.c"] = digest(core_path)
    if emu and not opt["pi_fast"]:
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
    (cdir / "main.c").write_bytes(b.staged_main_bytes(vi_off=False, a2=True, emu=True,
                                                       pi_fast=opt["pi_fast"], cdb3_ovl=ovl))
    if opt["profile"]:  # EMU sampling profiler: a timer interrupt histograms EPC over the decode tokens' wall window
        (cdir / "x5v6_prof.h").write_bytes((ROOT / b.OWN / "x5v6_prof.h").read_bytes())
        text = (cdir / "main.c").read_text()
        for before, after in (
                ("static bool cdb3_generate(", '#include "x5v6_prof.h"\nstatic bool cdb3_generate('),
                ("        uint32_t t = TICKS_READ();\n        if (!chain_quiesce()) return false;\n",
                 "        x5prof_init(); x5prof_on = i + 1 >= prefix;\n"
                 "        uint32_t t = TICKS_READ();\n        if (!chain_quiesce()) return false;\n"),
                ("        uint32_t wall = TICKS_READ() - t;\n", "        uint32_t wall = TICKS_READ() - t; x5prof_on = 0;\n"),
                ('    cdb3_log("T64BENCH,CDB3_MAP', '    x5prof_dump(prompt_index, n);\n    cdb3_log("T64BENCH,CDB3_MAP')):
            if text.count(before) != 1:
                raise ValueError(f"profiler anchor drift: {before!r}")
            text = text.replace(before, after)
        (cdir / "main.c").write_text(text)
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


def stage_fast(source: Path, out: Path, opt: dict) -> None:
    """--cpu-fast: patch the staged ROM sources. Runs AFTER run_oracle, so the oracle is compiled from the unpatched
    code and stays an independent check of these changes."""
    cdir, kernels = source / b.CORE, source / "benchmarks/n64/kernels"
    edits = {kernels / "t64_kernels.h": [] if not opt["cpu_fast"] else [
        ("#include <stdint.h>\n", "#include <stdint.h>\n#include <math.h>\n"
         "/* round.w.s always rounds to nearest even, the mode lrintf() runs in. Inputs are finite and below 2^31. */\n"
         "static inline int32_t t64_round_ne(float x) {\n    union { float f; int32_t i; } w;\n"
         "    __asm__(\"round.w.s %0,%1\" : \"=f\"(w.f) : \"f\"(x));\n    return w.i;\n}\n"
         "#define lrintf(x) t64_round_ne(x)\n")]}
    if opt["fast_exp"]:
        (kernels / "x5v6_expf.h").write_bytes((ROOT / b.OWN / "x5v6_expf.h").read_bytes())
        edits[kernels / "t64_kernels.h"] += [("static inline float t64_expf(float x) {\n",
            '#include "x5v6_expf.h"\nstatic inline float t64_expf(float x) {\n    return x5v6_expf(x);\n}\n'
            "static inline __attribute__((unused)) float t64_expf_old(float x) {\n")]
    if opt["cpu_fast"] >= 2:
        (cdir / "x5v6_cdb3_fast.h").write_bytes((ROOT / b.OWN / "x5v6_cdb3_fast.h").read_bytes())
        norms = "    for (unsigned d = 0; d < E_D; ++d) m->attn_norm[global_layer][d]"
        edits[cdir / "main.c"] = [
            ("static bool map_stream_layer(", "static bool c3f_norms_ready;   /* this prompt already decoded every norm and "
             "step embedding */\nstatic bool map_stream_layer("),
            (norms, "    if (c3f_norms_ready) {\n        q = p + align64((size_t)(q - p) + E_D * 4);\n"
             "        q = p + align64((size_t)(q - p) + E_D * 4);\n"
             "        for (unsigned r = 0; r < LOOPS_PER_GROUP; ++r) q = p + align64((size_t)(q - p) + E_D * 4);\n"
             "        goto c3f_norms_done;\n    }\n" + norms),
            ("    size_t record_end = (size_t)(q - p);\n", "c3f_norms_done:;\n    size_t record_end = (size_t)(q - p);\n"),
            ("static bool cdb3_generate(", '#include "x5v6_cdb3_fast.h"\nstatic bool cdb3_generate('),
            ("int token = e_step(&model, &state, &rsp_backend, input, logits);", "int token = c3f_step(input, logits);")]
    if opt["cpu_fast"] >= 3 and opt.get("rsp_residency", "baseline") == "baseline":
        # The resident assembler defines its own equivalent active tile loop.
        edits[cdir / "rsp_attention_kv.S"] = [
            (" li s6,32\n ctc2", " addiu s6,a3,7\n srl s6,s6,3\n move k0,s6\n li k1,KO\n ctc2"),
            (" li t9,32\n subu t9,t9,s6\n sll t9,5\n addiu t9,KO\n", " move t9,k1\n addiu k1,k1,32\n"),
            (" li s4,KO\n li t0,1023\n", " li s4,KO\n sll t0,k0,5\n addiu t0,t0,-1\n"),
            (" li s6,16\n ctc2", " addiu s6,a3,15\n srl s6,s6,4\n li k1,VA\n ctc2"),
            (" li t0,16\n subu t0,t0,s6\n sll t0,5\n addiu t0,VA\n", " move t0,k1\n addiu k1,k1,32\n")]
    for path, pairs in edits.items():
        text = path.read_text()
        for before, after in pairs:
            if text.count(before) != 1:
                raise ValueError(f"cpu-fast anchor drift in {path.name}: {before!r}")
            text = text.replace(before, after)
        path.write_text(text)
    write_json(out / "c2k-cpu-fast-hashes-20261210.json", {str(p.relative_to(source)): digest(p) for p in edits})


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
              opt: dict | None = None, *, probe: bool = False, rsp_residency: str = "baseline",
              extra_make: tuple[str, ...] = ()) -> Path:
    tag = "emu" if emu else "sd"
    # The two isolated EMU microprograms use no cart weights and no CDB3 runtime.
    isolated = rsp_residency in ("attn-parity", "swap-probe")
    if isolated and (not emu or opt is not None or extra_make != ("DFS_FILES=probe.txt",)):
        raise ValueError("isolated RSP probe cannot reuse CDB3 optimizer or SD settings")
    if opt is None and not isolated:
        raise ValueError("production CDB3 requires the selected PI and execution settings")
    if not isolated and extra_make:
        raise ValueError("use explicit CDB3 options")
    if isolated:
        opt = dict(pi_fast=False, overlap_attn=False, overlap_ffn=False, cpu_fast=0, fast_exp=False)
    assert opt is not None
    if opt["pi_fast"] and opt.get("pi_pwd") not in (3, 4):
        raise ValueError("missing E3fix or stock PWD")
    mode = opt.get("rsp_residency", rsp_residency)
    flags = ((["X5V6_PI_FAST=1", f"T64_PI_PWD={opt['pi_pwd']}"] if opt["pi_fast"] else [])
             + (["X5V6_CDB3_OVL_ATTN=1"] if opt["overlap_attn"] else [])
             + (["X5V6_CDB3_OVL_FFN=1", f"X5V6_CDB3_FFN_CHUNK={opt['ffn_chunk_rows']}"] if opt["overlap_ffn"] else [])
             + ([f"X5V6_CDB3_FAST={opt['cpu_fast']}"] if opt["cpu_fast"] else []))
    suffix = ((f"-pf{opt['pi_pwd']}" if opt["pi_fast"] else "") + ("-oa" if opt["overlap_attn"] else "")
              + (f"-of{opt['ffn_chunk_rows']}" if opt["overlap_ffn"] else "") + (f"-cf{opt['cpu_fast']}" if opt["cpu_fast"] else "") + ("-xe" if opt["fast_exp"] else ""))
    build_id = f"t64rom1:cdb3g5l2moe10f704:{tag}{suffix}"
    if mode != "baseline":
        build_id += f"-rsp-{mode}"

    def cmd(src: Path) -> list[str]:
        return ["make", "-B", "-j4", "-f", str(src / b.CORE / "Makefile"),
                f"PROJECT_ROOT={src}", "BUILD_DIR=obj", f"ROM_BUILD_ID={build_id}",
                f"T64_SOURCE_SHA={cfg_sha[:12]}", "X5V6_PROD=0", "X5V6_STATUS_SMALL=1",
                f"X5V6_F={F}", "X5V6_D=512", f"X5V6_G={GROUPS}", f"X5V6_R={LOOPS}",
                "X5V6_ENGRAM_REAL=" + ("0" if emu else "1"), f"X5V6_MOE_E={MOE_E}", f"X5V6_MOE_EXPERT={MOE_EXPERT}",
                "X5V6_MOE_ROUTER_GEMV=0", "X5V6_SD_BRAM=0", "X5V6_RDRAM_LIMIT=8357228",
                "X5V6_A2=1", "X5V6_CDB3=1", f"X5V6_CDB3_CONFIG_SHA={cfg_sha}",
                f"X5V6_VOCAB={VOCAB}", f"X5V6_CTX={CTX}", f"X5V6_EMU={int(emu)}", *flags, *extra_make, "all"] + (
                ["X5V6_PROBE=1"] if probe else [])

    rom_path = work / "e2e_decoder_v1.z64"
    if remote:
        host_info = subprocess.check_output(SSH + ["hostname; uname -s"], text=True).splitlines()
        if len(host_info) != 2 or host_info[1] != "Darwin" or not host_info[0].startswith("mac."):
            raise RuntimeError(f"unexpected Mac Pro build host: {host_info}")
        job = Path(subprocess.check_output(SSH + [
            "mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/t64-cdb3-20261210.XXXXXXXX"], text=True).strip())
        subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=5", str(source), f"mac.local:{job}/"], check=True)
        subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=5", "--relative", "./obj/fsroot/", f"mac.local:{job}/build/"],
                       cwd=work, check=True)
        env = "N64_INST=" + shlex.quote(str(inst)) + " PATH=" + shlex.quote(str(inst / "bin")) + ':"$PATH"'
        run = f"cd {shlex.quote(str(job / 'build'))} && {env} {shlex.join(cmd(job / 'source'))}"
        subprocess.run(SSH + [run], check=True)
        subprocess.run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-q", f"mac.local:{job}/build/e2e_decoder_v1.z64", str(rom_path)], check=True)
        subprocess.run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-q", f"mac.local:{job}/build/obj/e2e_decoder_v1.elf",
                        str(work.parent / f"c2k-cdb3-{tag}-20261210.elf")], check=True)
    else:
        env = dict(os.environ, N64_INST=str(inst), PATH=str(inst / "bin") + os.pathsep + os.environ["PATH"])
        subprocess.run(cmd(source), cwd=work, env=env, check=True)
        shutil.copyfile(work / "obj/e2e_decoder_v1.elf", work.parent / f"c2k-cdb3-{tag}-20261210.elf")
    if flags:  # an unlucky code layout costs more than these switches save, so refuse it
        pairs = [(f, "lrintf") for f in ("t64_quantize_act", "t64_norm_quant", "t64_kv_store")]
        if opt["overlap_attn"]:
            pairs += [("w7_softmax_head", "lrintf"), ("w7_softmax_head", "e_expf"), ("e_expf", "lrintf")]
        if opt["cpu_fast"]:  # lrintf is inline now; from level 2 the hot loops are the c3f_ functions, which make no calls
            pairs = [("w7_softmax_head", "e_expf")] if opt["cpu_fast"] == 1 else [
                ("c3f_codes", "c3f_softmax"), ("c3f_codes", "c3f_swiglu"), ("c3f_softmax", "c3f_swiglu"),
                ("c3f_wait", "c3f_job_step"), ("c3f_wait", "rspq_syncpoint_check"), ("c3f_job_step", "rspq_syncpoint_check")]
        alias = icache.run(work.parent / f"c2k-cdb3-{tag}-20261210.elf", pairs, nm="nm")
        if alias["any_overlap"]:
            raise ValueError(f"I-cache alias in a hot pair: {[r['pair'] for r in alias['results'] if r['overlap']]}")
    image = bytearray(rom_path.read_bytes())
    if image[:4] != bytes.fromhex("80371240") or build_id.encode() not in image:
        raise ValueError("native build produced an unexpected ROM")
    if len(image) >= b.base.SC64_CART_SIZE:
        raise ValueError(f"ROM uses {len(image)} B, exceeds the SC64 cart limit")
    if not isolated:
        print("cart layout:", json.dumps(romlayout.check_rom(bytes(image), work / "obj/fsroot")), flush=True)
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
    ap.add_argument("--pi-fast", action=argparse.BooleanOptionalAction, default=True,
                    help="use the selected cart profile in weight windows (default on)")
    ap.add_argument("--pi-pwd", type=int, choices=(3,4), default=3,
                    help="DOM1 PWD. 3 requires E3fix-ceea59df, 4 is the stock control")
    ap.add_argument("--overlap-attn", action="store_true", help="run attention softmax on the CPU while the RSP works")
    ap.add_argument("--overlap-ffn", action="store_true", help="run FFN SwiGLU row chunks on the CPU while the RSP works")
    ap.add_argument("--ffn-chunk-rows", type=int, choices=(64, 128, 192, 256, 320), default=128, help="rows per FFN chunk")
    ap.add_argument("--profile", action="store_true", help="EMU only: sample the program counter during decode tokens")
    ap.add_argument("--rsp-residency", choices=("baseline", *c2k_rsp_resident.MODES), default="baseline",
                    help="pack the three hot RSP workers into one IMEM image")
    ap.add_argument("--fast-exp", action="store_true", help="bit-exact faster exp (x5v6_expf.h); implied by --cpu-fast 6")
    ap.add_argument("--cpu-fast", type=int, choices=range(7), default=0, metavar="LEVEL",
                    help="fast CPU decode step, levels 1-6 (x5v6_cdb3_fast.h); needs --overlap-attn and --overlap-ffn")
    a = ap.parse_args()
    opt = dict(pi_fast=a.pi_fast, pi_pwd=a.pi_pwd,
               gateware_required=("E3fix-ceea59df" if a.pi_pwd==3 else "stock") if a.pi_fast else None, overlap_attn=a.overlap_attn, overlap_ffn=a.overlap_ffn, ffn_chunk_rows=a.ffn_chunk_rows,
               profile=a.profile, cpu_fast=a.cpu_fast,
               fast_exp=a.fast_exp or a.cpu_fast >= 6)
    if a.rsp_residency != "baseline":
        opt["rsp_residency"] = a.rsp_residency
    if (a.overlap_attn or a.overlap_ffn) and a.rsp_residency not in ("baseline","paired"):
        ap.error("overlap uses the baseline or paired command layout")
    if a.probe and a.cpu_fast >= 2:
        ap.error("stage CRCs use the original e_step, choose --cpu-fast 0 or 1 for --probe")
    if a.cpu_fast and not (a.overlap_attn and a.overlap_ffn):
        ap.error("--cpu-fast needs --overlap-attn and --overlap-ffn")
    if a.profile and a.rom != "emu":
        ap.error("--profile is for --rom emu only")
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
    source, work = stage_source(a.out, a.export, prompt_blob(prompts), header, a.rom == "emu", opt, probe=a.probe)
    decoded = run_oracle(source, work, a.export, a.prompts, probe=a.probe)
    print(f"HOST integer oracle: {sum(map(len, decoded))} output IDs across {len(decoded)} prompts", flush=True)
    receipt = dict(config_sha256=cfg_sha, manifest_sha256=digest(a.export / "manifest.json"),
                   tokenizer_sha256=TOK_SHA, prompt_sha256=[digest(p) for p in a.prompts],
                   prompts=[dict(path=str(p), ids=ids) for p, ids in zip(a.prompts, prompts)],
                   prompt_len=prompt_len, ctx=CTX, decode_tokens=DECODE, decode=decoded,
                   rom_mode=a.rom, sd_base_lba=base_lba, speed_options=opt,
                   probe=dict(enabled=a.probe, engram_off_prompt=PROBE_ENGRAM_OFF_PROMPT if a.probe else None,
                              host_stage_logs=([str(a.out / f"c2k-host-oracle-20261210-p{p}.probe.log")
                                                for p in range(len(a.prompts))] if a.probe else [])))
    if a.cpu_fast or opt["fast_exp"]:
        stage_fast(source, a.out, opt)
    if a.rsp_residency != "baseline":
        cdir = source / b.CORE
        if a.overlap_attn or a.overlap_ffn:
            c2k_rsp_resident.stage_overlap(cdir, ffn=a.overlap_ffn)
        else:
            c2k_rsp_resident.stage(cdir, a.rsp_residency)
        write_json(a.out / "c2k-rsp-resident-stage-hashes-20261210.json",
                   {p.name: digest(p) for p in cdir.iterdir() if p.is_file()})
    if a.rom == "emu":
        receipt["replay_unique_sectors"] = pack_sector_replay(
            a.export, work, prompts, [[r["token_id"] for r in rows] for rows in decoded], tables)
    dest = a.out / "c2k-runtime-build-receipt-20261210.json"
    write_json(dest, receipt)
    if a.rom:
        receipt["last_core_gap"] = romlayout.pad_last_core(work / "obj/fsroot")   # after the oracle and every other file
        rom = build_rom(source, work, a.inst, cfg_sha, a.rom == "emu", a.mac_toolchain, opt, probe=a.probe)
        receipt.update(rom=str(rom), rom_bytes=rom.stat().st_size, rom_sha256=digest(rom))
        write_json(dest, receipt)
        print(rom)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
