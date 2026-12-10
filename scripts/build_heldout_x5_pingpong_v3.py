#!/usr/bin/env python3
"""Build the held-out X5 3x2 (cheap-cache / ring-prefetch) ROM and strict host oracles; never touches HIL."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/t64q1")
GROUPS, LAYERS_PER_GROUP, LOOPS_PER_GROUP = 3, 2, 2
CASE_IDS = ("ctrl_resident", "x5g3", "x5g3_cr", "x5g3_ring_cr")
CORE = "benchmarks/n64/e2e_decoder_v1/"
N64 = "benchmarks/n64/"
KERNEL = N64 + "kernels/"
SOL5 = N64 + "sol5_pipeline_v1/"
OWN = N64 + "heldout_x5_pingpong_v3/"
KERNELS = ["t64_kernels.h", "gemv_i4.c", "norm_quant.c", "swiglu.c", "rope.c", "attn_gqa.c",
           "head_argmax.c", "kv_store.c", "utils.c"]
ENTRY_MATS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
D_MODEL = 512   # model width; set_d_model() retargets (attention q/o inner width stays 512)
MAT_SHAPE = {"wq": (512, 512), "wk": (128, 512), "wv": (128, 512), "wo": (512, 512),
             "wg": (1024, 512), "wu": (1024, 512), "wd": (512, 1024)}


def set_d_model(d: int) -> None:
    global D_MODEL
    f = MAT_SHAPE["wg"][0]
    D_MODEL = d
    MAT_SHAPE.update(wq=(512, d), wk=(128, d), wv=(128, d), wo=(d, 512), wg=(f, d), wu=(f, d), wd=(d, f))
HEADER_BYTES = 1024
ALIGN = 64
RDRAM_LIMIT = 7_597_480
SC64_ROM_BASE, SC64_CART_SIZE = 0x10000000, 0x03FE0000


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def align(n: int, boundary: int = ALIGN) -> int:
    return (n + boundary - 1) & ~(boundary - 1)


def rand_mat(rng: np.random.Generator, rows: int, cols: int, std: float) -> tuple[bytes, bytes]:
    w = rng.normal(0.0, std, (rows, cols)).astype(np.float32)
    tile = w.reshape(rows // 8, 8, cols // 64, 64).transpose(0, 2, 1, 3)
    scale = np.maximum(np.abs(tile).max(axis=(-2, -1), keepdims=True) / np.float32(7.0), np.float32(1e-8))
    codes = np.clip(np.rint(tile / scale), -8, 7).transpose(0, 2, 1, 3).reshape(rows, cols).astype(np.int8)
    q15 = np.rint(scale.squeeze(-1).squeeze(-1).astype(np.float64) * 32768.0).astype(np.int64)
    if q15.min() < 1 or q15.max() > 32767:
        raise ValueError("random INT4 scale outside signed Q0.15")
    from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles
    return pack_tiles(codes, q15)


def f32be(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype=np.float32).astype(">f4").tobytes()


def sections_for_seed(seed: int, layers: int, loops_by_group: list[int], *, shared: dict[str, bytes] | None = None,
                            vocab: int = 8192, ctx: int = 128) -> dict[str, bytes]:
    if vocab not in (8192, 16384) or ctx not in (128, 256):
        raise ValueError("vocab/ctx knobs are frozen at 8192/16384 and 128/256")
    rng = np.random.default_rng(seed)
    sections: dict[str, bytes] = {}
    for layer in range(layers):
        for name, (rows, cols) in MAT_SHAPE.items():
            code, scale = rand_mat(rng, rows, cols, 0.5 / np.sqrt(cols))
            sections[f"L{layer}.{name}.codes"] = code
            sections[f"L{layer}.{name}.scales"] = scale
    if shared:
        sections["emb.codes"] = shared["emb.codes"]
        sections["emb.scales"] = shared["emb.scales"]
        sections["final_norm"] = shared["final_norm"]
        sections["rope_cos"] = shared["rope_cos"]
        sections["rope_sin"] = shared["rope_sin"]
    else:
        code, scale = rand_mat(rng, 8192, D_MODEL, 0.1)
        if vocab != 8192:
            extra_rng = np.random.default_rng(seed + 101)
            ecode, escale = rand_mat(extra_rng, vocab - 8192, D_MODEL, 0.1)
            code, scale = code + ecode, scale + escale
        sections["emb.codes"], sections["emb.scales"] = code, scale
        sections["final_norm"] = f32be(1.0 + 0.1 * rng.normal(size=D_MODEL))
        pos = np.arange(ctx, dtype=np.float64)[:, None]
        inv = 10000.0 ** (-np.arange(32, dtype=np.float64) / 32.0)[None, :]
        sections["rope_cos"], sections["rope_sin"] = f32be(np.cos(pos * inv)), f32be(np.sin(pos * inv))
    sections["attn_norm"] = f32be(1.0 + 0.1 * rng.normal(size=(layers, D_MODEL)))
    sections["ffn_norm"] = f32be(1.0 + 0.1 * rng.normal(size=(layers, D_MODEL)))
    total_steps = 3 * sum(loops_by_group)
    sections["step_embed"] = f32be(0.1 * rng.normal(size=(total_steps, D_MODEL)))
    return sections


def make_t64_blob(sections: dict[str, bytes], layers: int) -> bytes:
    names = [f"L{l}.{m}.{part}" for l in range(layers) for m in ENTRY_MATS for part in ("codes", "scales")]
    names += ["emb.codes", "emb.scales", "attn_norm", "ffn_norm", "final_norm", "step_embed", "rope_cos", "rope_sin"]
    if any(n not in sections for n in names):
        raise ValueError("incomplete T64E2E01 section set")
    head_size = max(HEADER_BYTES, align(16 + 8 * len(names), ALIGN))
    payload = bytearray(); table = []; off = head_size
    for name in names:
        data = sections[name]; pad = align(off) - off
        payload.extend(b"\0" * pad); off += pad
        table.append((off, len(data))); payload.extend(data); off += len(data)
    header = bytearray(b"T64E2E01" + struct.pack(">II", len(names), 0))
    for entry in table: header.extend(struct.pack(">II", *entry))
    header.extend(b"\0" * (head_size - len(header)))
    return bytes(header + payload)


def make_resident_blob(sections: dict[str, bytes]) -> bytes:
    names = ["emb.codes", "emb.scales", "final_norm", "rope_cos", "rope_sin"]
    header_size = 64; table = []; payload = bytearray(); off = header_size
    for name in names:
        data = sections[name]; pad = align(off) - off
        payload.extend(b"\0" * pad); off += pad
        table.append((off, len(data))); payload.extend(data); off += len(data)
    header = bytearray(b"T64X5R01" + struct.pack(">II", len(names), 0))
    for entry in table: header.extend(struct.pack(">II", *entry))
    header.extend(b"\0" * (header_size - len(header)))
    return bytes(header + payload)


def make_group_blob(sections: dict[str, bytes], group: int) -> bytes:
    records = []
    for layer in range(LAYERS_PER_GROUP):
        global_layer = group * LAYERS_PER_GROUP + layer
        rec = bytearray()
        for name, (rows, cols) in MAT_SHAPE.items():
            for part in ("codes", "scales"):
                data = sections[f"L{global_layer}.{name}.{part}"]
                rec.extend(b"\0" * (align(len(rec)) - len(rec))); rec.extend(data)
        for name in ("attn_norm", "ffn_norm"):
            floats = sections[name][global_layer * D_MODEL * 4:(global_layer + 1) * D_MODEL * 4]
            rec.extend(b"\0" * (align(len(rec)) - len(rec))); rec.extend(floats)
        step_start = group * LOOPS_PER_GROUP * LAYERS_PER_GROUP + layer
        for r in range(LOOPS_PER_GROUP):
            idx = step_start + r * LAYERS_PER_GROUP
            floats = sections["step_embed"][idx * D_MODEL * 4:(idx + 1) * D_MODEL * 4]
            rec.extend(b"\0" * (align(len(rec)) - len(rec))); rec.extend(floats)
        rec.extend(b"\0" * (align(len(rec)) - len(rec)))
        records.append(bytes(rec))
    header_size = 64; offsets=[]; pos=header_size
    for rec in records:
        pos = align(pos); offsets.append((pos, len(rec))); pos += len(rec)
    body = bytearray(b"\0" * (offsets[0][0] - header_size))
    for i, rec in enumerate(records):
        if len(body) + header_size < offsets[i][0]: body.extend(b"\0" * (offsets[i][0] - header_size - len(body)))
        body.extend(rec)
    header = bytearray(b"T64X5G02" + struct.pack(">II", LAYERS_PER_GROUP, 0))
    for entry in offsets: header.extend(struct.pack(">II", *entry))
    header.extend(b"\0" * (header_size - len(header)))
    return bytes(header + body)


def repeated_prompt(prompts_path: Path, vocab: int = 8192) -> tuple[bytes, list[int]]:
    data = json.loads(prompts_path.read_text())
    prompts = data.get("prompts", [])
    if not prompts or not prompts[0].get("ids"):
        raise ValueError("base prompt file has no first prompt")
    src = [int(x) for x in prompts[0]["ids"]]
    ids = (src * ((128 + len(src) - 1) // len(src)))[:128]
    if any(x < 0 or x >= vocab for x in ids):
        raise ValueError("base prompt token is outside vocab")
    body = b"".join(struct.pack(">H", token) for token in ids)
    return b"T64PRM01" + struct.pack(">II", 1, 1) + struct.pack(">I", 128) + body, ids


def patch_header(src: str) -> str:  # SOL5's pinned pre-Engram base ABI
    old_shape = "E_LAYERS = 3, E_LOOPS = E_LOOPS_CFG, E_STEPS = 3 * E_LOOPS_CFG"
    if src.count(old_shape) != 1: raise ValueError("pinned SOL5 header shape changed")
    src = src.replace(old_shape, "E_LAYERS = 6, E_LOOPS = E_LOOPS_CFG, E_STEPS = 3 * E_LOOPS_CFG")
    old_model = "typedef struct {\n    e_mat w[E_LAYERS][E_NMAT];"
    new_model = "typedef struct {\n    unsigned n_layers, n_groups, loops_per_group[3];\n    bool is_streamed;\n    e_mat w[E_LAYERS][E_NMAT];"
    if src.count(old_model) != 1: raise ValueError("pinned SOL5 e_model declaration changed")
    src = src.replace(old_model, new_model)
    old_be = "    void (*sync_out)(void *ctx, const void *ptr, size_t bytes);\n} e_backend;"
    new_be = ("    void (*sync_out)(void *ctx, const void *ptr, size_t bytes);\n"
              "    bool (*stream_group)(void *ctx, e_model *model, unsigned group);\n"
              "    bool (*prepare_layer)(void *ctx, e_model *model, unsigned group, unsigned layer);\n"
              "    bool (*token_end)(void *ctx, e_model *model);\n} e_backend;")
    if src.count(old_be) != 1: raise ValueError("pinned SOL5 e_backend declaration changed")
    return src.replace(old_be, new_be)


def patch_core(src: str) -> str:  # dynamic group loader/scheduler for the 8e73370 SOL5 core
    old_enum = "enum { N_ENTRIES = E_LAYERS * E_NMAT * 2 + 8 };"
    if src.count(old_enum) != 1: raise ValueError("pinned SOL5 entry-count declaration changed")
    src = src.replace(old_enum, "enum { MAX_N_ENTRIES = 6 * E_NMAT * 2 + 8 };")
    old_parse = """    if (len < 1024 || memcmp(b, \"T64E2E01\", 8) != 0 || rd32(b + 8) != N_ENTRIES) return false;
    uint32_t off[N_ENTRIES], sz[N_ENTRIES];
    for (unsigned i = 0; i < N_ENTRIES; i++) {"""
    new_parse = """    unsigned n_ent = rd32(b + 8);
    bool magic = memcmp(b, \"T64E2E01\", 8) == 0;
    if (len < 1024 || !magic || (n_ent != 3 * E_NMAT * 2 + 8 && n_ent != 6 * E_NMAT * 2 + 8)) return false;
    unsigned layers = n_ent == 3 * E_NMAT * 2 + 8 ? 3 : 6;
    m->n_layers = layers; m->n_groups = layers == 6 ? 3 : 1;
    m->loops_per_group[0] = layers == 6 ? 2 : 4; m->loops_per_group[1] = 2; m->loops_per_group[2] = 2; m->is_streamed = false;
    uint32_t off[MAX_N_ENTRIES], sz[MAX_N_ENTRIES];
    for (unsigned i = 0; i < n_ent; i++) {"""
    if src.count(old_parse) != 1: raise ValueError("pinned SOL5 loader parse changed")
    src = src.replace(old_parse, new_parse)
    old_loop = "    for (unsigned l = 0; l < E_LAYERS; l++)\n        for (unsigned k = 0; k < E_NMAT; k++) {"
    if src.count(old_loop) != 1: raise ValueError("pinned SOL5 layer loader changed")
    src = src.replace(old_loop, "    for (unsigned l = 0; l < m->n_layers; l++)\n        for (unsigned k = 0; k < E_NMAT; k++) {")
    for name in ("attn_norm", "ffn_norm"):
        old = f"{{m->{name}, E_LAYERS * E_D}}"
        if src.count(old) != 1: raise ValueError(f"pinned SOL5 {name} table changed")
        src = src.replace(old, f"{{m->{name}, m->n_layers * E_D}}")
    start = src.index("int e_step(")
    end = src.index("    s->pos++;", start)
    seg = src[start:end]
    old_sched = """    for (unsigned r = 0; r < E_LOOPS; r++)
        for (unsigned l = 0; l < E_LAYERS; l++) {
            const e_mat *W = m->w[l];
            const float *se = m->step_embed[r * 3 + l];"""
    new_sched = """    unsigned step_base = 0;
    unsigned layers_per_group = m->n_layers / m->n_groups;
    for (unsigned g = 0; g < m->n_groups; ++g) {
        if (m->is_streamed && be->stream_group && !be->stream_group(be->ctx, (e_model *)m, g)) return -1;
        for (unsigned r = 0; r < m->loops_per_group[g]; r++)
        for (unsigned l = 0; l < layers_per_group; l++) {
            unsigned layer = g * layers_per_group + l;
            if (m->is_streamed && be->prepare_layer && !be->prepare_layer(be->ctx, (e_model *)m, g, l)) return -1;
            const e_mat *W = m->w[layer];
            const float *se = m->step_embed[step_base + r * layers_per_group + l];"""
    if seg.count(old_sched) != 1: raise ValueError("pinned SOL5 grouped step boundary changed")
    seg = seg.replace(old_sched, new_sched)
    for old, replacement in (("m->attn_norm[l]", "m->attn_norm[layer]"),
                             ("m->ffn_norm[l]", "m->ffn_norm[layer]"),
                             ("store_kv(s, be, l)", "store_kv(s, be, layer)"),
                             ("attention(s, be, l)", "attention(s, be, layer)")):
        seg = seg.replace(old, replacement)
    end_loop = "        }\n"
    if not seg.endswith(end_loop): raise ValueError("pinned SOL5 e_step loop terminator changed")
    seg = seg[:-len(end_loop)] + ("        }\n        step_base += m->loops_per_group[g] * layers_per_group;\n    }\n"
                                  "    if (m->is_streamed && be->token_end && !be->token_end(be->ctx, (e_model *)m)) return -1;\n")
    return src[:start] + seg + src[end:]


def c_string(value: str) -> str:
    return json.dumps(value)


def generate_inputs(seed: int, prompts_path: Path, vocab: int = 8192, ctx: int = 128) -> dict[str, Any]:
    # Group A is exactly the control's three-layer core; group B is independent and distinct.
    a = sections_for_seed(seed, 3, [4], vocab=vocab, ctx=ctx)
    rng = np.random.default_rng(seed + 1)
    b_layers: dict[str, bytes] = {}
    for layer in range(3):
        for name, (rows, cols) in MAT_SHAPE.items():
            code, scale = rand_mat(rng, rows, cols, 0.5 / np.sqrt(cols))
            b_layers[f"L{layer}.{name}.codes"] = code
            b_layers[f"L{layer}.{name}.scales"] = scale
    # X5's six per-layer norms and twelve step embeddings are drawn independently.
    x5 = dict(a)
    for layer in range(3):
        for name, (rows, cols) in MAT_SHAPE.items():
            x5[f"L{layer + 3}.{name}.codes"] = b_layers[f"L{layer}.{name}.codes"]
            x5[f"L{layer + 3}.{name}.scales"] = b_layers[f"L{layer}.{name}.scales"]
    x5["attn_norm"] = f32be(1.0 + 0.1 * rng.normal(size=(6, D_MODEL)))
    x5["ffn_norm"] = f32be(1.0 + 0.1 * rng.normal(size=(6, D_MODEL)))
    group_a_steps = np.frombuffer(a["step_embed"], dtype=">f4").reshape(12, D_MODEL)[:6]
    group_b_steps = 0.1 * rng.normal(size=(6, D_MODEL))
    x5["step_embed"] = f32be(np.concatenate([group_a_steps.astype(np.float32), group_b_steps.astype(np.float32)], axis=0))
    # Control reuses the first half of group A's recurrence embeddings, then gets two more deterministic loops.
    ctrl_extra = 0.1 * rng.normal(size=(6, D_MODEL))
    ctrl = dict(a); ctrl["step_embed"] = f32be(np.concatenate([group_a_steps.astype(np.float32), ctrl_extra.astype(np.float32)], axis=0))
    prompt_blob, ids = repeated_prompt(prompts_path, vocab=vocab)
    return {
        "control": make_t64_blob(ctrl, 3),
        "x5_full": make_t64_blob(x5, 6),
        "x5_resident": make_resident_blob(x5),
        "x5_core_a": make_group_blob(x5, 0),
        "x5_core_b": make_group_blob(x5, 1),
        "x5_core_c": make_group_blob(x5, 2),
        "prompts": prompt_blob,
        "prompt_ids": ids,
        "control_seed": seed,
        "x5_group_b_seed": seed + 1,
        "sections": {"control": ctrl, "x5": x5},
    }


def stage_sources(source: Path, ref: str) -> dict[str, str]:
    paths = [CORE + "e2e_core.h", CORE + "e2e_core.c"] + [KERNEL + n for n in KERNELS] + [
        SOL5 + "rsp_gemv_pipeline_cached_wait.S", KERNEL + "rsp_attention_kv.S",
        N64 + "hardware_telemetry.c", N64 + "hardware_telemetry.h", N64 + "sc64aux.c", N64 + "sc64aux.h",
        N64 + "crash_recovery.c", N64 + "crash_recovery.h", N64 + "rsp/gemv_i4.h",
    ]
    hashes: dict[str, str] = {}
    # Live: recovery + telemetry (4481f0b mirrors ERROR/STATUS lines to USB; timed code unchanged vs the pin).
    live_recovery = {N64 + name for name in ("crash_recovery.c", "crash_recovery.h", "sc64aux.c", "sc64aux.h",
                                             "hardware_telemetry.c")}
    for path in paths:
        data = ((ROOT / path).read_bytes() if path == SOL5 + "rsp_gemv_pipeline_cached_wait.S" or path in live_recovery
                else subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT))
        if path == CORE + "e2e_core.h": data = patch_header(data.decode()).encode()
        if path == CORE + "e2e_core.c":
            from scripts.build_sol5_pipeline_v1 import profile_core
            data = patch_core(profile_core(data.decode())).encode()
        dest_rel = path
        if path == SOL5 + "rsp_gemv_pipeline_cached_wait.S": dest_rel = CORE + "rsp_scaled_i4.S"
        if path == KERNEL + "rsp_attention_kv.S": dest_rel = CORE + "rsp_attention_kv.S"
        dest = source / dest_rel; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(data)
        hashes[path] = sha256(data)
    own_map = {
        OWN + "main.c": ROOT / OWN / "main.c",
        OWN + "Makefile": ROOT / OWN / "Makefile",
        OWN + "host_oracle.c": ROOT / OWN / "host_oracle.c",
        OWN + "x5_ring_sched.h": ROOT / OWN / "x5_ring_sched.h",
        N64 + "common/t64_status.c": ROOT / N64 / "common/t64_status.c",
        N64 + "common/t64_status.h": ROOT / N64 / "common/t64_status.h",
        N64 + "t64_rec.h": ROOT / N64 / "t64_rec.h",
        CORE + "sol5_video.h": ROOT / "benchmarks/n64/sol5_pipeline_v1/sol5_video.h",
    }
    for rel, path in own_map.items():
        data = path.read_bytes(); dest_rel = CORE + path.name if rel.startswith(OWN) or rel == CORE + "sol5_video.h" else rel
        dest = source / dest_rel; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(data)
        hashes[rel] = sha256(data)
    return hashes


def read_oracle(oracle_bin: Path, blob: bytes, prompts: bytes, case_name: str, case_dir: Path) -> dict[str, Any]:
    weights_path, prompt_path = case_dir / f"{case_name}_oracle_weights.bin", case_dir / "prompts.bin"
    weights_path.write_bytes(blob); prompt_path.write_bytes(prompts)
    cp = subprocess.run([str(oracle_bin), str(weights_path), str(prompt_path)], check=True, capture_output=True, text=True)
    parts = cp.stdout.strip().split()
    if len(parts) != 2: raise ValueError(f"host oracle returned malformed output: {cp.stdout!r}")
    return {"token_id": int(parts[0]), "logits_crc32": parts[1].lower()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True, help="visible NVM build directory; must not exist")
    ap.add_argument("--prompts", type=Path, default=PRIVATE / "e2e_L30_v1/prompts_v1.json")
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--reps", type=int, default=3, help="interleaved repetitions of the 3 cases per session (T64_X5_REPS)")
    ap.add_argument("--source-ref", default="8e73370")
    ap.add_argument("--n64-inst", type=Path, default=Path("/Users/tech/.local/share/n64-toolchain"))
    a = ap.parse_args()
    if a.reps < 1 or a.reps > 9: raise ValueError("--reps must be in 1..9")
    own_paths = [OWN, "scripts/build_heldout_x5_pingpong_v3.py", "scripts/run_heldout_x5_pingpong_v3_physical.py",
                 "experiments/t64_quality/verify_heldout_x5_pingpong_capture_v3.py",
                 "experiments/t64_quality/test_heldout_x5_pingpong_v3.py"] + sorted(
                     N64 + n for n in ("hardware_telemetry.c", "crash_recovery.c", "sc64aux.c"))
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--"] + own_paths, cwd=ROOT, text=True).strip()
    if dirty: raise RuntimeError("refusing to build from dirty or untracked sources; commit first:\n" + dirty)
    ref = subprocess.check_output(["git", "rev-parse", f"{a.source_ref}^{{commit}}"], cwd=ROOT, text=True).strip()
    out = a.output.expanduser()
    out.mkdir(parents=True, exist_ok=False)
    source, work, oracle_dir = out / "source", out / "build", out / "oracle"
    source.mkdir(); work.mkdir(); oracle_dir.mkdir()
    inputs = generate_inputs(a.seed, a.prompts)
    fsroot = work / "obj/fsroot"; fsroot.mkdir(parents=True)
    (fsroot / "weights.bin").write_bytes(inputs["control"])
    (fsroot / "x5_resident.bin").write_bytes(inputs["x5_resident"])
    for suffix in "abc":
        (fsroot / f"x5g3_core_{suffix}.bin").write_bytes(inputs[f"x5_core_{suffix}"])
    (fsroot / "prompts.bin").write_bytes(inputs["prompts"])
    oracle_x5_path = oracle_dir / "x5_full.bin"; oracle_x5_path.write_bytes(inputs["x5_full"])
    hashes = stage_sources(source, ref)
    host_oracle = source / CORE / "host_oracle.c"
    oracle_bin = oracle_dir / "host_oracle"
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc: raise RuntimeError("host C compiler is unavailable")
    subprocess.run([cc, "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
                    "-I" + str(source / CORE.rstrip("/")), str(host_oracle),
                    str(source / CORE / "e2e_core.c"), "-lm", "-o", str(oracle_bin)], check=True, cwd=ROOT)
    expected_cases = {
        "ctrl_resident": read_oracle(oracle_bin, inputs["control"], inputs["prompts"], "ctrl_resident", oracle_dir),
        "x5g3": read_oracle(oracle_bin, inputs["x5_full"], inputs["prompts"], "x5g3", oracle_dir),
    }
    # Same math in all three streamed cases: only data movement (cache ops, prefetch policy) differs.
    expected_cases["x5g3_cr"] = dict(expected_cases["x5g3"])
    expected_cases["x5g3_ring_cr"] = dict(expected_cases["x5g3"])
    expected = {"schema": "heldout-x5-3x2-host-oracle-v3", "grouping": "3 groups x 2 layers x 2 loops, order g,r,l", "oracle": "same copied e2e_core.c CPU integer backend",
                "context": 128, "prompt_ids": inputs["prompt_ids"], "gen_tokens": 1,
                "cases": expected_cases, "seed_control": inputs["control_seed"],
                "seed_x5_group_b": inputs["x5_group_b_seed"]}
    expected_path = out / "expected.json"
    expected_path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
    exp_header = ["#ifndef HELDOUT_X5_EXPECTED_H", "#define HELDOUT_X5_EXPECTED_H", "#include <stdbool.h>",
                  "#include <stdint.h>", "#include <string.h>", f"#define T64_X5_REPS {a.reps}",
                  "static bool heldout_expected(const char *name, unsigned rep, unsigned *id, uint32_t *crc) {",
                  "    if (rep >= T64_X5_REPS) return false;"]
    for name in CASE_IDS:
        exp = expected_cases[name]
        exp_header.append(f"    if (strcmp(name, {c_string(name)}) == 0) {{ *id = {exp['token_id']}u; *crc = 0x{exp['logits_crc32']}u; return true; }}")
    exp_header += ["    return false;", "}", "#endif"]
    exp_path = source / CORE / "heldout_x5_expected.h"
    exp_path.write_text("\n".join(exp_header) + "\n")
    hashes["expected.json"] = sha256(expected_path.read_bytes())
    hashes["generated_expected_header"] = sha256(exp_path.read_bytes())
    hashes["control_weights.bin"] = sha256(inputs["control"])
    hashes["x5_full_oracle_weights.bin"] = sha256(inputs["x5_full"])
    hashes["x5_resident.bin"] = sha256(inputs["x5_resident"])
    for suffix in "abc":
        hashes[f"x5g3_core_{suffix}.bin"] = sha256(inputs[f"x5_core_{suffix}"])
    hashes["prompts.bin"] = sha256(inputs["prompts"])
    hashes["source_prompts.json"] = sha256(a.prompts.read_bytes())
    hashes["sol5_pipeline_builder.py"] = sha256((ROOT / "scripts/build_sol5_pipeline_v1.py").read_bytes())
    fp = sha256(json.dumps(hashes, sort_keys=True).encode())
    build_id = "t64rom1:x5" + fp[:20]
    (source / CORE / "main.c").write_text((ROOT / OWN / "main.c").read_text().replace(
        't64_hwtelemetry_logf("META,schema=heldout_x5_pingpong_v3\\n");',
        't64_hwtelemetry_logf("META,schema=heldout_x5_pingpong_v3\\n");\n    t64_hwtelemetry_logf("T64BENCH,X5_BUILD,id=%s\\n", T64_ROM_BUILD_ID);'))
    hashes[OWN + "main.c"] = sha256((source / CORE / "main.c").read_bytes())
    hashes["builder_script"] = sha256(Path(__file__).read_bytes())
    hashes["physical_runner_script"] = sha256((ROOT / "scripts/run_heldout_x5_pingpong_v3_physical.py").read_bytes())
    hashes["capture_verifier_script"] = sha256((ROOT / "experiments/t64_quality/verify_heldout_x5_pingpong_capture_v3.py").read_bytes())
    hashes["ring_sched_host_test_c"] = sha256((ROOT / OWN / "test_ring_sched.c").read_bytes())
    hashes["host_test_script"] = sha256((ROOT / "experiments/t64_quality/test_heldout_x5_pingpong_v3.py").read_bytes())
    fp = sha256(json.dumps(hashes, sort_keys=True).encode()); build_id = "t64rom1:x5" + fp[:20]
    inst = str(a.n64_inst)  # Do not resolve(): the owner toolchain path contains spaces.
    if not (Path(inst) / "bin/n64tool").is_file(): raise RuntimeError(f"native N64 toolchain missing at {inst!r}")
    env = dict(os.environ, N64_INST=inst); env["PATH"] = str(Path(inst) / "bin") + os.pathsep + env.get("PATH", "")
    makefile = source / OWN / "Makefile"
    # The ROM Makefile is staged under the new task directory, but its source includes the copied core.
    build_makefile = source / CORE / "Makefile"
    shutil.copyfile(ROOT / OWN / "Makefile", build_makefile)
    subprocess.run(["make", "-f", str(build_makefile), "-j4", f"PROJECT_ROOT={source}",
                    f"ROM_BUILD_ID={build_id}", "all"], cwd=work, env=env, check=True)
    rom = work / "e2e_decoder_v1.z64"; elf = work / "obj/e2e_decoder_v1.elf"
    shutil.copyfile(rom, out / "heldout_x5_pingpong_v3.z64")
    shutil.copyfile(elf, out / "heldout_x5_pingpong_v3.elf")
    rom_out = out / "heldout_x5_pingpong_v3.z64"
    subprocess.run([sys.executable, str(ROOT / "benchmarks/n64/patch_telemetry_rom_header.py"), str(rom_out)], cwd=ROOT, check=True)
    patched = bytearray(rom_out.read_bytes()); patched[:4] = bytes.fromhex("801f0705"); rom_out.write_bytes(patched)
    if len(patched) >= SC64_CART_SIZE: raise ValueError("ROM image exceeds the SC64 ROM-address space")
    if patched[0x3b:0x3e] != b"NZL" or build_id.encode() not in patched: raise ValueError("ROM header/build id missing")
    prefixes = {
        "control_weights": inputs["control"][:256], "x5_resident": inputs["x5_resident"][:256],
        "x5_core_a": inputs["x5_core_a"][:256], "x5_core_b": inputs["x5_core_b"][:256],
        "x5_core_c": inputs["x5_core_c"][:256],
        "prompts": inputs["prompts"][:256],
    }
    layout = {}
    rom_data = bytes(patched)
    for name, prefix in prefixes.items():
        offset = rom_data.find(prefix)
        if offset < 0 or rom_data.find(prefix, offset + 1) >= 0: raise ValueError(f"ROM asset not uniquely located: {name}")
        asset_bytes = {"control_weights": len(inputs["control"]), "x5_resident": len(inputs["x5_resident"]),
                       "x5_core_a": len(inputs["x5_core_a"]), "x5_core_b": len(inputs["x5_core_b"]),
                       "x5_core_c": len(inputs["x5_core_c"]),
                       "prompts": len(inputs["prompts"])}[name]
        cart_address = SC64_ROM_BASE + offset
        layout[name] = {"rom_file_range": [offset, offset + asset_bytes],
                        "cart_address_range": [cart_address, cart_address + asset_bytes],
                        "bytes": asset_bytes}
    group_blobs = [inputs["x5_core_a"], inputs["x5_core_b"], inputs["x5_core_c"]]
    layer_bytes = [struct.unpack_from(">II", blob, 16 + i * 8)[1] for blob in group_blobs for i in range(LAYERS_PER_GROUP)]
    if len(set(layer_bytes)) != 1: raise ValueError("layer records differ in size")
    x5_pi_bytes_per_token = sum(layer_bytes)
    # Guard: I-cache alias check (fails the build on overlap) and hot-set audit recorded in the manifest.
    elf_path = out / "heldout_x5_pingpong_v3.elf"
    alias = subprocess.run([sys.executable, str(ROOT / "scripts/check_icache_alias.py"), "--elf", str(elf_path),
                            "--pair", "attention:lrintf"], cwd=ROOT, capture_output=True, text=True)
    (out / "icache_alias_check.txt").write_text(alias.stdout + alias.stderr)
    if alias.returncode: raise RuntimeError("I-cache alias check failed:\n" + alias.stdout + alias.stderr)
    audit = subprocess.run([sys.executable, str(ROOT / "scripts/audit_icache_hotset.py"), "--elf", str(elf_path)],
                           cwd=ROOT, capture_output=True, text=True)
    (out / "icache_hotset_audit.txt").write_text(audit.stdout + audit.stderr)
    if audit.returncode: raise RuntimeError("I-cache hot-set audit failed:\n" + audit.stdout + audit.stderr)
    # Independently bind the exact source/expected bytes into the ROM fingerprint and receipt manifest.
    rom_sha = sha256(rom_data); elf_sha = sha256((out / "heldout_x5_pingpong_v3.elf").read_bytes())
    manifest = {
        "schema": "tensor64-heldout-x5-3x2-build-v3", "rom_build_id": build_id,
        "rom_sha256": rom_sha, "elf_sha256": elf_sha, "rom_bytes": len(rom_data),
        "source_sha256": hashes, "source_fingerprint": fp, "source_commit": ref,
        "expected_sha256": hashes["expected.json"], "source_prompts_sha256": hashes["source_prompts.json"],
        "weights_sha256": hashes["control_weights.bin"],
        "x5_full_oracle_weights_sha256": hashes["x5_full_oracle_weights.bin"],
        "x5_group_sha256": [hashes[f"x5g3_core_{c}.bin"] for c in "abc"],
        "prompts_sha256": hashes["prompts.bin"], "context_length": 128, "prompt_tokens": inputs["prompt_ids"],
        "traffic_accounting_steps": 128,
        "generated_tokens": 1, "repetitions_per_case": a.reps, "usb_progress": "X5P debugf lines", "pi_timing": {"dom1_lat": 5, "dom1_pwd": 5, "dom1_pgs": 15, "dom1_rls": 1},
        "rdram_safety_limit_bytes": RDRAM_LIMIT, "rdram_plan": "ANALYTIC; verify actual high-water on HIL",
        "x5_layer_bytes": layer_bytes[0], "x5_core_group_count": GROUPS, "x5_layers_per_group": LAYERS_PER_GROUP,
        "x5_loops_per_group": LOOPS_PER_GROUP, "x5_loads_per_pass": GROUPS * LAYERS_PER_GROUP,
        "x5_pi_bytes_per_token": x5_pi_bytes_per_token, "case_ids": list(CASE_IDS),
        "case_policies": {"ctrl_resident": "resident", "x5g3": "group_depth1/full_layer_cache_ops",
                          "x5g3_cr": "group_depth1/cpu_read_ranges", "x5g3_ring_cr": "ring3/cpu_read_ranges"},
        "ring_slots": 3, "depth1_slots": 2,
        "icache_alias_check": (out / "icache_alias_check.txt").read_text(),
        "icache_hotset_audit_file": "icache_hotset_audit.txt", "icache_hotset_audit_sha256": sha256((out / "icache_hotset_audit.txt").read_bytes()),
        "cart_sdram_layout": {"cart_size_bytes": SC64_CART_SIZE, "cart_address_limit": SC64_ROM_BASE + SC64_CART_SIZE,
                              "rom_image_range": [SC64_ROM_BASE, SC64_ROM_BASE + len(rom_data)],
                              "save_window": "telemetry SRAM uses PI domain 0x08000000, separate from ROM cart-SDRAM domain 0x10000000; no ROM assets occupy the SRAM window",
                              "assets": layout},
        "physical_upload_performed": False, "physical_measurement_taken": False,
        "harness": "sol5_full_context_x5_3x2_v3", "full_context": 128,
        "gemv_overlay": "rsp_gemv_pipeline_cached_wait.S", "gemv_overlay_origin": SOL5 + "rsp_gemv_pipeline_cached_wait.S",
        "sol5_profile": {"norm": "fused_rmsnorm_quant", "quant": "standalone_only",
                          "batch_linears": False, "swiglu_execution": "prepared_cpu",
                          "profile_contract": "complete_fused_call", "cached_act_gemv": True},
        "hil_command": f"python3 scripts/run_heldout_x5_pingpong_v3_physical.py --build {out} --output /Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v3/captures/<session> --wait-lock 300 --session-limit 1200",
        "toolchain_path": inst,
        "gcc": subprocess.check_output([str(Path(inst) / "bin/mips64-elf-gcc"), "--version"], text=True).splitlines()[0],
        "simulator_plan": "none bound; codesign/tools/capacity_candidates_v1.py is owned by another worker",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(a.prompts, out / "source_prompts.json")
    print(json.dumps({"rom": str(rom_out), "rom_sha256": manifest["rom_sha256"], "elf_sha256": manifest["elf_sha256"],
                      "manifest": str(out / "manifest.json"), "expected": str(expected_path), "build_id": build_id,
                      "rdram_safety_limit_bytes": RDRAM_LIMIT,
                      "x5_pi_bytes_per_token": x5_pi_bytes_per_token}, indent=2))


if __name__ == "__main__":
    main()
