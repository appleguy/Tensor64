#!/usr/bin/env python3
"""Build the held-out X5 v6 ROMs: X5 v5 (G2 combo schedule + sd8_hold + 4-token steady-state mode) with the group count G
and loops per group R as build parameters, at FFN 1344 (dense --ffn sets another width, multiple of 64) and with only the p5_steady and p5_sd8_hold_steady cases.

Builds: g3l2 (control, v5's shape), g4l2, g3l3, g5l2 (= CDB1/CDB2/CDB3 rows of the co-design backlog S1 ledger).
Build and host tests only: this script never opens the physical console, cart, USB, serial or SD card.
Start point: X5 v5 (scripts/build_heldout_x5_v5.py). Weights: layers 0-5 and step rows 0-11 are v5's exactly (same
generators and seeds); layers 6..2G-1 and step rows 12..2GR-1 come from a separate stream, default_rng(seed + 2)."""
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
from scripts import x5v6_moe as moe
from scripts import x5v6_moe_core_patch
import importlib.util as _ilu


def _load_wcheck(name: str):
    path = Path(__file__).resolve().parents[1] / "benchmarks/n64/wcheck_v1" / f"{name}.py"
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


WCHECK_FILES = ("x5v6_wcheck.h", "x5v6_wcheck_recover.h")
WCHECK_INJECT_MODES = {"code": 1, "scale": 2, "norm": 3, "embed": 4, "late": 5, "persist": 6}

CORE, N64 = base.CORE, base.N64
OWN = "benchmarks/n64/heldout_x5_v6/"
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/build_r1")
SOURCE_REF = "8e73370"
# Hot kernels that call lrintf per element (16 KiB direct-mapped I-cache): an overlap thrashes every element. P3 97d22ca
# put t64_quantize_act's loop on lrintf's lines: +1.0 ms per pass (MEASURED-PHYS trace 20261022T170934Z_P3_r1 vs P2G).
# t64_swiglu is left out: its function-level tail overlaps lrintf in P1G/P2G but not in P3, and the act stage time is the
# same (-0.05 ms/token, same traces), so its per-element path does not alias.
ICACHE_PAIRS = ["attention:lrintf", "t64_quantize_act:lrintf", "t64_norm_quant:lrintf", "t64_kv_store:lrintf"]
OWN_FILES = ["x5v6_main.c", "x5v6_common.h", "x5v6_chain.h", "x5v6_ring_sched.h", "x5v6_trace.h", "x5v6_engram.h",
             "x5v6_engram_real.h", "x5v6_moe.h", "x5v6_sd_bram_sched.h", "x5v6_sd_stage_gate.h", "test_x5v6_sd_bram_sched.c", "host_oracle.c", "host_engram_replay.c", "Makefile", "test_x5v6_sched.c",
             "test_x5v6_engram.c", "host_engram_oracle.c"]
SCRIPT_FILES = ["scripts/build_heldout_x5_v6.py", "scripts/run_heldout_x5_v6_physical.py",
                "experiments/t64_quality/verify_heldout_x5_v6.py", "experiments/t64_quality/test_heldout_x5_v6.py",
                "experiments/t64_quality/test_heldout_x5_v6_engram_real.py",
                "experiments/t64_quality/test_x5v6_moe_layout.py", "scripts/x5v6_moe.py", "scripts/x5v6_moe_core_patch.py"]
CASES = ["p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady"]
FFN = 1344
A2_E = (10, 12)                      # expert counts using the A2 (router-GEMV, streamed expert) path
RDRAM_LIMIT = 8_357_228              # owner stretch tier
RDRAM_STRICT = 7_597_480             # strict tier; overshoot is reported, not failed
BUILDS = {                           # name -> (groups G, loops per group R)
    "g3l2": (3, 2), "g4l2": (4, 2), "g3l3": (3, 3), "g5l2": (5, 2),
    "g4l3": (4, 3),                  # event-sim shape held-out (acceptance 5): compute-bound, 8 loads/24 passes
}
V5_GROUPS, V5_LOOPS, V5_LAYERS, V5_STEPS = 3, 2, 6, 12
# v5 F1344 host oracle at positions 124..127 (build_r3/f1344/expected.json); g3l2 must reproduce it exactly.
V5_F1344_TOKENS = [(3734, "b89f0be9"), (3734, "ec320e91"), (3734, "4110c6bb"), (3734, "474aa5a4")]
SD_CASES = ["p5_sd8_hold_steady", "p5_sd8_sched_steady"]
STEADY_CASES = ["p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady"]
PI_MS_PER_LOAD = 93.47               # v5 F1344 measured: 6 loads = 560.8 ms (PI-bound steady wall period)
CPU_MS_PER_PASS_BOUND = 50.0         # deliberately generous per-pass compute bound for the session-time estimate
STUB_CASES: list[str] = []
TRACE_MAIN_CAP, TRACE_ISR_CAP = 16384, 2048
SOL11_DIR = ROOT / "docs/research_notes/manual_sol_20261020/sol11"
KV_ROWS, KV_FUSED_BYTES, NORMS_BYTES = 1024, 264_192, 2 * 512 * 4   # fused K/V asset, h_norm+k_norm
ENGRAM_PROJ_CODES = 512 * 512 // 2
ENGRAM_PROJ_BYTES = ENGRAM_PROJ_CODES + 512 * 512 // 256
RUNTIME_STATE_ESTIMATE = 512_000
# real path statics: eng_q6 4x1024x4 + eng_xb/eng_xa 2x4x512x4 + eng_rows 4x8x34 + prefill q6 4096 + eng_xtmp 2048 + norms (loaded copy) 4096
REAL_STATIC_BYTES = 4 * 1024 * 4 + 2 * 4 * 512 * 4 + 4 * 8 * 34 + 4096 + 2048 + 4096


def engram_real_sizes() -> tuple[int, int, int]:
    """(K/V rows, fused asset bytes, norms bytes, statics) follow the residual width: input stays 512, K/V/norms are D wide."""
    d = base.D_MODEL
    return 2 * d, 2 * d * 258, 2 * d * 4


def real_static_bytes() -> int:
    d = base.D_MODEL   # eng_q6 4x2Dx4 + eng_xb/xa 2x4xDx4 + eng_rows 4x8x34 + prefill q6 2Dx4 + eng_xtmp Dx4 + norms copy 2Dx4
    return 4 * 2 * d * 4 + 2 * 4 * d * 4 + 4 * 8 * 34 + 2 * d * 4 + d * 4 + 2 * d * 4


def set_ffn_width(f: int) -> None:
    """Retarget the shared v3 generators in place (they read base.MAT_SHAPE at call time)."""
    base.MAT_SHAPE["wg"] = (f, base.D_MODEL)
    base.MAT_SHAPE["wu"] = (f, base.D_MODEL)
    base.MAT_SHAPE["wd"] = (base.D_MODEL, f)


def validate_ffn_data_pad(n: int) -> None:
    if type(n) is not int or n < 0 or n > 65_536 or n % base.ALIGN:
        raise ValueError("--ffn-data-pad must be a multiple of 64 in 0..65536")


def validate_ffn_state_gap_after_gate_bytes(n: int) -> None:
    if type(n) is not int or n < 0 or n > 65_536 or n % base.ALIGN:
        raise ValueError("--ffn-state-gap-after-gate must be a multiple of 64 in 0..65536")


def patch_ffn_state_gap_after_gate(src: str, gap_bytes: int) -> str:
    """Insert unused e_state storage after gate and before up."""
    validate_ffn_state_gap_after_gate_bytes(gap_bytes)
    if not gap_bytes:
        return src
    marker = "gate[E_F], up[E_F], ff[E_F], down[E_D];"
    if src.count(marker) != 1:
        raise ValueError("pinned e_state FFN member declaration changed")
    replacement = (
        "gate[E_F];\n"
        f"    uint8_t state_gap_after_gate_unused[{gap_bytes}];\n"
        "    float up[E_F], ff[E_F], down[E_D];"
    )
    return src.replace(marker, replacement)


def ffn_data_layout(ffn_data_pad: int = 0) -> dict[str, Any]:
    """Record each matrix range within one layer; padding precedes WU and WD."""
    validate_ffn_data_pad(ffn_data_pad)
    offset = 0
    arrays = {}
    for name, (rows, cols) in base.MAT_SHAPE.items():
        if name in ("wu", "wd"):
            offset += ffn_data_pad
        offset = base.align(offset)
        codes_bytes = rows * cols // 2
        codes_offset = offset
        offset = base.align(offset + codes_bytes)
        scales_bytes = (rows // 8) * ((cols + 63) // 64) * 2
        scales_offset = offset
        offset = base.align(offset + scales_bytes)
        arrays[name] = {"codes_offset": codes_offset, "codes_bytes": codes_bytes,
                        "scales_offset": scales_offset, "scales_bytes": scales_bytes}
    return {"pad_bytes_before": {"wu": ffn_data_pad, "wd": ffn_data_pad},
            "arrays": arrays, "cpu_data_offset": offset}


def engram_proj_blob(seed: int) -> bytes:
    rng = np.random.default_rng(seed + 7)
    codes, scales = base.rand_mat(rng, 512, 512, 0.5 / np.sqrt(512))
    blob = codes + scales
    if len(codes) != ENGRAM_PROJ_CODES or len(blob) != ENGRAM_PROJ_BYTES:
        raise ValueError("engram projection layout changed")
    return blob


def quantize_proj_q15(w: np.ndarray) -> tuple[bytes, bytes]:
    """SOL11 contract projection quantizer: 8x64 tiles, scale = max(absmax/7, 1/32768) stored as round_even(scale*32768) clipped
    [1, 32767] (a source needing > 32767 is rejected, never silently altered), codes requantized ties-to-even against the
    stored scale and saturated to [-8, 7]. Returns the existing pack_tiles (codes, scales) bytes."""
    from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles
    rows, cols = w.shape
    tile = w.astype(np.float64).reshape(rows // 8, 8, cols // 64, 64).transpose(0, 2, 1, 3)
    scale = np.maximum(np.abs(tile).max(axis=(-2, -1)) / 7.0, 1.0 / 32768.0)
    q15 = np.rint(scale * 32768.0).astype(np.int64)
    if q15.max() > 32767:
        raise ValueError("projection tile needs a Q15 scale above 32767; refusing to saturate")
    q15 = np.clip(q15, 1, 32767)
    eff = (q15.astype(np.float64) / 32768.0)[..., None, None]
    codes = np.clip(np.rint(tile / eff), -8, 7).transpose(0, 2, 1, 3).reshape(rows, cols).astype(np.int8)
    return pack_tiles(codes, q15)


def sol11_fusion():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sol11_fusion_pack", SOL11_DIR / "sol11_fusion_pack.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def engram_real_assets(seed: int) -> dict[str, bytes]:
    """Deterministic synthetic SOL11 assets: Wk, Wv ~ N(0, 0.02) FP32 512x512 quantized per contract and fused (264,192 B);
    h_norm, k_norm = 1 + 0.01 N(0,1) as 512 BE f32 each."""
    rng = np.random.default_rng(seed + 11)
    kv_rows, kv_bytes, norms_bytes = engram_real_sizes()
    wk = rng.normal(0.0, 0.02, (base.D_MODEL, 512)).astype(np.float32)
    wv = rng.normal(0.0, 0.02, (base.D_MODEL, 512)).astype(np.float32)
    kc, ks = quantize_proj_q15(wk)
    vc, vs = quantize_proj_q15(wv)
    fused = sol11_fusion().fuse(kc + ks, vc + vs)
    nrng = np.random.default_rng(seed + 12)
    norms = base.f32be(1.0 + 0.01 * nrng.normal(size=base.D_MODEL)) + base.f32be(1.0 + 0.01 * nrng.normal(size=base.D_MODEL))
    if len(fused) != kv_bytes or len(norms) != norms_bytes:
        raise ValueError("engram real asset sizes are wrong")
    return {"engram_kv_fused.bin": fused, "engram_norms.bin": norms}


def cnt(text: str, old: str) -> None:
    if text.count(old) != 1:
        raise ValueError(f"pinned text changed (expected exactly one): {old[:90]!r}")


def patch_gr(header: str, core: str) -> tuple[str, str]:
    """Generalize the v5-patched core (6 layers, 3 groups) to 2G layers, G groups, R loops per group."""
    old = "#ifndef E_LOOPS_CFG\n#define E_LOOPS_CFG 4\n#endif\n"
    cnt(header, old)
    header = header.replace(old, old + "#ifndef X5V6_G\n#define X5V6_G 3\n#endif\n#ifndef X5V6_R\n#define X5V6_R 2\n#endif\n"
                            "#define X5V6_STEPS (2 * X5V6_G * X5V6_R > 3 * E_LOOPS_CFG ? 2 * X5V6_G * X5V6_R : 3 * E_LOOPS_CFG)\n")
    old = "E_LAYERS = 6, E_LOOPS = E_LOOPS_CFG, E_STEPS = 3 * E_LOOPS_CFG"
    cnt(header, old)
    header = header.replace(old, "E_LAYERS = 2 * X5V6_G, E_LOOPS = E_LOOPS_CFG, E_STEPS = X5V6_STEPS")
    old = "unsigned n_layers, n_groups, loops_per_group[3];"
    cnt(header, old)
    header = header.replace(old, "unsigned n_layers, n_groups, loops_per_group[X5V6_G];")
    for old, new in (
        ("enum { MAX_N_ENTRIES = 6 * E_NMAT * 2 + 8 };", "enum { MAX_N_ENTRIES = 2 * X5V6_G * E_NMAT * 2 + 8 };"),
        ("(n_ent != 3 * E_NMAT * 2 + 8 && n_ent != 6 * E_NMAT * 2 + 8)",
         "(n_ent != 3 * E_NMAT * 2 + 8 && n_ent != 2 * X5V6_G * E_NMAT * 2 + 8)"),
        ("unsigned layers = n_ent == 3 * E_NMAT * 2 + 8 ? 3 : 6;", "unsigned layers = n_ent == 3 * E_NMAT * 2 + 8 ? 3 : 2 * X5V6_G;"),
        ("m->n_layers = layers; m->n_groups = layers == 6 ? 3 : 1;\n"
         "    m->loops_per_group[0] = layers == 6 ? 2 : 4; m->loops_per_group[1] = 2; m->loops_per_group[2] = 2; m->is_streamed = false;",
         "m->n_layers = layers; m->n_groups = layers == 3 ? 1 : X5V6_G;\n"
         "    for (unsigned g_ = 0; g_ < X5V6_G; g_++) m->loops_per_group[g_] = layers == 3 ? (g_ == 0 ? 4 : 2) : X5V6_R;\n"
         "    m->is_streamed = false;"),
    ):
        cnt(core, old)
        core = core.replace(old, new)
    return header, core


def patch_ctx_vocab(header: str) -> str:
    """Fixed-default X5V6_CTX/X5V6_VOCAB knobs: the enum literals become the knob names and the actual
    values arrive via -DX5V6_CTX/-DX5V6_VOCAB (host cc or the Makefile). Called only for non-default
    ctx/vocab, so default 8K/128 builds never see this patch (byte-frozen)."""
    old = "#ifndef E_LOOPS_CFG\n#define E_LOOPS_CFG 4\n#endif\n"
    cnt(header, old)
    header = header.replace(old, old + "#ifndef X5V6_CTX\n#define X5V6_CTX 128\n#endif\n#ifndef X5V6_VOCAB\n#define X5V6_VOCAB 8192\n#endif\n")
    for old, new in (("E_CTX = 128,", "E_CTX = X5V6_CTX,"), ("E_VOCAB = 8192,", "E_VOCAB = X5V6_VOCAB,")):
        cnt(header, old)
        header = header.replace(old, new)
    return header


def patch_kv_store_ctx256(kv: str) -> str:
    """t64_kv_store (the frozen 8e73370 copy) hardcodes the 128-position layout: scales at
    h * 128 + pos and K/V banks at h * 128 * head_dim. With E_CTX=256 that writes head 1 into
    head 0's upper half and never fills head 1, while attention reads per-head tables of 256.
    Stride by the build's X5V6_CTX knob; the 128 default reproduces the frozen image byte for byte."""
    if kv.count("#include \"t64_kernels.h\"") != 1:
        raise ValueError("kv_store include anchor drift")
    kv = kv.replace("#include \"t64_kernels.h\"",
                    "#include \"t64_kernels.h\"\n#ifndef X5V6_CTX\n#define X5V6_CTX 128\n#endif")
    for old, new_ in (("ks_table[h * 128 + pos] = ks;", "ks_table[h * X5V6_CTX + pos] = ks;"),
                      ("vs_table[h * 128 + pos] = vs;", "vs_table[h * X5V6_CTX + pos] = vs;"),
                      ("kc_bank + h * (128 * head_dim)", "kc_bank + h * (X5V6_CTX * head_dim)"),
                      ("vc_bank + h * (128 * head_dim)", "vc_bank + h * (X5V6_CTX * head_dim)")):
        if kv.count(old) != 1:
            raise ValueError(f"kv_store ctx256 anchor drift: {old!r}")
        kv = kv.replace(old, new_)
    return kv


def patch_attention_kv_ctx256(kv: str) -> str:
    """The shared rsp_attention_kv.S kernel is frozen at 128 positions: KeyDot runs 16 chunks of 8 keys
    into a 512 B KO scratch, ValueDot 8 chunks of 16 keys with 128 staged weights. E_CTX=256 attends
    256 keys, so extending only the enum leaves kdots[128..255] stale and the value sum short. This variant
    doubles both chunk counts and the two scratch areas. KeyDot and ValueDot run as separate RSPQ
    commands, so each keeps its own offsets inside the original 0xB00 saved state: KeyDot packs
    512 B K scratches at 0x100/0x300 and 1024 B of dots at 0x500; ValueDot packs 512 B of weights
    at 0x000, 1024 B V scratches at 0x200/0x600 and 256 B of dots at 0xA00. Every anchor is asserted
    so a kernel change fails the build instead of silently truncating attention."""
    marker = "\nValueDot_Run:\n"
    if kv.count(marker) != 1:
        raise ValueError("attention kv ctx256 command split drift")
    head, tail = kv.split(marker)
    # KeyDot: 32 chunks of 8 keys (1024 B of dots), 512 B K-chunk scratch. The value command runs later,
    # so its 512 B weight block and 1024 B V-chunk scratches live at different offsets (below).
    for old, new_ in (("#define KW1 (%lo(KV_STATE)+0x500)", "#define KW1 (%lo(KV_STATE)+0x300)"),
                      ("#define KO (%lo(KV_STATE)+0x900)", "#define KO (%lo(KV_STATE)+0x500)"),
                      (" li s6,16\n ctc2 zero,COP2_CTRL_VCO", " li s6,32\n ctc2 zero,COP2_CTRL_VCO"),
                      (" li t9,16\n subu t9,t9,s6\n sll t9,5", " li t9,32\n subu t9,t9,s6\n sll t9,5"),
                      (" move s0,s2\n li s4,KO\n li t0,511", " move s0,s2\n li s4,KO\n li t0,1023"),
                      ("#define KA (%lo(KV_STATE)+0x000)",
                       "#define KA (%lo(KV_STATE)+0x000)\n#define VA (%lo(KV_STATE)+0x000)"
                       "\n#define VKW0 (%lo(KV_STATE)+0x200)\n#define VKW1 (%lo(KV_STATE)+0x600)"
                       "\n#define VKO (%lo(KV_STATE)+0xA00)")):
        if head.count(old) != 1:
            raise ValueError(f"attention kv ctx256 key anchor drift: {old!r}")
        head = head.replace(old, new_)
    for old, new_ in ((" li s4,KA\n li t0,255\n move t1,zero\n jal DMAIn",
                       " li s4,VA\n li t0,511\n move t1,zero\n jal DMAIn"),
                      (" move s7,ra\n li s6,8\n ctc2 zero,COP2_CTRL_VCO",
                       " move s7,ra\n li s6,16\n ctc2 zero,COP2_CTRL_VCO"),
                      (" li s4,KW0\n li t0,1023", " li s4,VKW0\n li t0,1023"),
                      (" li s3,KW0", " li s3,VKW0"), (" li s1,KW1", " li s1,VKW1"),
                      (" li t0,8\n subu t0,t0,s6\n sll t0,5\n addiu t0,KA",
                       " li t0,16\n subu t0,t0,s6\n sll t0,5\n addiu t0,VA"),
                      (" li t0,KO\n", " li t0,VKO\n"), (" li t9,KO", " li t9,VKO"),
                      (" move s0,s2\n li s4,KO\n li t0,255", " move s0,s2\n li s4,VKO\n li t0,255")):
        if tail.count(old) != 1:
            raise ValueError(f"attention kv ctx256 value anchor drift: {old!r}")
        tail = tail.replace(old, new_)
    return head + marker + tail


def extend_sections(x5: dict[str, bytes], seed: int, groups: int, loops: int) -> dict[str, bytes]:
    """v5's 6-layer / 12-step section set extended to 2G layers and 2GR step rows. Layers 0-5 and rows 0-11 are untouched."""
    layers, steps = 2 * groups, 2 * groups * loops
    out = dict(x5)
    if layers == V5_LAYERS and steps == V5_STEPS:
        return out
    rng = np.random.default_rng(seed + 2)
    for layer in range(V5_LAYERS, layers):
        for name, (rows, cols) in base.MAT_SHAPE.items():
            code, scale = base.rand_mat(rng, rows, cols, 0.5 / np.sqrt(cols))
            out[f"L{layer}.{name}.codes"] = code
            out[f"L{layer}.{name}.scales"] = scale
    for name in ("attn_norm", "ffn_norm"):
        extra = base.f32be(1.0 + 0.1 * rng.normal(size=(layers - V5_LAYERS, base.D_MODEL))) if layers > V5_LAYERS else b""
        out[name] = x5[name] + extra
    extra_steps = base.f32be(0.1 * rng.normal(size=(steps - V5_STEPS, base.D_MODEL)))
    out["step_embed"] = x5["step_embed"] + extra_steps
    if len(out["attn_norm"]) != layers * 4 * base.D_MODEL or len(out["step_embed"]) != steps * 4 * base.D_MODEL:
        raise ValueError("extended section sizes are wrong")
    return out


def make_group_blob(sections: dict[str, bytes], group: int, loops: int, ffn_data_pad: int = 0) -> bytes:
    """base.make_group_blob with R loops per group (identical bytes for R = 2)."""
    validate_ffn_data_pad(ffn_data_pad)
    lpg = base.LAYERS_PER_GROUP
    records = []
    for layer in range(lpg):
        global_layer = group * lpg + layer
        rec = bytearray()
        for name, (rows, cols) in base.MAT_SHAPE.items():
            if name in ("wu", "wd"):
                rec.extend(b"\0" * ffn_data_pad)
            for part in ("codes", "scales"):
                data = sections[f"L{global_layer}.{name}.{part}"]
                rec.extend(b"\0" * (base.align(len(rec)) - len(rec))); rec.extend(data)
        for name in ("attn_norm", "ffn_norm"):
            floats = sections[name][global_layer * base.D_MODEL * 4:(global_layer + 1) * base.D_MODEL * 4]
            rec.extend(b"\0" * (base.align(len(rec)) - len(rec))); rec.extend(floats)
        step_start = group * loops * lpg + layer
        for r in range(loops):
            idx = step_start + r * lpg
            floats = sections["step_embed"][idx * base.D_MODEL * 4:(idx + 1) * base.D_MODEL * 4]
            rec.extend(b"\0" * (base.align(len(rec)) - len(rec))); rec.extend(floats)
        rec.extend(b"\0" * (base.align(len(rec)) - len(rec)))
        records.append(bytes(rec))
    header_size = 64; offsets = []; pos = header_size
    for rec in records:
        pos = base.align(pos); offsets.append((pos, len(rec))); pos += len(rec)
    body = bytearray(b"\0" * (offsets[0][0] - header_size))
    for i, rec in enumerate(records):
        if len(body) + header_size < offsets[i][0]: body.extend(b"\0" * (offsets[i][0] - header_size - len(body)))
        body.extend(rec)
    header = bytearray(b"T64X5G02" + struct.pack(">II", lpg, 0))
    for entry in offsets: header.extend(struct.pack(">II", *entry))
    header.extend(b"\0" * (header_size - len(header)))
    return bytes(header + body)


# --moe-gap: group -> zero bytes before that group's layer-1 shared record (moe.make_group gap); empty = legacy bytes.
MOE_GAPS: dict[int, int] = {}


def generate_inputs(seed: int, prompts_path: Path, groups: int, loops: int, moe_e: int = 0,
                    moe_shared: int = 672, moe_expert: int = 672, overlap: bool = False, wcheck: bool = False,
                    ffn_data_pad: int = 0, vocab: int = 8192, ctx: int = 128) -> dict[str, Any]:
    validate_ffn_data_pad(ffn_data_pad)
    if ffn_data_pad and moe_e:
        raise ValueError("--ffn-data-pad is supported for dense FFN builds only")
    if ffn_data_pad and wcheck:
        raise ValueError("--ffn-data-pad is not supported with --wcheck")
    legacy_moe = bool(moe_e and moe_shared == 672 and moe_expert == 672)
    if moe_e:
        set_ffn_width(704 if legacy_moe else moe_shared)
    v5 = base.generate_inputs(seed, prompts_path, vocab=vocab, ctx=ctx)            # uses base.MAT_SHAPE: set_ffn_width() first
    x5 = extend_sections(v5["sections"]["x5"], seed, groups, loops)
    layers = 2 * groups
    experts = None
    if moe_e:
        if legacy_moe:
            x5 = moe.compact_shared(x5, layers)
            set_ffn_width(672)
            experts = moe.synth_experts(seed, layers, moe_e)
        else:
            experts = moe.synth_experts_aligned(seed, layers, moe_e, moe_expert)
    x5_control = base.make_t64_blob(x5, layers) if overlap else None
    if overlap:
        # W7's original format groups all output rows by 64 input columns.
        # RSP row windows require all column tiles of that window contiguous.
        for layer in range(layers):
            for name in ("wg", "wu"):
                key = f"L{layer}.{name}"
                codes, scales = w7.repack_chunks(
                    {"codes": x5[key + ".codes"], "scales": x5[key + ".scales"]},
                    FFN, base.D_MODEL, 192)
                x5[key + ".codes"], x5[key + ".scales"] = codes, scales
    shared = [make_group_blob(x5, g, loops, ffn_data_pad) for g in range(groups)]
    cores = [moe.make_group(blob, experts[2*g:2*g+2], moe_e, moe_expert, MOE_GAPS.get(g, 0))
             for g, blob in enumerate(shared)] if moe_e else shared
    if wcheck:  # per-record check directory appended to every core file (T64WCK01, header bytes 32..47)
        wd = _load_wcheck("wcheck_directory")
        shapes = [(rows, cols) for (rows, cols) in base.MAT_SHAPE.values()]
        cores = [wd.append_directory(blob, shapes) for blob in cores]
    return {"moe_experts": moe.make_oracle_bank(experts, moe_e, moe_expert) if moe_e else None,
            "x5_full": base.make_t64_blob(x5, layers), "x5_full_control": x5_control, "x5_resident": base.make_resident_blob(x5),
            "x5_cores": cores,
            "prompts": v5["prompts"], "prompt_ids": v5["prompt_ids"], "sections": x5}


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


def patch_d_model(header: str, core: str, d: int) -> tuple[str, str]:
    """Retarget the staged (pinned-ref) e2e core to residual width d; attention q/o inner width stays 512.
    Not applied at d=512, so D512 staged text is untouched."""
    def one(text: str, old: str, new: str) -> str:
        if text.count(old) != 1:
            raise ValueError(f"staged D-model patch drift: {old[:48]!r}")
        return text.replace(old, new)
    header = one(header, "enum { E_D = 512,", f"enum {{ E_D = {d}, E_QD = 512, E_EM = 512,")
    header = one(header, "(E_F_CFG > 512 ? E_F_CFG : 512)", f"(E_F_CFG > {d} ? E_F_CFG : {d})")
    header = one(header, "q[E_D], k[128], v[128], a[E_D],", "q[E_QD], k[128], v[128], a[E_QD],")
    core = one(core, "{512, 128, 128, 512, E_F, E_F, 512};", "{E_QD, 128, 128, E_D, E_F, E_F, E_D};")
    core = one(core, "{512, 512, 512, 512, 512, 512, E_F};", "{E_D, E_D, E_D, E_QD, E_D, E_D, E_F};")
    return header, core


def patch_moe_gate_up(header: str, core: str) -> tuple[str, str]:
    """CDB3 FFN overlap: optional backend hook for the routed expert's gate/up + SwiGLU (NULL = the plain path)."""
    anchor = "    bool (*ffn_gate_up)(void *ctx, const void *model, void *state, unsigned layer);"
    if header.count(anchor) != 1:
        raise ValueError("e_backend ffn_gate_up anchor drift")
    header = header.replace(anchor, anchor + "\n    bool (*moe_gate_up)(void *ctx, const void *model, void *state, unsigned layer);")
    old = """            if (!gemv_with_quant(s, be, &EX[0], &s->quant, s->gate) ||
                !gemv_with_quant(s, be, &EX[1], &s->quant, s->up)) return -1;
            TICK(s, S_ACT, t64_swiglu(s->gate, s->up, X5V6_MOE_EXPERT, s->ff));
"""
    if core.count(old) != 1:
        raise ValueError("expert gate/up anchor drift")
    core = core.replace(old, """            if (be->moe_gate_up) {
                if (!be->moe_gate_up(be->ctx, m, s, layer)) return -1;
            } else {
""" + old + "            }\n")
    return header, core


def patch_scaled_gemv_pitch(text: str) -> str:
    """Row-window support for column-group-major weights: a3 = rows | pitch_rows << 16; pitch 0 means pitch = rows, so
    every existing command word keeps its meaning. +24 B of IMEM text; the per-chunk loop is untouched."""
    old = " sll t2, a3, 5\n srl t3, a3, 2\n srl s6, a3, 5\n"
    if text.count(old) != 1:
        raise ValueError("rsp_scaled_i4.S row-geometry anchor drift")
    return text.replace(old, " srl t5, a3, 16             # total rows (pitch) of the stored matrix; 0 = a3 rows\n"
                             " andi a3, a3, 0xffff\n"
                             " bnez t5, .Lpitch_ready\n nop\n move t5, a3\n nop\n"
                             ".Lpitch_ready:\n sll t2, t5, 5\n srl t3, t5, 2\n srl s6, a3, 5\n")


def staged_source(source: Path, moe_e: int = 0, router_defer: bool = False, text_pad: int = 0, overlap: bool = False,
                  wcheck: bool = False, ffn_state_gap_after_gate_bytes: int = 0, vocab: int = 8192, ctx: int = 128,
                  cdb3: bool = False, cdb3_ovl: bool = False, cdb3_ovl_ffn: bool = False,
                  align_quantizer: bool = False) -> dict[str, str]:
    hashes = base.stage_sources(source, SOURCE_REF)
    if wcheck:  # check kernel = production SOL5 text + lane-sum signature + 48 B signature DMA out; staged only for --wcheck
        kernel = source / CORE / "rsp_scaled_i4.S"
        data = _load_wcheck("wcheck_kernel_transform").transform(kernel.read_text())
        kernel.write_text(data)
        hashes["x5v6_wcheck:rsp_scaled_i4.S"] = w7.sha256(data.encode())
        for name in WCHECK_FILES:
            blob = (ROOT / OWN / name).read_bytes()
            (source / CORE / name).write_bytes(blob)
            hashes[f"x5v6_wcheck:{name}"] = w7.sha256(blob)
    if overlap or align_quantizer:
        # Only the overlap and CDB3 speed builds align the hot quantizer away from lrintf's
        # direct-mapped I-cache indices. Canonical kernel source is untouched.
        norm = source / N64 / "kernels/norm_quant.c"
        data = norm.read_text()
        before = "bool t64_quantize_act(const float *x, unsigned cols, t64_quant *q) {"
        if data.count(before) != 1:
            raise ValueError("staged quantizer alignment patch drift")
        data = data.replace(before, "bool __attribute__((aligned(4096))) t64_quantize_act(const float *x, unsigned cols, t64_quant *q) {")
        norm.write_text(data)
        hashes["x5v6_overlap:aligned_quantizer"] = w7.sha256(data.encode())
    if ctx != 128:
        kvp = source / CORE / "rsp_attention_kv.S"
        data = patch_attention_kv_ctx256(kvp.read_text())
        kvp.write_text(data)
        hashes["x5v6_attention_kv_ctx256"] = w7.sha256(data.encode())
        ksp = source / "benchmarks/n64/kernels/kv_store.c"
        data = patch_kv_store_ctx256(ksp.read_text())
        ksp.write_text(data)
        hashes["x5v6_kv_store_ctx256"] = w7.sha256(data.encode())
    core_h, core_c = source / CORE / "e2e_core.h", source / CORE / "e2e_core.c"
    header, core = w7.add_schedule_hooks(core_h.read_text(), core_c.read_text())
    header, core = add_stage_hook(header, core)
    header, core = patch_gr(header, core)
    if moe_e: header, core = x5v6_moe_core_patch.patch(header, core, a2=moe_e in A2_E, router_defer=router_defer, cdb3=cdb3)
    if cdb3_ovl_ffn:
        header, core = patch_moe_gate_up(header, core)
        kernel = source / CORE / "rsp_scaled_i4.S"
        data = patch_scaled_gemv_pitch(kernel.read_text())
        kernel.write_text(data)
        hashes["x5v6_cdb3_ovl_ffn:rsp_scaled_i4.S"] = w7.sha256(data.encode())
    if vocab != 8192 or ctx != 128:
        header = patch_ctx_vocab(header)
    if ffn_state_gap_after_gate_bytes:
        header = patch_ffn_state_gap_after_gate(header, ffn_state_gap_after_gate_bytes)
        hashes["x5v6_ffn_state_gap_after_gate_bytes"] = str(ffn_state_gap_after_gate_bytes)
    if base.D_MODEL != 512:
        header, core = patch_d_model(header, core, base.D_MODEL)
    else:
        # x5v6_main.c (66cdc6d5) names E_QD; at D512 it is the same 512, so the image is unchanged.
        if header.count("enum { E_D = 512,") != 1: raise ValueError("staged D512 E_QD anchor drift")
        header = header.replace("enum { E_D = 512,", "enum { E_D = 512, E_QD = 512,")
    core_h.write_text(header); core_c.write_text(core)
    hashes["x5v6_patched_e2e_core.h"] = w7.sha256(header.encode())
    hashes["x5v6_patched_e2e_core.c"] = w7.sha256(core.encode())
    for name in ("t64_status.c", "t64_status.h", "t64_pi_profile.h"):
        data = (ROOT / N64 / "common" / name).read_bytes()
        target = source / N64 / "common" / name
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
        hashes[N64 + "common/" + name] = w7.sha256(data)
    for name in OWN_FILES:
        data = (ROOT / OWN / name).read_bytes()
        target = source / CORE / name
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
        hashes[OWN + name] = w7.sha256(data)
    # e2e_probe.h is the call-site macro + declarations; stage it always so x5v6_main.c compiles in every opt-in.
    data = (ROOT / OWN / "e2e_probe.h").read_bytes()
    (source / CORE / "e2e_probe.h").write_bytes(data)
    hashes[OWN + "e2e_probe.h"] = w7.sha256(data)
    if cdb3:  # staged only for the learned CDB3 bindings, so default build ids are unchanged
        for name in ("x5v6_cdb3.h", "host_cdb3.c", "e2e_probe.c"):
            data = (ROOT / OWN / name).read_bytes()
            (source / CORE / name).write_bytes(data)
            hashes[OWN + name] = w7.sha256(data)
    if cdb3_ovl:  # staged only for the opt-in CDB3 overlap
        data = (ROOT / OWN / "x5v6_cdb3_overlap.h").read_bytes()
        (source / CORE / "x5v6_cdb3_overlap.h").write_bytes(data)
        hashes[OWN + "x5v6_cdb3_overlap.h"] = w7.sha256(data)
    if router_defer:  # staged only for the opt-in P3 build, so default build ids are unchanged
        data = (ROOT / OWN / "x5v6_router_defer.h").read_bytes()
        (source / CORE / "x5v6_router_defer.h").write_bytes(data)
        hashes[OWN + "x5v6_router_defer.h"] = w7.sha256(data)
    if overlap:
        for name, path in (("x5v6_overlap.h", ROOT / OWN / "x5v6_overlap.h"),
                           ("host_overlap_check.c", ROOT / OWN / "host_overlap_check.c"),
                           ("w7_pipe.h", ROOT / "benchmarks/n64/w7_overlap_v1/w7_pipe.h")):
            data = path.read_bytes()
            (source / CORE / name).write_bytes(data)
            hashes[f"x5v6_overlap:{name}"] = w7.sha256(data)
    if text_pad:  # staged only for --text-pad builds, so other build ids are unchanged
        data = (ROOT / OWN / "x5v6_text_pad.c").read_bytes()
        (source / CORE / "x5v6_text_pad.c").write_bytes(data)
        hashes[OWN + "x5v6_text_pad.c"] = w7.sha256(data)
    if moe_e in (8, 14):
        legacy = (ROOT / OWN / "x5v6_moe_legacy.h").read_bytes()
        (source / CORE / "x5v6_moe.h").write_bytes(legacy)
        hashes[OWN + "x5v6_moe.h"] = w7.sha256(legacy)
    geo = (ROOT / N64 / "sd_probe_geometry.h").read_bytes()
    (source / N64).mkdir(parents=True, exist_ok=True); (source / N64 / "sd_probe_geometry.h").write_bytes(geo)
    hashes[N64 + "sd_probe_geometry.h"] = w7.sha256(geo)
    if os.environ.get("X5V6_PROD") == "1":  # compact console records (b-7bk.5.10); staged only for production builds
        rec = (ROOT / N64 / "t64_rec.h").read_bytes()
        (source / N64 / "t64_rec.h").write_bytes(rec)
        hashes[N64 + "t64_rec.h"] = w7.sha256(rec)
    for name in ("hardware_telemetry.c", "hardware_telemetry.h", "sc64aux.c", "sc64aux.h", "crash_recovery.c", "crash_recovery.h"):
        live, staged = ROOT / N64 / name, source / N64 / name
        if not staged.exists() or staged.read_bytes() != live.read_bytes():
            raise ValueError(f"staged {name} differs from the current live source")
        hashes[f"staged_equal_live:{name}"] = w7.sha256(live.read_bytes())
    rev = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", N64 + "sc64aux.c"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", "f9f8d2a", rev], cwd=ROOT, check=True)
    hashes["sc64aux_source_revision"] = rev
    return hashes


def compile_oracle(source: Path, work: Path, f: int, groups: int, loops: int, moe_e: int = 0,
                   moe_expert: int = 672, moe_router_gemv: bool = False, vocab: int = 8192, ctx: int = 128) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("host C compiler is unavailable")
    cdir = source / CORE
    out = work / f"host_oracle_f{f}_g{groups}r{loops}"
    cmd = [cc, "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off", f"-DE_F_CFG={f}", f"-DE_D_CFG={base.D_MODEL}", "-DE_LOOPS_CFG=4", f"-DX5V6_G={groups}", f"-DX5V6_R={loops}", f"-DX5V6_MOE_E={moe_e}", f"-DX5V6_MOE_EXPERT={moe_expert}", f"-DX5V6_MOE_ROUTER_GEMV={int(moe_router_gemv)}", f"-DX5V6_A2={int(moe_e in A2_E)}"]
    if vocab != 8192:
        cmd.append(f"-DX5V6_VOCAB={vocab}")
    if ctx != 128:
        cmd.append(f"-DX5V6_CTX={ctx}")
    cmd.extend(["-I" + str(cdir), str(cdir / "host_oracle.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(out)])
    subprocess.run(cmd, check=True, cwd=ROOT)
    return out


def compile_replay(source: Path, work: Path, f: int, groups: int, loops: int, moe_e: int = 0, moe_expert: int = 672,
                   moe_router_gemv: bool = False, engram_rows12: bool = False, vocab: int = 8192, ctx: int = 128) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("host C compiler is unavailable")
    cdir = source / CORE
    out = work / f"host_engram_replay_f{f}_g{groups}r{loops}{'_rows12' if engram_rows12 else ''}"
    cmd = [cc, "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off", f"-DE_F_CFG={f}", f"-DE_D_CFG={base.D_MODEL}", "-DE_LOOPS_CFG=4", f"-DX5V6_G={groups}", f"-DX5V6_R={loops}",
           f"-DX5V6_MOE_E={moe_e}", f"-DX5V6_MOE_EXPERT={moe_expert}", f"-DX5V6_MOE_ROUTER_GEMV={int(moe_router_gemv)}", f"-DX5V6_A2={int(moe_e in A2_E)}"]
    if engram_rows12:
        cmd.append("-DX5V6_ENGRAM_ROWS12=1")
    if vocab != 8192:
        cmd.append(f"-DX5V6_VOCAB={vocab}")
    if ctx != 128:
        cmd.append(f"-DX5V6_CTX={ctx}")
    cmd.extend(["-I" + str(cdir), str(cdir / "host_engram_replay.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(out)])
    subprocess.run(cmd, check=True, cwd=ROOT)
    return out


def host_expected_4tok(exe: Path, weights: bytes, prompts: bytes, name: str, d: Path, f: int, build: str, moe_bank: bytes | None = None) -> list[dict[str, Any]]:
    wp, pp = d / f"{name}.bin", d / "prompts.bin"
    wp.write_bytes(weights); pp.write_bytes(prompts)
    argv = [str(exe), str(wp), str(pp)]
    if moe_bank is not None:
        bp = d / "moe_experts.bin"; bp.write_bytes(moe_bank); argv.append(str(bp))
    cp = subprocess.run(argv, check=True, capture_output=True, text=True)
    if cp.stderr and moe_bank is not None:
        (d / "host_route_diagnostics.txt").write_text(cp.stderr)
    lines = [line.strip().split() for line in cp.stdout.strip().splitlines() if line.strip()]
    if len(lines) != 4:
        raise ValueError(f"host oracle returned {len(lines)} lines, expected 4: {cp.stdout!r}")
    res = []
    for line in lines:
        if len(line) != 2:
            raise ValueError(f"host oracle line malformed: {line!r}")
        res.append({"token_id": int(line[0]), "logits_crc32": line[1].lower()})
    if build == "g3l2" and moe_bank is None and f == 1344:      # control: every one of the 4 timed positions equals v5 F1344's
        got = [(r["token_id"], r["logits_crc32"]) for r in res]
        if got != V5_F1344_TOKENS:
            raise ValueError(f"g3l2 host oracle differs from v5 F1344: got {got}, expected {V5_F1344_TOKENS}")
    return res


def write_expected_header(path: Path, expected: dict[str, list[dict[str, Any]]], cases: list[str]) -> str:
    lines = ["#ifndef X5V6_EXPECTED_H", "#define X5V6_EXPECTED_H", "#include <stdbool.h>", "#include <stdint.h>",
             "#include <string.h>", "#define T64_X5V6_REPS 1",
             "static bool x5v6_expected(const char *name, unsigned rep, unsigned tok_idx, unsigned *id, uint32_t *crc) {",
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


def layer_geometry(assets: dict[str, bytes], groups: int, loops: int, moe_e: int = 0, moe_expert: int = 672) -> dict[str, Any]:
    layers = []
    for g in range(groups):
        blob = assets[f"x5v6_core_{g}.bin"]
        if moe_e:
            layers.extend((v["shared_off"], v["shared_bytes"] + v["expert_bytes"])
                          for v in moe.validate_group(blob, moe_e, moe_expert))
        else:
            layers.extend(struct.unpack_from(">II", blob, 16 + i * 8) for i in range(2))
    sizes = [length for _, length in layers]
    cpu_off = 0
    for name in base.ENTRY_MATS:
        rows, cols = base.MAT_SHAPE[name]
        cpu_off = base.align(cpu_off + rows * cols // 2)
        cpu_off = base.align(cpu_off + moe.scale_bytes(rows, cols))
    slot_bytes = base.align(max(sizes))
    return {"moe_e": moe_e, "cart_core_bytes": sum(len(assets[f"x5v6_core_{g}.bin"]) for g in range(groups)),
            "layer_bytes": sizes, "layer_bytes_sum_per_token": sum(sizes), "slot_bytes": slot_bytes, "slots": 3,
            "ring_bytes": 3 * slot_bytes, "cpu_read_offset": cpu_off,
            "slot_rule": f"load k = step*{2 * groups} + group*2 + layer -> slot k%3; slot reusable after load k-3's last pass "
                         f"(loop {loops - 1}) ends"}


def extra_state_bytes(groups: int, loops: int, ctx: int = 128) -> int:
    """Static-state growth over v5's 6 layers / 12 step rows (the 512000 B allowance is calibrated on v5)."""
    layers, steps = 2 * groups, 2 * groups * loops
    kv = (layers - V5_LAYERS) * (2 * 2 * ctx * 64 + 2 * 2 * 2 * ctx * 4)       # kc+vc int8, ks+vs float32 per layer
    model = (layers - V5_LAYERS) * (7 * 24 + 2 * base.D_MODEL * 4) + max(steps - V5_STEPS, 0) * base.D_MODEL * 4
    return kv + model


def session_seconds(groups: int, loops: int, ncases: int) -> float:
    """ANALYTIC wall-time estimate: 128 tokens per case at max(PI bound, generous compute bound) + boot/init allowance."""
    tok_ms = max(2 * groups * PI_MS_PER_LOAD, 2 * groups * loops * CPU_MS_PER_PASS_BOUND)
    return 60.0 + ncases * (128 * tok_ms * 1.05 / 1000.0 + 15.0)


def strip_flat_optin(raw: str, macro: str, blocks_expected: int, marker: str) -> str:
    """Strip flat `#if MACRO` opt-in blocks (keeping any #else legacy part) and the macro's default declaration."""
    out = []
    active = False
    keep = False
    blocks = 0
    for line in raw.splitlines(keepends=True):
        if line == f"#if {macro}\n":
            if active: raise ValueError(f"nested {macro} blocks")
            active, keep, blocks = True, False, blocks + 1
        elif active and line == "#else\n":
            keep = True
        elif active and line == "#endif\n":
            active = False
        elif not active or keep:
            out.append(line)
    if active or blocks != blocks_expected:
        raise ValueError(f"{macro} guard count drift: {blocks} active={active}")
    result = "".join(out)
    if result.count(marker) != 1: raise ValueError(f"{macro} macro declaration drift")
    return result.replace(marker, "")


def strip_stage_check_optin(raw: str) -> str:
    """Strip flat opt-in blocks, preserving the original legacy stage hook."""
    return strip_flat_optin(raw, "X5V6_SD_STAGE_CHECK", 8,
                            "/* Experimental CDB3 schedule; the builder strips this declaration for OFF. */\n"
                            "#ifndef X5V6_SD_STAGE_CHECK\n#define X5V6_SD_STAGE_CHECK 0\n#endif\n")


def strip_router_defer_optin(raw: str) -> str:
    """A2 P3 router-in-fence-wait blocks; every other build compiles the exact pre-P3 source."""
    return strip_flat_optin(raw, "X5V6_A2_ROUTER_DEFER", 11,
                            "#ifndef X5V6_A2_ROUTER_DEFER\n#define X5V6_A2_ROUTER_DEFER 0\n#endif\n")


def strip_emu_optin(raw: str) -> str:
    """ares emulator blocks (IS-Viewer log, no cart check, p5_steady rep 0); every console build compiles the exact pre-EMU source."""
    return strip_flat_optin(raw, "X5V6_EMU", 3,
                            "/* Opt-in ares emulator build (EMULATOR evidence only, never the console); the builder strips it for OFF. */\n"
                            "#ifndef X5V6_EMU\n#define X5V6_EMU 0\n#endif\n")


def strip_pi_fast_optin(raw: str) -> str:
    """Remove the timed DOM1 switches when reproducing the legacy no-switch control."""
    return strip_flat_optin(raw, "X5V6_PI_FAST", 16,
                            "/* Opt-in fast PI DOM1 for the timed decode tokens; the builder strips it for OFF. */\n"
                            "#ifndef X5V6_PI_FAST\n#define X5V6_PI_FAST 0\n#endif\n")


def staged_main_bytes(*, vi_off: bool, a2: bool = False, stage_check: bool = False, router_defer: bool = False,
                      emu: bool = False, pi_fast: bool = False, overlap: bool = False, wcheck: bool = False,
                      cdb3_ovl: bool = False) -> bytes:
    """Default-off compiles *exact* legacy source, including __LINE__ locations.

    #if-disabled blocks otherwise perturb libdragon assert/debug line literals
    and relocations even though no opt-in execution path is reachable.
    """
    import re
    raw=(ROOT / OWN / "x5v6_main.c").read_text()
    if not overlap:
        raw, n = re.subn(r"(?s)/\* X5V6_OVERLAP_BLOCK_BEGIN \*/\n.*?/\* X5V6_OVERLAP_BLOCK_END \*/\n", "", raw)
        if n != 3:
            raise ValueError(f"overlap OFF source stripping drift: {n} blocks")
    if not cdb3_ovl:
        raw, n = re.subn(r"(?s)/\* X5V6_CDB3_OVL_BLOCK_BEGIN \*/\n.*?/\* X5V6_CDB3_OVL_BLOCK_END \*/\n", "", raw)
        if n != 2:
            raise ValueError(f"CDB3 overlap OFF source stripping drift: {n} blocks")
    if not wcheck:
        raw, n = re.subn(r"(?s)/\* X5V6_WCHECK_BLOCK_BEGIN \*/\n.*?/\* X5V6_WCHECK_BLOCK_END \*/\n", "", raw)
        if n != 9:
            raise ValueError(f"wcheck OFF source stripping drift: {n} blocks")
    else:
        old = "w7_phys24(m->scales), w7_phys24(q->sums), m->cols / 64, 0);"
        if raw.count(old) != 1:
            raise ValueError("wcheck: rsp_gemv command-word anchor drift")
        raw = raw.replace(old, "w7_phys24(m->scales), w7_phys24(q->sums), m->cols / 64, w7_phys24(wc_sig));")
    if not emu:
        raw = strip_emu_optin(raw)
    if not stage_check:
        raw = strip_stage_check_optin(raw)
    if not router_defer:
        raw = strip_router_defer_optin(raw)
    if not pi_fast:
        raw = strip_pi_fast_optin(raw)
    if vi_off:
        return raw.encode()
    if not a2:
        out_a2, n_a2 = re.subn(r"(?m)^#if X5V6_A2(?: && X5V6_MOE_ROUTER_GEMV)?\n.*?^#endif\n", "", raw, flags=re.DOTALL|re.MULTILINE)
        if n_a2 != 5:
            raise ValueError(f"expected exactly five opt-in A2 regions, found {n_a2}")
        raw=out_a2
    pat=r"(?m)^#if X5V6_VI_OFF\n.*?^#endif\n"
    out,n=re.subn(pat,"",raw,flags=re.DOTALL|re.MULTILINE)
    if n!=5:
        raise ValueError(f"default-off source no longer has exactly five guarded regions: {n}")
    marker=("/* Opt-in only: legacy ROMs compile with identical code when this is zero. */\n"
            "#ifndef X5V6_VI_OFF\n#define X5V6_VI_OFF 0\n#endif\n")
    if out.count(marker)!=1:
        raise ValueError("default-off macro declaration drift")
    return out.replace(marker,"").encode()


def build_one(out: Path, build: str, inputs: dict[str, Any], source_hashes: dict[str, str], prompts_src: Path,
              inst: Path, seed: int, engram: str = "standin", moe_e: int = 0, sd_bram: bool = False, opt: str = "",
              vi_off: bool = False, stage_check: bool = False, moe_shared: int = 672, moe_expert: int = 672,
              moe_router_gemv: bool = False, router_defer: bool = False, router_chunk: int = 128,
              text_pad: int = 0, emu: bool = False, pi_fast: bool = True, overlap: bool = False,
              engram_rows12: bool = False, wcheck: bool = False, wcheck_inject: str = "",
              ffn_data_pad: int = 0, ffn_state_gap_after_gate_bytes: int = 0, vocab: int = 8192, ctx: int = 128,
              pi_pwd: int = 3) -> dict[str, Any]:
    if pi_pwd not in (3, 4):
        raise ValueError('expected 3 for E3fix or 4 for stock')
    groups, loops = BUILDS[build]; f = moe_shared if moe_e else FFN
    validate_ffn_data_pad(ffn_data_pad)
    validate_ffn_state_gap_after_gate_bytes(ffn_state_gap_after_gate_bytes)
    if ffn_data_pad and moe_e:
        raise ValueError("--ffn-data-pad is supported for dense FFN builds only")
    if ffn_data_pad and wcheck:
        raise ValueError("--ffn-data-pad is not supported with --wcheck")
    if ffn_state_gap_after_gate_bytes and moe_e:
        raise ValueError("--ffn-state-gap-after-gate is supported for dense FFN builds only")
    if moe_e and engram == "real" and moe_e not in A2_E:
        raise ValueError("real Engram combines only with A2 MoE 10; legacy 8/14 MoE stays stand-in Engram")
    real = engram == "real"
    if overlap and (moe_e or f != 1344):
        raise ValueError("--overlap v1 needs dense F1344")
    if wcheck and (not pi_fast or moe_e or sd_bram or f != 1344 or build != "g5l2" or not real):
        raise ValueError("--wcheck v1 needs dense g5l2 F1344 real Engram and --pi-fast; no --sd-bram/MoE")
    if wcheck_inject and not wcheck:
        raise ValueError("--wcheck-inject needs --wcheck")
    if stage_check and (build != "g5l2" or not real or moe_e or sd_bram):
        raise ValueError("--sd-stage-check requires dense g5l2 real Engram, non-BRAM CDB3 only")
    if vi_off and (build != "g5l2" or not real or moe_e or sd_bram):
        raise ValueError("--vi-off requires dense g5l2 real Engram, non-BRAM CDB3 only")
    cfg = {"limit": RDRAM_LIMIT}
    cases = ["p5_sd8_hold_steady", "p5_sd8_bram_steady"] if sd_bram else CASES
    sd_cases = ["p5_sd8_hold_steady", "p5_sd8_bram_steady"] if sd_bram else SD_CASES
    steady_cases = cases if sd_bram else STEADY_CASES
    if sd_bram and (build != "g5l2" or not real):
        raise ValueError("sd8_bram requires g5l2 real Engram CDB3 (10 weight DMA gaps)")
    out.mkdir(parents=True, exist_ok=False)
    source, work, oracle_dir = out / "source", out / "build", out / "oracle"
    source.mkdir(); work.mkdir(); oracle_dir.mkdir()
    fsroot = work / "obj/fsroot"; fsroot.mkdir(parents=True)
    assets = {"x5_resident.bin": inputs["x5_resident"]}
    assets.update({f"x5v6_core_{g}.bin": blob for g, blob in enumerate(inputs["x5_cores"])})
    assets.update(engram_real_assets(seed) if real else {"engram_proj.bin": engram_proj_blob(seed)})
    assets["prompts.bin"] = inputs["prompts"]
    for name, data in assets.items():
        (fsroot / name).write_bytes(data)
    hashes = dict(source_hashes)
    hashes.update(staged_source(source, moe_e, router_defer, text_pad, overlap, wcheck,
                                ffn_state_gap_after_gate_bytes, vocab=vocab, ctx=ctx))
    cdir = source / CORE
    (cdir / "main.c").write_bytes(staged_main_bytes(vi_off=vi_off, a2=moe_e in A2_E, stage_check=stage_check,
                                                      router_defer=router_defer, emu=emu, pi_fast=pi_fast, overlap=overlap, wcheck=wcheck))
    hashes["selected_main"] = w7.sha256((cdir / "main.c").read_bytes())
    oracle = compile_oracle(source, work, f, groups, loops, moe_e, moe_expert, moe_router_gemv, vocab=vocab, ctx=ctx)
    tokens_4 = host_expected_4tok(oracle, inputs["x5_full_control"] if overlap else inputs["x5_full"], inputs["prompts"], f"x5v6_{build}_f{f}", oracle_dir, f, build, inputs["moe_experts"])
    expected = {}
    for case in cases:
        if real and case in sd_cases:
            expected[case] = []          # card-dependent: judged by the host replay, not a build-time constant
        elif case in steady_cases:
            expected[case] = tokens_4
        else:
            expected[case] = [tokens_4[3]]
    hashes["generated_expected_header"] = write_expected_header(cdir / "x5v6_expected.h", expected, [c for c in cases if expected[c]])
    if overlap:
        host_check = work / "host_overlap_check"
        cc = shutil.which("cc") or shutil.which("gcc")
        subprocess.run([cc, "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
                        f"-DE_F_CFG={f}", f"-DE_D_CFG={base.D_MODEL}", "-DE_LOOPS_CFG=4", f"-DX5V6_G={groups}",
                        f"-DX5V6_R={loops}", "-I"+str(cdir),
                        str(cdir / "host_overlap_check.c"), str(cdir / "e2e_core.c"),
                        "-lm", "-o", str(host_check)], check=True, cwd=ROOT)
        piped_weights = oracle_dir / "weights_chunked.bin"
        piped_weights.write_bytes(inputs["x5_full"])
        host_run = subprocess.run([str(host_check), str(oracle_dir / f"x5v6_{build}_f{f}.bin"),
                                   str(piped_weights), str(oracle_dir / "prompts.bin")],
                                  capture_output=True, text=True, cwd=ROOT)
        (out / "host_overlap_check.txt").write_text(host_run.stdout + host_run.stderr)
        if host_run.returncode:
            raise RuntimeError(f"host overlap is not bit-exact ({host_run.returncode}):\n"
                               + host_run.stdout + host_run.stderr)
    replay_exe = compile_replay(source, work, f, groups, loops, moe_e=moe_e, moe_expert=moe_expert, moe_router_gemv=moe_router_gemv,
                                engram_rows12=engram_rows12, vocab=vocab, ctx=ctx) if real else None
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
    if stage_check:
        hashes["x5v6_sd_stage_check"] = "main_thread_stage_beg_v1"
    if vi_off:
        hashes["x5v6_vi_off"] = "timed_decode_only_v1"
    if router_defer:
        hashes["x5v6_a2_router_defer"] = f"fence_wait_chunk{router_chunk}_v1"
    if text_pad:
        hashes["x5v6_text_pad"] = str(text_pad)
    if ffn_data_pad:
        hashes["x5v6_ffn_data_pad"] = str(ffn_data_pad)
    if emu:
        hashes["x5v6_emu"] = "ares_isviewer_p5_steady_rep0_v1"
    if pi_fast:
        hashes["x5v6_pi_fast"] = f"dom1_5_{pi_pwd}_15_0_timed_decode_v3_set_before_trace"
    if engram_rows12:
        hashes["x5v6_engram_rows12"] = "15_rows_per_sector_v1"
    if overlap:
        hashes["x5v6_overlap"] = "w7_p1_p2_f1344_seven_x_192_rows"
    if wcheck:
        hashes["x5v6_wcheck"] = "lane_sum_dma_out_fletcher_scale_tail_v1"
        if wcheck_inject:
            hashes["x5v6_wcheck_inject"] = wcheck_inject
    if opt:  # only present for the compiler-flag A/B, so default build ids are unchanged
        hashes["x5v6_opt"] = opt
    # Keep opt-out ROM build IDs (hence ROM bytes) frozen to the pre-overlap
    # revision. Metadata below still records the actual current source hashes;
    # only the embedded compatibility build ID uses the old tracked digests.
    id_hashes = dict(hashes)
    if not (overlap or wcheck):
        compat_paths = {
            "builder_script": "scripts/build_heldout_x5_v6.py",
            OWN + "Makefile": OWN + "Makefile",
            OWN + "x5v6_main.c": OWN + "x5v6_main.c",
            OWN + "x5v6_trace.h": OWN + "x5v6_trace.h",
            "experiments/t64_quality/verify_heldout_x5_v6.py": "experiments/t64_quality/verify_heldout_x5_v6.py",
        }
        for key, rel in compat_paths.items():
            old = subprocess.check_output(["git", "show", f"3e1ce996:{rel}"], cwd=ROOT)
            id_hashes[key] = w7.sha256(old)
    fingerprint = hashlib.sha256(json.dumps(id_hashes, sort_keys=True).encode()).hexdigest()
    build_id = f"t64rom1:x5v6{build}{'real' if real else ''}moe{moe_e}f{f}{fingerprint[:18]}" if moe_e else f"t64rom1:x5v6{build}{'real' if real else ''}f{f}{fingerprint[:18]}"
    cmd = ["make", "-f", str(cdir / "Makefile"), "-j4", f"PROJECT_ROOT={source}", "BUILD_DIR=obj", f"ROM_BUILD_ID={build_id}", f"T64_SOURCE_SHA={subprocess.check_output(['git', 'rev-parse', '--short=8', 'HEAD'], cwd=ROOT, text=True).strip()}",
           f"X5V6_F={f}", f"X5V6_D={base.D_MODEL}", f"X5V6_G={groups}", f"X5V6_R={loops}", f"X5V6_ENGRAM_REAL={int(real)}", f"X5V6_MOE_E={moe_e}", f"X5V6_MOE_EXPERT={moe_expert}", f"X5V6_MOE_ROUTER_GEMV={int(moe_router_gemv)}", f"X5V6_SD_BRAM={int(sd_bram)}", f"X5V6_RDRAM_LIMIT={cfg['limit']}", f"X5V6_OPT={opt}", "all"]
    if os.environ.get("X5V6_PROD") == "1":
        cmd.insert(-1, "X5V6_PROD=1")
    if os.environ.get("X5V6_STATUS_SMALL") == "1":
        cmd.insert(-1, "X5V6_STATUS_SMALL=1")
        hashes["x5v6_status_small"] = "160x32_rom8x8_v1"
    if stage_check:
        cmd.insert(-1, "X5V6_SD_STAGE_CHECK=1")
    if vi_off:
        cmd.insert(-1, "X5V6_VI_OFF=1")
    if moe_e in A2_E:
        cmd.insert(-1, "X5V6_A2=1")
    if text_pad:
        cmd.insert(-1, f"X5V6_TEXT_PAD={text_pad}")
    if ffn_data_pad:
        cmd.insert(-1, f"X5V6_FFN_DATA_PAD={ffn_data_pad}")
    if emu:
        cmd.insert(-1, "X5V6_EMU=1")
    if pi_fast:
        cmd.insert(-1, "X5V6_PI_FAST=1")
        cmd.insert(-1, f"T64_PI_PWD={pi_pwd}")
    if engram_rows12:
        cmd.insert(-1, "X5V6_ENGRAM_ROWS12=1")
    if ctx != 128:
        cmd.insert(-1, f"X5V6_CTX={ctx}")
    if vocab != 8192:
        cmd.insert(-1, f"X5V6_VOCAB={vocab}")
    if overlap:
        cmd.insert(-1, "X5V6_OVERLAP=1")
    if wcheck:
        cmd.insert(-1, "X5V6_WCHECK=1")
        if wcheck_inject:  # mode:step:layer:mat:word
            mode, step, layer, mat, word = wcheck_inject.split(":")
            for key, val in (("X5V6_WCHECK_INJECT", WCHECK_INJECT_MODES[mode]), ("X5V6_WCHECK_INJ_STEP", int(step)),
                             ("X5V6_WCHECK_INJ_LAYER", int(layer)), ("X5V6_WCHECK_INJ_MAT", int(mat)), ("X5V6_WCHECK_INJ_WORD", int(word))):
                cmd.insert(-1, f"{key}={val}")
    if router_defer:
        cmd.insert(-1, "X5V6_A2_ROUTER_DEFER=1")
        if router_chunk != 128:  # chunk-size calibration probe; 128 keeps the P3 make line
            cmd.insert(-1, f"X5V6_ROUTER_CHUNK={router_chunk}")
    if os.environ.get("T64_G3_ROWS_ON_SD") == "1":
        # libdragon mkdfs packs all of obj/fsroot: host steps are done, so move the SD-resident rows out of the ROM image.
        rows = work / "obj/fsroot/g3_rows.bin"
        if rows.is_file(): rows.rename(work / "obj/g3_rows_sd_lba.bin")
    subprocess.run(cmd, cwd=work, env=env, check=True)
    rom_path, elf_path = work / "e2e_decoder_v1.z64", work / "obj/e2e_decoder_v1.elf"
    if not rom_path.is_file() or not elf_path.is_file():
        raise RuntimeError("native build did not produce a ROM and ELF")
    subprocess.run([sys.executable, str(ROOT / "benchmarks/n64/patch_telemetry_rom_header.py"), str(rom_path)], cwd=ROOT, check=True)
    image = bytearray(rom_path.read_bytes())
    image[:4] = bytes.fromhex("801f0705")
    rom_path.write_bytes(image)
    # T64_ALLOW_OVERSIZE_ROM=1: host link/footprint only (D640 primary keeps g3_rows.bin in the ROM until the SD input-row
    # path exists, 32,768 B over 64 MiB); such a ROM cannot be loaded on the SC64.
    oversize_ok = os.environ.get("T64_ALLOW_OVERSIZE_ROM") == "1"
    if moe_e and len(image) > 64 * 1024 * 1024 and not oversize_ok:
        raise ValueError(f"MoE ROM uses {len(image)} B, exceeds 64 MiB SC64 SDRAM")
    if (len(image) >= base.SC64_CART_SIZE and not oversize_ok) or image[0x3B:0x3E] != b"NZL" or build_id.encode() not in image:
        raise ValueError("ROM header, size, or build id check failed")
    final_rom, final_elf = out / f"x5v6_{build}.z64", out / f"x5v6_{build}.elf"
    shutil.copyfile(rom_path, final_rom); shutil.copyfile(elf_path, final_elf)
    alias = subprocess.run([sys.executable, str(ROOT / "scripts/check_icache_alias.py"), "--elf", str(final_elf),
                            *[a for p in ICACHE_PAIRS for a in ("--pair", p)], "--nm", str(inst / "bin/mips64-elf-nm")],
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
    read = {f"x5v6_core_{g}.bin": moe.read_ranges(assets[f"x5v6_core_{g}.bin"], moe_e, moe_expert)
            for g in range(groups)} if moe_e else {}
    cart_bad = moe.cart_window_violations(layout, read)
    if cart_bad:
        hint, usb_end = [], moe.USB_DEBUG_ROM_OFF + moe.USB_DEBUG_RESERVE
        for name, rr in read.items():  # fixable by a gap: layer 0 ends before the window, layer 1 overlaps it
            at = layout[name]["rom_offset"]
            if at + rr[1][1] <= moe.USB_DEBUG_ROM_OFF and at + rr[2][0] < usb_end and at + rr[2][1] > moe.USB_DEBUG_ROM_OFF:
                g = int(name[len("x5v6_core_"):-len(".bin")])
                hint.append(f"--moe-gap {g}:{MOE_GAPS.get(g, 0) + base.align(usb_end - at - rr[2][0])}")
        raise ValueError("runtime-read cart bytes in a reserved window:\n" + "\n".join(cart_bad)
                         + (f"\nrebuild with {' '.join(hint)}" if hint else ""))
    geometry = layer_geometry(assets, groups, loops, moe_e, moe_expert)
    main_cap = 32768 if overlap else TRACE_MAIN_CAP  # overlap events overflow 16384 (Makefile -DX5V6_TRACE_MAIN_CAP)
    trace_bytes = (main_cap + TRACE_ISR_CAP) * 8
    static_state = 2 * 8 * 512 + 512 * 4 + 512 * 4 + 2 * 1344 * 2 + (8 * 512 + 4 * 8 * 512 + 2048 if sd_bram else 0)
    estimate = (len(assets["x5_resident.bin"]) + geometry["ring_bytes"] + (engram_real_sizes()[1] + engram_real_sizes()[2] + real_static_bytes() if real else ENGRAM_PROJ_BYTES) + trace_bytes + static_state
                + RUNTIME_STATE_ESTIMATE + extra_state_bytes(groups, loops, ctx))
    estimate += ffn_state_gap_after_gate_bytes
    if moe_e and moe_router_gemv:
        estimate += 2 * groups * moe_e * 512 * 4
    if overlap:
        estimate += 4096 + 2048 + 2 * f * 4  # RSP output buffers, static RDRAM
    if estimate >= cfg["limit"]:
        raise ValueError(f"F{f} conservative live-asset/state estimate {estimate} exceeds RDRAM limit {cfg['limit']}")
    plan = {}
    for case in cases:
        plan[case] = {"transfers": (2 if moe_e else 1) * 2 * groups * len(inputs["prompt_ids"]),
                      "pi_bytes": geometry["layer_bytes_sum_per_token"] * len(inputs["prompt_ids"]), "max_dma_in_flight": 1}
    manifest = {
        "schema": "tensor64-x5v6-build-v1", "ffn": f, "moe_e": moe_e, "moe_route_source": "prev_token_early" if moe_e else None,
        "moe_route_mode": "per_layer" if moe_e else None, "moe_top_k": 1 if moe_e else 0, "moe_shared": moe_shared if moe_e else 0,
        "moe_expert": moe_expert if moe_e else 0, "moe_router_gemv": bool(moe_router_gemv),
        **({"moe_router_schedule": f"fence_wait_chunk{router_chunk}_v1 (deadline token_end)"} if router_defer else {}),
        "moe_cart_bytes": geometry["cart_core_bytes"] if moe_e else 0,
        "moe_sdram_bytes_used": len(image) if moe_e else 0, "moe_sdram_bytes_available": 64 * 1024 * 1024, "build": build, "groups": groups, "layers_per_group": 2,
        "loops_per_group": loops, "loads_per_step": 2 * groups, "passes_per_step": 2 * groups * loops,
        "rom_name": f"x5v6_{build}", "rom_build_id": build_id,
        "rom_bytes": len(image), "rom_sha256": None, "elf_sha256": w7.zhash(final_elf), "source_ref": SOURCE_REF,
        "source_hashes": hashes, "compat_rom_id_base": "3e1ce996" if not (overlap or wcheck) else None,
        "compat_rom_id_only": not (overlap or wcheck), "seed": seed, "toolchain": toolchain, "expected": expected, "case_ids": cases,
        "sd_cases": sd_cases, "steady_cases": steady_cases,
        "stub_cases": [c for c in cases if c in STUB_CASES],
        "trace_cases": list(cases), "notrace_case": None,
        "trace": {"event_bytes": 8, "main_cap": main_cap, "isr_cap": TRACE_ISR_CAP,
                  "transport": "USB debugf X5TR lines (hex, 16 events/line); SRAM telemetry carries counts and CRC32 of the 8-byte BE records"},
        "engram": engram, "sd_policy": "sd8_bram_lookahead" if sd_bram else "sd8_hold",
        "ffn_data_pad_bytes_per_boundary": ffn_data_pad,
        "ffn_data_layout": ffn_data_layout(ffn_data_pad),
        "ffn_state_gap_after_gate_bytes": ffn_state_gap_after_gate_bytes,
        "ffn_state_gap_scope": ("unused zero-initialized e_state bytes after gate[E_F] and before up[E_F]"
                                if ffn_state_gap_after_gate_bytes else "none; legacy contiguous FFN state layout"),
        "sd_bram_schedule": {"issue_gaps": list(range(8)), "copy_gaps": list(range(1,9)),
                             "weight_loads_per_token": 2 * groups, "consumer": "next token pass1",
                             "sd_read_target": "SC64 BRAM 0x1FFE0000", "bram_slot": 0,
                             "source_evidence": "docs/research_notes/2026-10-21_sd_pi_overlap_physical_results_v1.md"}
                            if sd_bram else None,
        "engram_layout": {"lookups": 8, "orders": [2, 3], "heads": 4, "sector_bytes": 512, "entry_bytes": 128, "row": "32B INT4 + BE FP16 scale",
                   "start_lba": 8192, "last_lba": 524288, "proj_asset": "engram_proj.bin", "proj_sha256": w7.sha256(assets["engram_proj.bin"])} if not real else
                         {"lookups": 8, "orders": [2, 3], "heads": 4, "sector_bytes": 512,
                          "entry_bytes": 34 if engram_rows12 else 128,
                          "per_sector": 15 if engram_rows12 else 4,
                          "stride": 34 if engram_rows12 else 128,
                          "rows_per_table": [1179648, 1179648, 1179648, 1179648, 1966080, 1966080, 1966080, 1966080] if engram_rows12 else [98317, 98317, 98317, 98317, 163841, 163841, 163841, 163841],
                          "rows_o2": 1179648 if engram_rows12 else 98317,
                          "rows_o3": 1966080 if engram_rows12 else 163841,
                          "sectors_needed": 4 * 78644 + 4 * 131072 if engram_rows12 else 4 * 24580 + 4 * 40961,
                          "sectors_o2": 78644 if engram_rows12 else 24580,
                          "sectors_o3": 131072 if engram_rows12 else 40961,
                          "row": "32B INT4 + BE FP16 scale (34 B), scale sanitized on the ROM", "start_lba": 8192,
                          "last_lba": 847055 if engram_rows12 else 270355,
                          "kv_asset": "engram_kv_fused.bin", "kv_sha256": w7.sha256(assets["engram_kv_fused.bin"]),
                          "norms_asset": "engram_norms.bin", "norms_sha256": w7.sha256(assets["engram_norms.bin"]),
                          "gemv": "1024x512 fused K/V INT4 (K = Q6[0..511], V = Q6[512..1023])"},
        "repetitions_per_case": 1, "context_tokens": ctx, "prompt_tokens": 128, "vocab_size": vocab, "plan": plan,
        "geometry": geometry, "rdram_limit_bytes": cfg["limit"], "rdram_strict_bytes": RDRAM_STRICT,
        "rdram_estimate_kind": "conservative input-asset bytes + engram projection + trace buffers + 512000 B state allowance + explicit FFN state gap + KV/model growth over v5's 6 layers; physical high-water is emitted by the ROM",
        "rdram_estimated_bytes": estimate, "asset_layout": layout, "estimated_session_seconds": 0,
        "sram_payload_budget_bytes": 31_900,
        "build_command": cmd, "build_flags": ["-O2", "-fno-fast-math", "-ffp-contract=off", "N64_ROM_ELFCOMPRESS=0",
                                              f"-DE_F_CFG={f}", f"-DE_D_CFG={base.D_MODEL}", "-DE_LOOPS_CFG=4", f"-DX5V6_G={groups}", f"-DX5V6_R={loops}", f"-DX5V6_MOE_E={moe_e}",
                                              f"-DX5V6_RDRAM_LIMIT={cfg['limit']}", f"-DX5V6_SD_BRAM={int(sd_bram)}"],
        "physical_upload_performed": False, "physical_measurement_taken": False,
        "alias_check": f"scripts/check_icache_alias.py --pair {' --pair '.join(ICACHE_PAIRS)} (icache_alias_check.txt)",
        "hotset_audit": "scripts/audit_icache_hotset.py (icache_hotset_audit.txt)",
    }
    if ctx != 128:
        manifest["build_flags"].append(f"-DX5V6_CTX={ctx}")
    if vocab != 8192:
        manifest["build_flags"].append(f"-DX5V6_VOCAB={vocab}")
    if stage_check:
        manifest["sd_stage_check"] = {"enabled": True, "scope": "main-thread STAGE_BEG, sched policy only",
                                      "fail_closed": "sticky sd_stage_failed checked at prepare/token_end/e_step",
                                      "prediction": "freeze before physical upload"}
        manifest["build_flags"].append("-DX5V6_SD_STAGE_CHECK=1")
    if vi_off:
        manifest["vi_off"] = {"enabled": True, "scope": "four_timed_tokens_only",
                              "model_pred_source": "codesign/graphics_interleave_v1/predictions_frozen_v1.json:cdb3_vi_blank_prediction",
                              "frozen_sim_sha256": "a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545"}
    if text_pad:
        manifest["text_pad_bytes"] = text_pad
    if ffn_data_pad:
        manifest["build_flags"].append(f"X5V6_FFN_DATA_PAD={ffn_data_pad}")
        manifest["ffn_data_pad_scope"] = "zero bytes before WU and WD in each dense layer record; DMA asset bytes include padding"
    if emu:
        manifest["emu"] = {"enabled": True, "label": "EMULATOR only: ares IS-Viewer log, cart_init skipped, p5_steady rep 0",
                           "console": "never upload (no SD cases; the strict verifier fails it)"}
        manifest["build_flags"].append("-DX5V6_EMU=1")
    if overlap:
        manifest["overlap"] = {"enabled": True, "chunk_rows": 192, "chunks": 7,
                               "head_pipeline": "W7 P1", "ffn_pipeline": "W7 P2",
                               "source_evidence": "docs/research_notes/2026-10-20_w7_overlap_results_v1.md",
                               "trace_events": ["OVL_KEY_ISSUE", "OVL_KEY_DONE", "OVL_SOFTMAX",
                                                "OVL_VAL_ISSUE", "OVL_VAL_DONE", "OVL_FFN_ISSUE",
                                                "OVL_FFN_DONE", "OVL_FFN_CPU_BEG", "OVL_FFN_CPU_END"]}
        manifest["build_flags"].append("-DX5V6_OVERLAP=1")
    if wcheck:
        manifest["wcheck"] = {"enabled": True, "inject": wcheck_inject or None, "directory": "T64WCK01 per core file, 352 B per layer",
                             "kernel": "benchmarks/n64/wcheck_v1/wcheck_kernel_transform.py",
                             "design": "docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md"}
        manifest["build_flags"].append("-DX5V6_WCHECK=1")
    if pi_fast:
        manifest["pi_fast"] = {"enabled": True, "dom1": [5, pi_pwd, 15, 0], "scope": "timed decode tokens only (prefill, logs, SD bring-up at 5,5,15,1)",
                               "gateware_required": "E3fix-ceea59df" if pi_pwd==3 else "stock"}
        manifest["build_flags"].extend(["-DX5V6_PI_FAST=1", f"-DT64_PI_PWD={pi_pwd}"])
    manifest["estimated_session_seconds"] = round(session_seconds(groups, loops, len(cases)), 1)
    manifest["estimated_session_seconds_kind"] = "ANALYTIC: 60 s boot/init + per case 15 s + 128 tokens x max(2G x 93.47 ms PI bound, 2GR x 50 ms) x 1.05"
    (out / "expected.json").write_text(json.dumps({"schema": "tensor64-x5v6-expected-v1", "ffn": f, "cases": expected,
                                                    "prompt_ids": inputs["prompt_ids"]}, indent=2, sort_keys=True) + "\n")
    manifest["expected_sha256"] = w7.sha256((out / "expected.json").read_bytes())
    manifest["rom_sha256"] = w7.zhash(final_rom)
    manifest["rom_file"], manifest["elf_file"] = final_rom.name, final_elf.name
    manifest["build_inputs_sha256"] = w7.sha256(json.dumps(hashes, sort_keys=True).encode())
    manifest["cart_windows"] = {"check": "pass", "usb_debug_rom_off": moe.USB_DEBUG_ROM_OFF,
                                "usb_debug_reserve": moe.USB_DEBUG_RESERVE, "save_rom_off": moe.SAVE_ROM_OFF,
                                "moe_gaps": {str(g): n for g, n in sorted(MOE_GAPS.items())},
                                "read_ranges": {k: v for k, v in sorted(read.items())}}
    w7.json_write(out / "manifest.json", manifest)
    shutil.copyfile(prompts_src, out / "source_prompts.json")
    if real:
        for name in ("engram_kv_fused.bin", "engram_norms.bin"):
            (out / name).write_bytes(assets[name])
        # The replay uses the CPU backend, which expects the original matrix
        # tiling. The overlap ROM alone consumes the chunk-repacked weights.
        (oracle_dir / "weights_full.bin").write_bytes(inputs["x5_full_control"] if overlap else inputs["x5_full"])
        (oracle_dir / "prompts.bin").write_bytes(inputs["prompts"])
        replay_sec = {"exe": str(replay_exe.relative_to(out)) if replay_exe.is_relative_to(out) else str(replay_exe),
                      "weights": "oracle/weights_full.bin", "prompts": "oracle/prompts.bin",
                      "fused": "engram_kv_fused.bin", "norms": "engram_norms.bin"}
        if moe_e:
            replay_sec["moe_experts"] = "oracle/moe_experts.bin"
        manifest["replay"] = replay_sec
        w7.json_write(out / "manifest.json", manifest)
    else:
        (out / "engram_proj.bin").write_bytes(assets["engram_proj.bin"])
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--builds", nargs="+", choices=sorted(BUILDS), default=list(BUILDS))
    ap.add_argument("--prompts", type=Path, default=base.PRIVATE / "e2e_L30_v1/prompts_v1.json")
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--moe-e", type=int, choices=(0, 8, 10, 12, 14), default=0, help="0=dense; 8/14 legacy, 10=A2, 12=A2 fallback (D640)")
    ap.add_argument("--ffn", type=int, default=1344, help="dense FFN width (multiple of 64); default 1344 builds the existing ROMs byte for byte")
    ap.add_argument("--ffn-data-pad", type=int, default=0, metavar="BYTES",
                    help="dense layer-record zero padding before WU and WD (multiple of 64; 0 = none; not with --wcheck)")
    ap.add_argument("--ffn-state-gap-after-gate", type=int, default=0, metavar="BYTES",
                    help="dense e_state unused gap after gate[E_F] and before up[E_F] (multiple of 64; 0 = none)")
    ap.add_argument("--vocab", type=int, choices=(8192, 16384), default=8192,
                    help="embedding/logit rows (8192 default; 16384 = champion 16K vocab)")
    ap.add_argument("--ctx", type=int, choices=(128, 256), default=128,
                    help="KV/rope context tokens (128 default; 256 = champion 256-ctx experiment; prompts stay 128 tokens)")
    ap.add_argument("--moe-shared", type=int, default=672)
    ap.add_argument("--moe-expert", type=int, default=672)
    ap.add_argument("--moe-router-gemv", action="store_true")
    ap.add_argument("--a2-flex-widths", action="store_true", help="opt-in experimental aligned A2 widths; no physical fit claim")
    ap.add_argument("--a2-router-defer", action="store_true",
                    help="A2 P3: run the router in 128-element chunks inside PI fence waits (needs --moe-e 10 --moe-router-gemv)")
    ap.add_argument("--text-pad", type=int, default=0, metavar="BYTES",
                    help="opt-in I-cache layout pad linked between main.o and e2e_core.o (multiple of 32; 0 = none)")
    ap.add_argument("--a2-router-chunk", type=int, choices=(32, 64, 128, 256, 512), default=128,
                    help="A2 P3 router chunk length in elements (chunk-granularity calibration; needs --a2-router-defer)")
    ap.add_argument("--vi-off", action="store_true", help="opt-in CDB3 real g5l2 timed-token VI blanking; defaults OFF")
    ap.add_argument("--sd-stage-check", action="store_true",
                    help="opt-in stage-boundary SD service for dense CDB3 real Engram; defaults OFF")
    ap.add_argument("--emu", action="store_true",
                    help="opt-in ares build: IS-Viewer log, no cart check, p5_steady rep 0 only (EMULATOR; never the console)")
    ap.add_argument("--overlap", action="store_true",
                    help="opt-in dense F1344 W7 head+FFN CPU/RSP overlap (7x192 rows); default OFF")
    ap.add_argument("--pi-fast", action=argparse.BooleanOptionalAction, default=True,
                    help="apply the selected PI timing in timed decode windows (default on)")
    ap.add_argument("--pi-pwd", type=int, choices=(3,4), default=3,
                    help="DOM1 PWD. 3 requires E3fix-ceea59df, 4 is the stock control")
    ap.add_argument("--wcheck", action="store_true",
                    help="opt-in per-pack weight check (RSP lane-sum signature + CPU Fletcher-64 + slow-timing re-read); needs --pi-fast; combines with --overlap; defaults OFF")
    ap.add_argument("--wcheck-inject", default="", metavar="MODE:STEP:LAYER:MAT:WORD",
                    help="test ROM only: one fault (modes code scale norm embed late persist) at model_pass_index STEP, global layer LAYER, matrix MAT, word WORD")
    ap.add_argument("--sd-bram", action="store_true", help="CDB3 g5l2 real Engram BRAM lookahead vs sd8_hold ROM")
    ap.add_argument("--engram", choices=("standin", "real"), default="standin",
                    help="standin = today's 512x512 scratch GEMV; real = SOL11 fused K/V Engram v2 compute (X5V6_ENGRAM_REAL=1)")
    ap.add_argument("--engram-rows12", action="store_true",
                    help="opt-in 12x Engram rows packed 15 rows/sector (needs --engram real); defaults OFF")
    ap.add_argument("--n64-inst", type=Path, default=Path("/Users/tech/.local/share/n64-toolchain"))
    ap.add_argument("--opt", default="", help="extra ROM compiler flags appended last, e.g. '-O3' (default: none = -O2 build)")
    ap.add_argument("--allow-dirty", action="store_true", help="skip the committed-sources check (host experiments only)")
    ap.add_argument("--moe-gap", action="append", default=[], metavar="G:BYTES",
                    help="zero gap before MoE group G's layer-1 record (move it past the USB debug window); "
                         "the post-build cart-window check prints the value to use")
    a = ap.parse_args()
    validate_ffn_data_pad(a.ffn_data_pad)
    validate_ffn_state_gap_after_gate_bytes(a.ffn_state_gap_after_gate)
    if a.ffn_data_pad and a.moe_e:
        raise ValueError("--ffn-data-pad is supported for dense FFN builds only")
    if a.ffn_data_pad and a.wcheck:
        raise ValueError("--ffn-data-pad is not supported with --wcheck")
    if a.ffn_state_gap_after_gate and a.moe_e:
        raise ValueError("--ffn-state-gap-after-gate is supported for dense FFN builds only")
    for spec in a.moe_gap:
        g, n = (int(x) for x in spec.split(":"))
        if not a.moe_e or g in MOE_GAPS or n <= 0 or n % 64:
            raise ValueError(f"--moe-gap {spec}: MoE builds only, one per group, positive multiple of 64")
        if any(g >= BUILDS[b][0] for b in a.builds):
            raise ValueError(f"--moe-gap {spec}: group out of range for {a.builds}")
        MOE_GAPS[g] = n
    if a.ffn != 1344 and (a.moe_e or a.ffn % 64 or a.ffn < 64):
        raise ValueError("--ffn is dense only and must be a positive multiple of 64")
    if a.moe_e in A2_E and (a.moe_shared % 64 or a.moe_expert % 64 or a.moe_shared < 64 or a.moe_expert < 64):
        raise ValueError("MoE FFN widths must be positive multiples of 64")
    if a.moe_e in A2_E and (a.builds != ["g5l2"] or
                            (not a.a2_flex_widths and (a.moe_shared, a.moe_expert) != (704, 640)) or
                            (a.a2_flex_widths and a.moe_expert > a.moe_shared)):
        raise ValueError("A2 requires g5l2 and S704/F640 unless --a2-flex-widths selects aligned widths with expert <= shared")
    if a.a2_router_defer and not (a.moe_e in A2_E and a.moe_router_gemv):
        raise ValueError("--a2-router-defer needs --moe-e 10 --moe-router-gemv")
    if a.text_pad < 0 or a.text_pad % 32 or a.text_pad > 65536:
        raise ValueError("--text-pad must be a multiple of 32 in 0..65536")
    if a.a2_router_chunk != 128 and not a.a2_router_defer:
        raise ValueError("--a2-router-chunk needs --a2-router-defer")
    if a.moe_e in (8,14) and (a.moe_shared, a.moe_expert) != (672,672):
        raise ValueError("legacy MoE-8/14 widths frozen at F672")
    if a.wcheck_inject:
        parts = a.wcheck_inject.split(":")
        if len(parts) != 5 or parts[0] not in WCHECK_INJECT_MODES or not all(x.isdigit() for x in parts[1:]):
            raise ValueError("--wcheck-inject MODE:STEP:LAYER:MAT:WORD with MODE in " + ",".join(WCHECK_INJECT_MODES))
    if a.engram_rows12 and a.engram != "real":
        raise ValueError("--engram-rows12 needs --engram real")
    if not a.allow_dirty:
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", OWN] + SCRIPT_FILES, cwd=ROOT, text=True).strip()
        if dirty:
            raise RuntimeError("refusing to build from dirty or untracked X5 v6 sources; commit them first:\n" + dirty)
    if not a.prompts.is_file():
        raise FileNotFoundError(f"prompt input missing: {a.prompts}")
    root = a.output_root.expanduser()
    for b in a.builds:
        if (root / b).exists():
            raise ValueError(f"output exists; refusing to overwrite: {root / b}")
    root.mkdir(parents=True, exist_ok=True)
    builder_hashes = {"builder_script": w7.sha256(Path(__file__).read_bytes())}
    for rel in SCRIPT_FILES[1:]:
        builder_hashes[rel] = w7.sha256((ROOT / rel).read_bytes()) if (ROOT / rel).exists() else "absent"
    global FFN
    FFN = a.ffn
    set_ffn_width(FFN if not a.moe_e else (704 if a.moe_e in (8,14) else a.moe_shared))
    results = {}
    for b in a.builds:
        groups, loops = BUILDS[b]
        inputs = generate_inputs(a.seed, a.prompts, groups, loops, a.moe_e, a.moe_shared, a.moe_expert, a.overlap, a.wcheck,
                                 a.ffn_data_pad, vocab=a.vocab, ctx=a.ctx)
        results[b] = build_one(root / b, b, inputs, dict(builder_hashes), a.prompts, a.n64_inst, a.seed, a.engram, a.moe_e,
                               a.sd_bram, a.opt, a.vi_off, a.sd_stage_check, a.moe_shared, a.moe_expert, a.moe_router_gemv,
                               a.a2_router_defer, a.a2_router_chunk, a.text_pad, a.emu, a.pi_fast, a.overlap,
                               a.engram_rows12, a.wcheck, a.wcheck_inject, a.ffn_data_pad,
                               a.ffn_state_gap_after_gate, vocab=a.vocab, ctx=a.ctx, pi_pwd=a.pi_pwd)
    summary = {k: {"rom_sha256": v["rom_sha256"], "rom_build_id": v["rom_build_id"], "rom_bytes": v["rom_bytes"],
                   "groups": v["groups"], "loops_per_group": v["loops_per_group"],
                   "rdram_estimated_bytes": v["rdram_estimated_bytes"], "estimated_session_seconds": v["estimated_session_seconds"],
                   "cases": v["case_ids"]} for k, v in results.items()}
    w7.json_write(root / "build_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
