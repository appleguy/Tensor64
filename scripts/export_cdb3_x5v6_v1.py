#!/usr/bin/env python3
"""Export CDB3 PyTorch weights to x5v6 records (HOST / UNCLEAN).

Python is used because this is a PyTorch state_dict consumer. No training,
network, device access or ROM execution occurs here. Example:

  python scripts/export_cdb3_x5v6_v1.py --checkpoint weights.pt \
      --config config.json --out /Volumes/NVM/Tensor64-Private/working/cdb3

The checkpoint must be a plain state_dict, or contain one under `state_dict`
or `model`. Config is a T64CSConfig JSON object. Only the CDB3 graph is supported:
5 groups x 2 blocks x 2 loops, D512, shared704, E10 x F640, tied 8K head,
prev_token_early top-1 raw gate, and Engram v2 (2/3 x 4 x 64).

Tiles use the existing column-group-major 8x64 INT4 / BE Q0.15 ABI. Preserve
the training FP32-scale QAT codes, then round the stored scales to Q0.15
(as the core rand_mat packer does; unlike SOL11 projection requantization).
Norms, routers, step embeddings and lookahead state retain BE float32. Engram
rows use their configured INT4/INT8 + trailing BE float16 scale (or float16), whole rows
per 512-byte sector, independently padded prime-sized tables. No truncation of
704-wide shared FFNs or prime table tails is permitted.

Resident and group files retain T64X5R01 / T64MOE01 layouts. Auxiliary tensors
and learned tables require runtime bindings: the stock synthetic x5v6 C core
does NOT implement the trained graph. HostDecoder is a float-activation CPU
reference over these records, not the C fixed-point oracle or a console claim.
The manifest documents this boundary and retains the UNCLEAN residuals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t64_quality.engram_v2 import hash_multipliers, next_prime
from experiments.t64_quality.t64cs_hybrid import T64CSConfig
from experiments.t64_quality.qat_scales import q15_tile_scale, fp16_row_scale
from scripts import build_heldout_x5_pingpong_v3 as base
from scripts import x5v6_moe as moe
from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles, unpack_tiles

SCHEMA = "t64-cdb3-x5v6-v1"
RESIDUALS = [
    "178 train / 4 validation legacy locked-evaluation hits unresolved",
    "297 train / 2 selection lexical candidates excluded without independent disposition",
    "semantic, near-duplicate, source-family and SFT all-turn scans incomplete",
]
MATS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
PROJS = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
         "shared_ffn.gate_proj", "shared_ffn.up_proj", "shared_ffn.down_proj")
SHAPES = ((512, 512), (128, 512), (128, 512), (512, 512),
          (704, 512), (704, 512), (512, 704))


def cdb3_config(*, rows=(17, 29), max_seq_len=128) -> T64CSConfig:
    """Full CDB3 compute geometry; small prime tables for random host fixtures."""
    return T64CSConfig(
        n_groups=5, n_physical_layers=2, loops=2, shared_ffn_hidden=704,
        num_experts=10, expert_ffn_hidden=640, top_k=1, core_resident=False,
        route_mode="per_layer", moe_route_source="prev_token_early",
        moe_top1_raw_gate=True, use_engram=False, max_seq_len=max_seq_len,
        engram_v2=dict(orders=[2, 3], heads=4, d_head=64, rows=list(rows),
                       table_bits=8, seed=0),
    )


def validate_config(cfg: T64CSConfig) -> dict:
    required = dict(d_model=512, n_heads=8, n_kv_heads=2,
                    head_dim=64, n_groups=5, n_physical_layers=2, loops=2,
                    shared_ffn_hidden=704, num_experts=10, expert_ffn_hidden=640,
                    top_k=1, route_mode="per_layer", use_moe=True,
                    moe_route_source="prev_token_early", moe_top1_raw_gate=True,
                    moe_top1_st_gate=False, use_engram=False, kv_share_loops=False,
                    head_rank=None, head_tied_input=False, loop_inject=False,
                    attn_headwise_gate=False, mask_padding_in_routing=False,
                    engram_after_step=0)
    if cfg.vocab_size not in (2048, 8192):
        raise ValueError(f"unsupported CDB3 vocab_size={cfg.vocab_size!r}; expected 2048 or 8192")
    for key, value in required.items():
        if getattr(cfg, key) != value:
            raise ValueError(f"unsupported CDB3 config {key}={getattr(cfg, key)!r}; expected {value!r}")
    if cfg.group_loop_counts != (2,) * 5 or cfg.max_seq_len < 1:
        raise ValueError("CDB3 requires two loops per group and positive context")
    if not math.isfinite(cfg.rope_base) or cfg.rope_base <= 0 or not math.isfinite(cfg.rms_norm_eps) or cfg.rms_norm_eps <= 0:
        raise ValueError("invalid RoPE base / norm epsilon")
    spec = dict(cfg.engram_v2 or {})
    if (tuple(spec.get("orders", (2, 3))) != (2, 3) or spec.get("heads", 4) != 4
            or spec.get("d_head", 64) != 64 or spec.get("table_bits", 8) not in (4, 8, 16)):
        raise ValueError("CDB3 requires Engram v2 orders 2/3 x 4 heads x 64")
    rows = spec.get("rows", 131071)
    rows = list(rows) if isinstance(rows, (list, tuple)) else [rows, rows]
    if len(rows) != 2 or any(type(n) is not int or n < 2 for n in rows):
        raise ValueError("invalid Engram row counts")
    spec.update(orders=[2, 3], heads=4, d_head=64, rows=[next_prime(n) for n in rows],
                table_bits=spec.get("table_bits", 8), seed=int(spec.get("seed", 0)))
    return spec


def tensor_shapes(cfg: T64CSConfig) -> dict[str, tuple[int, ...]]:
    spec = validate_config(cfg)
    shapes = {"embedding.weight": (cfg.vocab_size, 512), "step_embed.weight": (20, 512),
              "final_norm.weight": (512,), "lookahead.default_h": (512,),
              "lookahead.early_norm.weight": (512,)}
    for layer in range(10):
        p = f"blocks.{layer}."
        shapes.update({p + name + ".weight": shape for name, shape in zip(PROJS, SHAPES)})
        shapes.update({p + name + ".weight": (512,) for name in ("attn_norm", "ffn_norm")})
        shapes[p + "experts.w_gate_up"] = (10, 512, 1280)
        shapes[p + "experts.w_down"] = (10, 640, 512)
        shapes[f"routers.{layer}.weight"] = (10, 512)
    for i in range(8):
        shapes[f"engram.tables.{i}"] = (spec["rows"][i // 4], 64)
    shapes.update({f"engram.{n}.weight": (512, 512) for n in ("k_proj", "v_proj")})
    shapes.update({f"engram.{n}.weight": (512,) for n in ("h_norm", "k_norm")})
    return shapes


def record_specs(cfg: T64CSConfig) -> dict[str, dict]:
    """Expected numerical bindings, independent of file offsets/digests."""
    spec = validate_config(cfg)
    result = {}

    def add(name, kind, key, shape, **extra):
        result[name] = dict(kind=kind, source_key=key, shape=list(shape), **extra)

    add("emb", "int4_q15", "embedding.weight", (cfg.vocab_size, 512), expert=None, part=None)
    add("final_norm", "f32be", "final_norm.weight", (512,))
    for n in ("rope_cos", "rope_sin"):
        add(n, "f32be", "@derived", (cfg.max_seq_len, 32))
    for layer in range(10):
        p = f"blocks.{layer}."
        for name, proj, shape in zip(MATS, PROJS, SHAPES):
            add(f"L{layer}.{name}", "int4_q15", p + proj + ".weight", shape, expert=None, part=None)
        for name in ("attn_norm", "ffn_norm"):
            add(f"L{layer}.{name}", "f32be", p + name + ".weight", (512,))
        for e in range(10):
            for n in moe.FFN_MATS:
                key = p + ("experts.w_down" if n == "wd" else "experts.w_gate_up")
                shape = (512, 640) if n == "wd" else (640, 512)
                add(f"L{layer}.E{e}.{n}", "int4_q15", key, shape, expert=e, part=n)
        add(f"router.{layer}", "f32be", f"routers.{layer}.weight", (10, 512))
    for step in range(20):
        add(f"step.{step}", "f32be", "step_embed.weight", (512,), step=step)
    for n in ("lookahead.default_h", "lookahead.early_norm.weight", "engram.h_norm.weight", "engram.k_norm.weight"):
        add(n, "f32be", n, (512,))
    for n in ("engram.k_proj", "engram.v_proj"):
        add(n, "int4_q15", n + ".weight", (512, 512), expert=None, part=None)
    for i in range(8):
        n = f"engram.tables.{i}"
        bits = spec["table_bits"]
        row_bytes = 64 * bits // 8 + (2 if bits < 16 else 0)
        add(n, "engram_rows", n, (spec["rows"][i // 4], 64), bits=bits,
            order=spec["orders"][i // 4], head=i % 4, row_bytes=row_bytes,
            rows_per_sector=512 // row_bytes, sector_bytes=512,
            row_encoding={4: "offset-binary-high-first-int4+be-f16-scale",
                          8: "signed-int8+be-f16-scale", 16: "be-f16"}[bits],
            hash_multipliers=list(hash_multipliers(spec["orders"][i // 4], i % 4, spec["seed"])))
    return result


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Canonical digest of sorted key/dtype/shape + contiguous native tensor bytes.

    Length-prefixed UTF-8 JSON headers and uint64 byte lengths avoid ambiguous
    concatenation. Tensor bytes are little-endian (the supported PyTorch hosts).
    Includes non-inference buffers, so this identifies the entire source state.
    """
    h = hashlib.sha256(b"t64-state-dict-sha256-v1\0")
    for name, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(t.dtype), list(t.shape)], separators=(",", ":")).encode()
        h.update(struct.pack(">I", len(header)))
        h.update(header)
        raw = t.reshape(-1).view(torch.uint8).numpy()
        h.update(struct.pack(">Q", raw.nbytes))
        h.update(memoryview(raw))
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantize_matrix(w: torch.Tensor) -> tuple[bytes, bytes, dict]:
    """Preserve training QAT codes; round scales into the existing Q15 ABI.

    The bound includes the source half-step plus scale-storage error. Computing
    codes in torch FP32 reproduces source rounding, including exact ties.
    """
    tensor = w.detach().cpu().float().contiguous()
    a = tensor.numpy()
    if a.ndim != 2 or a.shape[0] % 8 or a.shape[1] % 64 or not np.isfinite(a).all():
        raise ValueError("INT4 matrix must be finite and have full 8x64 tiles")
    rows, cols = a.shape
    t = tensor.view(rows // 8, 8, cols // 64, 64).permute(0, 2, 1, 3)
    source_scale = (t.abs().amax(dim=(-2, -1), keepdim=True) / 7).clamp_min(1e-8)
    q = (t / source_scale).round().clamp(-8, 7).numpy().astype(np.float64)
    desired = source_scale.numpy().astype(np.float64)
    tiles = t.numpy().astype(np.float64)
    scales = (q15_tile_scale(source_scale, strict=True)[..., 0, 0].numpy() * 32768).astype(np.int64)
    effective = scales[..., None, None] / 32768.0
    error = np.abs(q * effective - tiles)
    bound = desired / 2 + 8 * np.abs(desired - effective)
    if np.any(error > bound + 1e-7):
        raise ValueError("INT4 reconstruction exceeded quantization bound")
    codes = q.transpose(0, 2, 1, 3).reshape(rows, cols).astype(np.int8)
    c, s = pack_tiles(codes, scales)
    return c, s, dict(max_abs_error=float(error.max()), max_error_bound=float(bound.max()),
                     max_bound_ratio=float((error / bound).max()))


def dequantize_matrix(codes: bytes, scales: bytes, shape) -> torch.Tensor:
    rows, cols = shape
    q, scale = unpack_tiles(codes, scales, rows, cols)
    if np.any(scale < 1) or np.any(scale > 32767):
        raise ValueError("invalid signed Q0.15 scale")
    w = q.reshape(rows // 8, 8, cols // 64, 64).astype(np.float32)
    w *= (scale.astype(np.float32) / 32768)[:, None, :, None]
    return torch.from_numpy(w.reshape(rows, cols))


def append_aligned(blob: bytearray, data: bytes, alignment=64) -> int:
    off = base.align(len(blob), alignment)
    blob.extend(b"\0" * (off - len(blob)))
    blob.extend(data)
    return off


def pack_table(w: torch.Tensor, bits: int) -> tuple[bytes, dict]:
    a = w.detach().cpu().float().numpy()
    if a.ndim != 2 or a.shape[1] != 64 or not np.isfinite(a).all():
        raise ValueError("invalid Engram table")
    if bits == 16:
        with np.errstate(over="ignore"):
            restored = a.astype(np.float16).astype(np.float32)
        if not np.isfinite(restored).all():
            raise ValueError("Engram FP16 overflow")
        raw = a.astype(">f2").view(np.uint8).reshape(len(a), 128)
        bound = np.maximum(np.abs(a) / 1024, 2 ** -24)
    elif bits in (4, 8):
        qmax = 2 ** (bits - 1) - 1
        desired = np.maximum(np.abs(a).max(axis=1), 1e-8) / qmax
        with np.errstate(over="ignore"):
            scale = fp16_row_scale(torch.from_numpy(desired)).numpy()
        if not np.isfinite(scale).all():
            raise ValueError("Engram row scale overflow")
        q = np.clip(np.rint(a / scale[:, None]), -qmax - 1, qmax).astype(np.int16)
        restored = q.astype(np.float32) * scale[:, None]
        # Half-precision scale rounding can clip the positive extremum.
        bound = np.maximum(scale[:, None] / 2, np.abs(desired - scale)[:, None] * qmax)
        scale_bytes = scale.astype(">f2").view(np.uint8).reshape(len(a), 2)
        if bits == 8:
            payload = q.astype(np.int8).view(np.uint8)
        else:
            # Existing x5r_decode_row ABI: offset binary, even element
            # in the high nibble, then a BE half scale after the codes.
            nib = (q + 8).astype(np.uint8)
            payload = (nib[:, 0::2] << 4) | nib[:, 1::2]
        raw = np.concatenate((payload, scale_bytes), axis=1)
    else:
        raise ValueError("table bits must be 4, 8 or 16")
    row_bytes = raw.shape[1]
    per_sector = 512 // row_bytes
    sectors = np.zeros((math.ceil(len(a) / per_sector), 512), dtype=np.uint8)
    for lane in range(per_sector):
        part = raw[lane::per_sector]
        sectors[:len(part), lane * row_bytes:(lane + 1) * row_bytes] = part
    err = np.abs(restored - a)
    if np.any(err > bound + 1e-7):
        raise ValueError("Engram reconstruction exceeded quantization bound")
    return sectors.tobytes(), dict(row_bytes=row_bytes, rows_per_sector=per_sector,
        sector_bytes=512, max_abs_error=float(err.max()), max_error_bound=float(bound.max()),
        max_bound_ratio=float((err / np.maximum(bound, 1e-30)).max()))


def unpack_table(blob: bytes, shape, bits: int) -> torch.Tensor:
    rows, dim = shape
    row_bytes = dim * bits // 8 + (2 if bits < 16 else 0)
    per_sector = 512 // row_bytes
    if len(blob) != math.ceil(rows / per_sector) * 512:
        raise ValueError("Engram table sector extent mismatch")
    sectors = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 512)
    raw = np.empty((rows, row_bytes), dtype=np.uint8)
    for lane in range(per_sector):
        raw[lane::per_sector] = sectors[:len(raw[lane::per_sector]), lane * row_bytes:(lane + 1) * row_bytes]
    if bits == 16:
        a = raw.copy().view(">f2").reshape(rows, dim).astype(np.float32)
    else:
        scales = raw[:, -2:].copy().view(">f2").reshape(rows, 1).astype(np.float32)
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("invalid Engram row scale")
        if bits == 8:
            q = raw[:, :-2].copy().view(np.int8)
        else:
            payload = raw[:, :-2]
            q = np.empty((rows, dim), dtype=np.int8)
            q[:, 0::2] = (payload >> 4).astype(np.int8) - 8
            q[:, 1::2] = (payload & 15).astype(np.int8) - 8
        a = q.astype(np.float32) * scales
    return torch.from_numpy(a)


def export_state_dict(state: Mapping[str, torch.Tensor], cfg: T64CSConfig, out: Path,
                      *, checkpoint_sha256: str | None = None) -> dict:
    """Write records and manifest. Refuse an existing manifest/output file."""
    spec = validate_config(cfg)
    expected = tensor_shapes(cfg)
    telemetry = {f"engram.touched{i}" for i in range(8)}
    if set(expected) - state.keys() or state.keys() - set(expected) - telemetry:
        raise ValueError(f"state keys mismatch: missing={sorted(set(expected) - state.keys())}, "
                         f"unexpected={sorted(state.keys() - set(expected) - telemetry)}")
    for name, shape in expected.items():
        t = state[name]
        if tuple(t.shape) != shape or not t.is_floating_point() or not torch.isfinite(t).all():
            raise ValueError(f"invalid shape/dtype/values for {name}; expected {shape}")
    for name in telemetry & state.keys():
        i = int(name.removeprefix("engram.touched"))
        if state[name].dtype != torch.bool or tuple(state[name].shape) != (spec["rows"][i // 4],):
            raise ValueError(f"invalid telemetry buffer {name}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    filenames = ["x5_resident.bin", "x5_aux.bin", "engram_tables.bin"] + [f"x5_g{g}.bin" for g in range(5)]
    if any((out / n).exists() for n in filenames + ["manifest.json"]):
        raise FileExistsError("export output already exists")
    records, files = {}, {}

    def matrix(name, key, blob, *, expert=None, part=None):
        w = state[key]
        if expert is not None:
            w = w[expert]
            if part in ("wg", "wu"):
                w = w[:, :640] if part == "wg" else w[:, 640:]
            w = w.t()
        c, s, error = quantize_matrix(w)
        desc = dict(kind="int4_q15", shape=list(w.shape), source_key=key,
                    source_shape=list(state[key].shape), expert=expert, part=part,
                    codes_offset=append_aligned(blob, c), codes_bytes=len(c),
                    scales_offset=append_aligned(blob, s), scales_bytes=len(s), **error)
        records[name] = desc

    def floats(name, key, blob, value=None):
        w = state[key] if value is None else value
        a = w.detach().cpu().float().contiguous().numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite float32 export: {name}")
        data = a.astype(">f4").tobytes()
        records[name] = dict(kind="f32be", shape=list(w.shape), source_key=key,
                             offset=append_aligned(blob, data), bytes=len(data), max_abs_error=0.0)

    def publish(filename, blob, names):
        data = bytes(blob)
        (out / filename).write_bytes(data)
        files[filename] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        for n in names:
            records[n]["file"] = filename

    # Resident file's five directory entries remain the existing ABI.
    resident = bytearray(64)
    matrix("emb", "embedding.weight", resident)
    floats("final_norm", "final_norm.weight", resident)
    inv = 1.0 / (cfg.rope_base ** (torch.arange(0, 64, 2).float() / 64))
    angles = torch.outer(torch.arange(cfg.max_seq_len).float(), inv)
    floats("rope_cos", "@derived", resident, angles.cos())
    floats("rope_sin", "@derived", resident, angles.sin())
    entries = [(records["emb"][f"{p}_offset"], records["emb"][f"{p}_bytes"]) for p in ("codes", "scales")]
    entries += [(records[n]["offset"], records[n]["bytes"]) for n in ("final_norm", "rope_cos", "rope_sin")]
    resident[:16] = b"T64X5R01" + struct.pack(">II", 5, 0)
    for i, entry in enumerate(entries):
        struct.pack_into(">II", resident, 16 + 8 * i, *entry)
    publish("x5_resident.bin", resident, list(records))

    for g in range(5):
        shared_records, banks, local_names = [], [], []
        for local in range(2):
            layer = 2 * g + local
            p, rec = f"blocks.{layer}.", bytearray()
            names = []
            for n, proj in zip(MATS, PROJS):
                name = f"L{layer}.{n}"
                matrix(name, p + proj + ".weight", rec)
                names.append(name)
            for n in ("attn_norm", "ffn_norm"):
                name = f"L{layer}.{n}"
                floats(name, p + n + ".weight", rec)
                names.append(name)
            for r in range(2):
                step = g * 4 + r * 2 + local
                name = f"step.{step}"
                floats(name, "step_embed.weight", rec, state["step_embed.weight"][step])
                records[name]["step"] = step
                names.append(name)
            rec.extend(b"\0" * (base.align(len(rec)) - len(rec)))
            shared_records.append(bytes(rec))
            bank = []
            for e in range(10):
                buf = bytearray()
                mats = {}
                for n in moe.FFN_MATS:
                    key = p + ("experts.w_down" if n == "wd" else "experts.w_gate_up")
                    name = f"L{layer}.E{e}.{n}"
                    matrix(name, key, buf, expert=e, part=n)
                    d = records[name]
                    for part in ("codes", "scales"):
                        off, size = d[f"{part}_offset"], d[f"{part}_bytes"]
                        mats[f"{n}.{part}"] = bytes(buf[off:off + size])
                    names.append(name)
                bank.append(mats)
            banks.append(bank)
            local_names.append(names)
        header = bytearray(64)
        header[:16] = b"T64X5G02" + struct.pack(">II", 2, 0)
        for i, rec in enumerate(shared_records):
            off = append_aligned(header, rec)
            struct.pack_into(">II", header, 16 + 8 * i, off, len(rec))
        blob = moe.make_group(bytes(header), banks, 10, 640)
        layout = moe.validate_group(blob, 10, 640)
        names = []
        for local in range(2):
            for n in local_names[local]:
                d = records[n]
                delta = layout[local]["shared_off"] if d.get("expert") is None else (
                    layout[local]["expert_off"] + d["expert"] * layout[local]["expert_bytes"])
                for k in ("offset", "codes_offset", "scales_offset"):
                    if k in d:
                        d[k] += delta
                names.append(n)
        publish(f"x5_g{g}.bin", blob, names)

    aux = bytearray(b"T64CDB31" + b"\0" * 56)
    names = []
    for layer in range(10):
        n = f"router.{layer}"
        floats(n, f"routers.{layer}.weight", aux)
        names.append(n)
    for n in ("lookahead.default_h", "lookahead.early_norm.weight", "engram.h_norm.weight", "engram.k_norm.weight"):
        floats(n, n, aux)
        names.append(n)
    for proj in ("k_proj", "v_proj"):
        name = f"engram.{proj}"
        matrix(name, name + ".weight", aux)
        names.append(name)
    publish("x5_aux.bin", aux, names)

    tables = bytearray()
    names = []
    for i in range(8):
        name = f"engram.tables.{i}"
        data, error = pack_table(state[name], spec["table_bits"])
        records[name] = dict(kind="engram_rows", source_key=name, shape=list(state[name].shape),
            bits=spec["table_bits"], order=spec["orders"][i // 4], head=i % 4,
            hash_multipliers=list(hash_multipliers(spec["orders"][i // 4], i % 4, spec["seed"])),
            row_encoding={4: "offset-binary-high-first-int4+be-f16-scale",
                          8: "signed-int8+be-f16-scale", 16: "be-f16"}[spec["table_bits"]],
            offset=append_aligned(tables, data, 512), bytes=len(data), **error)
        names.append(name)
    publish("engram_tables.bin", tables, names)
    manifest = dict(schema=SCHEMA, evidence="HOST / UNCLEAN", config=asdict(cfg), engram=spec,
        source_state_dict_sha256=state_dict_sha256(state), source_checkpoint_sha256=checkpoint_sha256,
        state_hash_contract="t64-state-dict-sha256-v1; sorted length-prefixed key/dtype/shape and little-endian bytes",
        quantization=dict(matrix="training FP32 QAT INT4 codes preserved; scales stored in Q0.15",
            engram="codes requantized against stored positive FP16 row scale; no sanitizer",
            source_qat_identical=False,
            source_qat_difference="training fake-quant uses FP32 scales; small tensor errors can change discrete routes/tokens"),
        ignored_non_inference_buffers=sorted(telemetry & state.keys()), files=files, records=records,
        residuals=RESIDUALS, runtime=dict(stock_x5v6_trained_graph_ready=False,
            host_activation_precision="float32; no activation or KV integer quantization",
            remaining_bindings=["learned normalized previous-token early routes and default_h",
                "raw selected softmax probability multiplying expert output",
                "learned prime-sized Engram tables, hashes, row scales, k/v projections and norms"],
            physical_validation=False))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_records(out: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Verify the file digests and layout, then decode all manifest tensors."""
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported export manifest")
    cfg = T64CSConfig(**manifest["config"])
    expected = record_specs(cfg)
    if set(manifest["records"]) != set(expected):
        raise ValueError("manifest tensor inventory mismatch")
    for name, spec in expected.items():
        if any(manifest["records"][name].get(k) != v for k, v in spec.items()):
            raise ValueError(f"manifest tensor binding mismatch: {name}")
    required_files = {"x5_resident.bin", "x5_aux.bin", "engram_tables.bin"} | {f"x5_g{i}.bin" for i in range(5)}
    if set(manifest["files"]) != required_files:
        raise ValueError("manifest file inventory mismatch")
    blobs = {}
    for name, desc in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("record file must be a local basename")
        data = (out / name).read_bytes()
        if len(data) != desc["bytes"] or hashlib.sha256(data).hexdigest() != desc["sha256"]:
            raise ValueError(f"record digest/length mismatch: {name}")
        blobs[name] = data
        if name.startswith("x5_g"):
            moe.validate_group(data, 10, 640)
        elif name == "x5_resident.bin" and data[:16] != b"T64X5R01" + struct.pack(">II", 5, 0):
            raise ValueError("bad resident header")
        elif name == "x5_aux.bin" and data[:8] != b"T64CDB31":
            raise ValueError("bad auxiliary header")
    tensors = {}
    ranges = {key: [] for key in blobs}
    for name, d in manifest["records"].items():
        data = blobs[d["file"]]

        def section(part=""):
            off, size = d[part + "offset"], d[part + "bytes"]
            if type(off) is not int or type(size) is not int or off < 0 or size < 0 or off % 64 or off + size > len(data):
                raise ValueError(f"record range/alignment mismatch: {name}")
            for start, end, owner in ranges[d["file"]]:
                if off < end and start < off + size:
                    raise ValueError(f"overlapping records: {owner} and {name}")
            ranges[d["file"]].append((off, off + size, name))
            return data[off:off + size]

        shape = d["shape"]
        if d["kind"] == "int4_q15":
            if d["codes_bytes"] != math.prod(shape) // 2 or d["scales_bytes"] != math.prod(shape) // 256:
                raise ValueError(f"matrix record extent mismatch: {name}")
            tensors[name] = dequantize_matrix(section("codes_"), section("scales_"), shape)
        elif d["kind"] == "f32be":
            if d["bytes"] != math.prod(shape) * 4:
                raise ValueError(f"float record extent mismatch: {name}")
            tensors[name] = torch.from_numpy(np.frombuffer(section(), dtype=">f4").astype(np.float32).reshape(shape))
        elif d["kind"] == "engram_rows":
            if d["offset"] % 512:
                raise ValueError(f"unaligned table: {name}")
            tensors[name] = unpack_table(section(), shape, d["bits"])
        else:
            raise ValueError(f"unknown record kind: {d['kind']}")
        if not torch.isfinite(tensors[name]).all():
            raise ValueError(f"nonfinite decoded record: {name}")
    return manifest, tensors


def reload_state_dict(out: Path) -> dict[str, torch.Tensor]:
    manifest, records = read_records(out)
    cfg = T64CSConfig(**manifest["config"])
    state = {key: torch.zeros(shape) for key, shape in tensor_shapes(cfg).items()}
    for name, w in records.items():
        d = manifest["records"][name]
        key = d["source_key"]
        if key == "@derived":
            continue
        if "step" in d:
            state[key][d["step"]].copy_(w)
        elif d.get("expert") is not None:
            dst = state[key][d["expert"]]
            if d["part"] == "wg":
                dst[:, :640].copy_(w.t())
            elif d["part"] == "wu":
                dst[:, 640:].copy_(w.t())
            else:
                dst.copy_(w.t())
        else:
            state[key].copy_(w)
    for i in range(8):
        state[f"engram.touched{i}"] = torch.zeros(manifest["engram"]["rows"][i // 4], dtype=torch.bool)
    return state


class HostDecoder:
    """Independent incremental float32 graph; weights come only from records.

    reset() starts a new prompt and restores the learned default route state.
    step(token) returns next-token logits and the ten routes USED at this token.
    KV caches are per effective step, as in the source's kv_share_loops=False.
    """
    def __init__(self, out: Path):
        self.manifest, self.w = read_records(out)
        self.cfg = T64CSConfig(**self.manifest["config"])
        self.routers = torch.stack([self.w[f"router.{i}"] for i in range(10)])
        self.reset()

    def reset(self, left_ctx=None):
        self.pos = 0
        self.history = list(left_ctx or [])[-2:]
        self.early = self.w["lookahead.default_h"].clone()
        self.cache = [([], []) for _ in range(20)]

    def norm(self, x, weight):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps) * weight

    def ffn(self, x, prefix):
        return F.linear(F.silu(F.linear(x, self.w[prefix + ".wg"])) *
                        F.linear(x, self.w[prefix + ".wu"]), self.w[prefix + ".wd"])

    def memory(self, token):
        sentinel = self.cfg.vocab_size
        history = ([sentinel] * 2 + self.history + [token])[-3:]
        # C2K training packs documents with ID 0 as the next document's BOS.
        # This is the Engram history mask, not an attention-cache reset.
        # Keep the older 8K export's lookup semantics unchanged.
        if sentinel == 2048:
            if token == 0:
                history[:2] = [sentinel, sentinel]
            elif history[1] == 0:
                history[0] = sentinel
        rows = []
        for i in range(8):
            d = self.manifest["records"][f"engram.tables.{i}"]
            n, mult = d["order"], d["hash_multipliers"]
            h = 0
            for tok, m in zip(history[-n:], mult):
                h ^= (tok * m) & 0xffffffff
            h = (h ^ (h >> 15)) & 0xffffffff
            h = (h * mult[n]) & 0xffffffff
            h ^= h >> 13
            rows.append(self.w[f"engram.tables.{i}"][h % d["shape"][0]])
        return torch.cat(rows)

    @torch.inference_mode()
    def step(self, token: int):
        if not 0 <= token < self.cfg.vocab_size or self.pos >= self.cfg.max_seq_len:
            raise ValueError("token/context outside exported geometry")
        logits = F.linear(self.early, self.routers.reshape(100, 512)).reshape(10, 10)
        probs = logits.softmax(-1)
        # torch.topk preserves the source's tie behavior (not argmax's).
        gates, routes = probs.topk(1, dim=-1)
        routes, gates = routes[:, 0], gates[:, 0]
        x = self.w["emb"][token].clone()
        cos = self.w["rope_cos"][self.pos].repeat(2)
        sin = self.w["rope_sin"][self.pos].repeat(2)

        def rope(t):
            return t * cos + torch.cat((-t[..., 32:], t[..., :32]), -1) * sin

        for step in range(20):
            group, within = divmod(step, 4)
            layer = 2 * group + within % 2
            prefix = f"L{layer}"
            x = x + self.w[f"step.{step}"]
            h = self.norm(x, self.w[prefix + ".attn_norm"])
            q = rope(F.linear(h, self.w[prefix + ".wq"]).view(8, 64))
            k = rope(F.linear(h, self.w[prefix + ".wk"]).view(2, 64))
            v = F.linear(h, self.w[prefix + ".wv"]).view(2, 64)
            keys, values = self.cache[step]
            keys.append(k)
            values.append(v)
            # SDPA has one query, with only prior/current keys in this cache.
            kk = torch.stack(keys, 1).repeat_interleave(4, 0)
            vv = torch.stack(values, 1).repeat_interleave(4, 0)
            a = F.scaled_dot_product_attention(q[:, None, :], kk, vv).reshape(512)
            x = x + F.linear(a, self.w[prefix + ".wo"])
            h = self.norm(x, self.w[prefix + ".ffn_norm"])
            shared = self.ffn(h, prefix)
            if step == 0:
                self.early = self.norm(x + shared, self.w["lookahead.early_norm.weight"])
            expert = self.ffn(h, prefix + f".E{int(routes[layer])}")
            x = x + (shared + expert * gates[layer])
            if step == 0:
                mem = self.memory(token)
                k = F.linear(mem, self.w["engram.k_proj"])
                v = F.linear(mem, self.w["engram.v_proj"])
                gate = torch.sigmoid((self.norm(x, self.w["engram.h_norm.weight"]) *
                                      self.norm(k, self.w["engram.k_norm.weight"])).sum() / math.sqrt(512))
                x = x + gate * v
        self.history = (self.history + [token])[-2:]
        self.pos += 1
        return F.linear(self.norm(x, self.w["final_norm"]), self.w["emb"]), routes.tolist()


def checkpoint_scale_mode(checkpoint, *, allow_scale_gap=False):
    """Reject a declared FP32-scale QAT checkpoint unless explicitly overridden."""
    mode = checkpoint.get("qat_scale") if isinstance(checkpoint, dict) else None
    if mode not in (None, "fp32", "q15"):
        raise ValueError(f"unknown checkpoint qat_scale {mode!r}")
    if mode == "fp32":
        message = "SCALE GAP: checkpoint QAT used FP32 scales; ROM uses Q15/FP16 stored scales"
        if not allow_scale_gap:
            raise ValueError(message + "; pass --allow-scale-gap to export intentionally")
        warnings.warn(message, RuntimeWarning)
    elif mode is None:
        warnings.warn("SCALE GAP UNKNOWN: checkpoint has no qat_scale metadata; source/ROM parity is unverified", RuntimeWarning)
    return mode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--allow-scale-gap", action="store_true",
                        help="Explicitly allow exporting a checkpoint trained with FP32 QAT scales")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    cfg = T64CSConfig(**json.loads(args.config.read_text()))
    validate_config(cfg)
    before = file_sha256(args.checkpoint)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mode = checkpoint_scale_mode(state, allow_scale_gap=args.allow_scale_gap)
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state.get("model", state)))
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        parser.error("checkpoint must contain a tensor state_dict")
    if file_sha256(args.checkpoint) != before:
        raise ValueError("checkpoint changed during load")
    manifest = export_state_dict(state, cfg, args.out, checkpoint_sha256=before)
    manifest["source_qat_scale"] = mode
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(manifest=str(args.out / "manifest.json"), evidence=manifest["evidence"],
        tensors=len(manifest["records"]), source_state_dict_sha256=manifest["source_state_dict_sha256"],
        source_checkpoint_sha256=before, stock_runtime_ready=False)))


if __name__ == "__main__":
    main()
