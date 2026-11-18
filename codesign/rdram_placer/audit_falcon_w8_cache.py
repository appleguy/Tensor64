"""Independently decode a pinned Falcon W8 bank and compare its GPTQ cache."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np

from codesign.event_sim.falcon_w8_source_tick import BANK_SHA, SOURCE_REV, Entry, entries

MODEL_SHA = "199e9960cd9be797579bd7dfc2b19f72e098e9c4cd3720afd50c815b48080578"
PROJECTIONS = (
    "mamba.in_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mamba.out_proj", "feed_forward.gate_proj",
    "feed_forward.up_proj", "feed_forward.down_proj",
)
NAMES = ("lm_head", *(f"model.layers.{layer}.{p}" for layer in range(24) for p in PROJECTIONS))


def compare(bank: bytes, e: Entry, codes, scales, base, scode):
    """Return counts, rejecting changes to codes, stored scales or padded lanes."""
    groups = e.cols // 32
    rows = e.true_rows
    head = base is None and scode is None
    shape = (rows, 1, 1)
    if codes.shape != (rows, e.cols):
        raise ValueError("code shape drift")
    if head:
        if scales.shape != shape:
            raise ValueError("head scale shape drift")
        base = scales
    else:
        if (base is None or scode is None or base.shape != shape or
                scode.shape != (rows, groups, 1) or scales.shape != scode.shape):
            raise ValueError("body scale shape drift")
        if not np.array_equal(scales, base * scode / 32767):
            raise ValueError("cached effective scales differ from encoded scale rule")
    fp16 = base.reshape(rows).astype(np.float16)
    if not np.all(np.isfinite(fp16) & (fp16 > 0)) or not np.array_equal(fp16, base.reshape(rows)):
        raise ValueError("cache base is not lossless positive binary16")
    base_bits = fp16.view(np.uint16)
    for slab in range(e.count):
        start = slab * e.slab_rows
        count = min(e.slab_rows, rows - start)
        off = e.offset + slab * e.slab_bytes
        for g in range(groups):
            # Walk original group planes and compare source matrix column
            # slices rather than reconstructing the exporter byte stream.
            n = e.slab_rows
            w = np.frombuffer(bank, dtype="i1", count=n * 32, offset=off + g * n * 32).reshape(n, 32)
            m = np.frombuffer(bank, dtype=">u2", count=n * 2,
                              offset=off + e.code_bytes + g * n * 4).reshape(n, 2)
            r = slice(start, start + count)
            if not np.array_equal(w[:count], codes[r, g * 32:(g + 1) * 32]):
                raise ValueError(f"signed code mismatch at slab {slab}, group {g}")
            if not np.array_equal(m[:count, 0], base_bits[r]):
                raise ValueError(f"binary16 row base mismatch at slab {slab}, group {g}")
            q15 = scode[r, g, 0] if not head else np.full(count, 32767)
            if not np.array_equal(m[:count, 1], q15):
                raise ValueError(f"scale code mismatch at slab {slab}, group {g}")
            if np.any(w[count:]) or np.any(m[count:]):
                raise ValueError(f"nonzero padded row at slab {slab}, group {g}")
    return dict(matrices=1, real_codes=rows * e.cols, real_group_metadata=rows * groups,
                padded_rows=e.rows - rows, padded_group_metadata=(e.rows - rows) * groups,
                compared_bank_bytes=e.slab_bytes * e.count)


def audit(bank: bytes, cache: Path):
    import torch
    from experiments.quant_sweep.rsp_numerics import Fmt, QWeight

    directory = entries(bank)
    sha = hashlib.sha256()
    totals = {"body": Counter(), "tied_head": Counter()}
    for name, e in zip(NAMES, directory, strict=True):
        head = name == "lm_head"
        fmt = "w8_lpv_row" if head else "w8_g32"
        key = f"{fmt}.gptq.{name}.pt"
        payload = (cache / key).read_bytes()
        sha.update(f"{key} {hashlib.sha256(payload).hexdigest()}\n".encode("ascii"))
        with torch.serialization.safe_globals([(Fmt, "rsp_numerics.Fmt"), (QWeight, "rsp_numerics.QWeight")]):
            q = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if (type(q) is not QWeight or q.fmt.name != fmt or q.gs != (e.cols if head else 32) or
                head != (q.base is None and q.scode is None)):
            raise ValueError(f"cache kind mismatch: {key}")
        try:
            result = compare(bank, e, *(t.numpy() if t is not None else None
                                       for t in (q.codes, q.scale, q.base, q.scode)))
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        totals["tied_head" if head else "body"].update(result)
    return dict(bank_sha256=BANK_SHA, cache_inventory_sha256=sha.hexdigest(),
                evidence="STATIC_RETAINED_CACHE_TO_BANK", held_source_commit=SOURCE_REV, **totals)


def compare_parameters(bank: bytes, model: Path):
    """Check the separate FP32 nonmatrix plane from the pinned safetensors."""
    from safetensors import safe_open

    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("wrong original model digest")
    off, tok_off = struct.unpack_from(">II", bank, 8 + 13 * 4)
    start = off
    names = ("input_layernorm.weight", "pre_ff_layernorm.weight", "mamba.conv1d.weight",
             "mamba.conv1d.bias", "mamba.dt_bias", "mamba.A_log", "mamba.D")
    keys = [*(f"model.layers.{i}.{n}" for i in range(24) for n in names),
            "model.final_layernorm.weight"]
    with safe_open(model, framework="pt", device="cpu") as data:
        for key in keys:
            source = data.get_tensor(key).float().numpy()
            if key.endswith(".conv1d.weight"):
                source = source[:, 0, :]
            elif key.endswith(".A_log"):
                source = -np.exp(source)
            source = source.astype(">f4").tobytes()
            if off + len(source) > tok_off or bank[off:off + len(source)] != source:
                raise ValueError(f"nonmatrix parameter bytes mismatch: {key}")
            off += len(source)
    if off - start != (24 * 5576 + 512) * 4 or any(bank[off:tok_off]):
        raise ValueError("nonmatrix plane extent or padding mismatch")
    return dict(model_sha256=MODEL_SHA, tensors=len(keys), bytes=off - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--model", type=Path, help="optional exact source model.safetensors")
    a = p.parse_args()
    bank = a.bank.read_bytes()
    result = audit(bank, a.cache)
    if a.model:
        result["nonmatrix_parameters"] = compare_parameters(bank, a.model)
    print(json.dumps(result, indent=2, sort_keys=True))
