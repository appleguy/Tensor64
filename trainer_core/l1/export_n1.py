#!/usr/bin/env python3
"""N1 console weight export: checkpoint + scored gptq_act W4 pack -> npz for sc64/image/pack_n1.py.

    python -m trainer_core.l1.export_n1 MODEL.pt GPTQ_ACT.t64pack OUT.npz [--commit HASH]

Formats (successor of the 12-17 role-1/export.py, same npz schema):
  * all W4 matrices and expert stacks: copied byte-exact from the gptq_act pack (the
    weights that the console-gap scorer measured); the pack must name this checkpoint.
    q/k rows are already in the guest half-split layout.
  * embedding.weight (tied output head): per-row W8, quant.quantize_w8.
  * core.{i}.router.weight: per-row W8, quant.quantize_w8.
  * gains, route_offset, engram.filter, route_ema: float32. engram.rows.weight: float16.
<name>.codes int8, <name>.scales uint16 (W4: Q15 [groups,rows//8]; W8: binary16 bits [rows]),
<name>.exp uint8 (W4 only). `meta` is a JSON string.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import export, quant
from .architecture import BANKS, HASH_SALTS, ORDERS, RMS_EPS, ROPE_THETA

F32 = ("attention_gain", "ffn_gain", "reread_gain", "final_gain",
       "route_offset", "engram.filter", "route_ema")
W8 = ("embedding.weight",) + tuple(f"core.{i}.router.weight" for i in range(5))


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bank_sizes(rows):
    """The checkpoint's memory-table banks. Only the 3-word banks grow; their size follows from the row count."""
    o3 = (rows - BANKS[0] - sum(BANKS[4:])) // 3
    if o3 <= 0 or o3 & (o3 - 1) or BANKS[0] + 3 * o3 + sum(BANKS[4:]) != rows:
        raise SystemExit(f"unexpected memory table size {rows}")
    return (BANKS[0], o3, o3, o3, *BANKS[4:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("w4_pack")
    ap.add_argument("out", type=Path)
    ap.add_argument("--commit", default="", help="commit of the tree that runs this export")
    a = ap.parse_args()
    digest = sha256(a.checkpoint)
    pack = export.Pack(a.w4_pack)
    named = pack.header["source"]["checkpoint_sha256"]
    if named != digest:
        raise SystemExit(f"pack was quantized from {named[:12]}, checkpoint is {digest[:12]}")
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model = state["model"]
    arrays, manifest = {}, {}

    for entry in pack.header["tensors"]:
        name = entry["name"]
        if entry["kind"] != "w4" or name in W8:
            continue
        m = pack.w4(name)
        stack = isinstance(m, quant.W4Stack)
        arrays[f"{name}.codes"], arrays[f"{name}.scales"] = m.codes, m.scales
        arrays[f"{name}.exp"] = np.asarray(m.exponents, np.uint8) if stack else np.uint8(m.exponent)
        manifest[name] = "w4_stack" if stack else "w4"

    for name in W8:
        m = quant.quantize_w8(model[name].float().numpy())
        arrays[f"{name}.codes"], arrays[f"{name}.scales"] = m.codes, m.scales.astype(np.uint16)
        manifest[name] = "w8"

    for name in F32:
        arrays[name] = model[name].float().numpy().copy()
        manifest[name] = "f32"
    if any(k.endswith(("q_norm", "k_norm")) for k in model):   # QK-norm (T64_QK_NORM=1): one 64-wide gain per attention, in the console's order
        for kind in ("q_norm", "k_norm"):
            names = [f"{b}.attention.{kind}" for b in ("dense.0", "dense.1", *(f"core.{i}" for i in range(5)), "dense.2")]
            # the q/k rows are in the guest half-split layout (export.py permute_interleaved_to_half_split), so the gains move with them
            arrays[f"attention.{kind}"] = np.stack([model[n].float().numpy() for n in names])[:, np.r_[0:64:2, 1:64:2]]
            manifest.update(dict.fromkeys(names, "f32"))
    arrays["engram.rows.weight"] = model["engram.rows.weight"].numpy().astype(np.float16)
    manifest["engram.rows.weight"] = "f16"

    missing = [k for k in model if k not in manifest]
    if missing:
        raise SystemExit(f"checkpoint tensors not exported: {missing}")

    meta = dict(
        schema="t64-l1-n1-console-weights-v1",
        exporter="trainer_core/l1/export_n1.py", commit=a.commit,
        checkpoint=a.checkpoint, checkpoint_sha256=digest,
        checkpoint_progress=state.get("progress"),
        w4_pack=a.w4_pack, w4_pack_sha256=sha256(a.w4_pack),
        trainer={k: state.get(k) for k in ("run_id", "commit", "trainer_commit", "data_sha")},
        engram_hash=dict(banks=bank_sizes(len(arrays["engram.rows.weight"])), orders=ORDERS, salts=HASH_SALTS),
        config=dict(pack.header["config"], rms_eps=RMS_EPS, rope_theta=ROPE_THETA,
                    w8="embedding/head (tied) and routers; per-row binary16 scale",
                    router_input="int16 at fixed scale 2^8, round half away from zero, clamp +-32767"),
        tensors=manifest,
    )
    arrays["meta"] = np.array(json.dumps(meta, sort_keys=True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **arrays)
    out_sha = sha256(a.out)
    a.out.with_suffix(".npz.json").write_text(json.dumps(
        dict(meta, path=str(a.out), bytes=a.out.stat().st_size, sha256=out_sha), indent=2) + "\n")
    print(f"wrote {a.out} bytes {a.out.stat().st_size} sha256 {out_sha} tensors {len(manifest)}")


if __name__ == "__main__":
    main()
