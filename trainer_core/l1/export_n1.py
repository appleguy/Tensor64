#!/usr/bin/env python3
"""N1 console weights for sc64/image/pack_n1.py (128 tokens total, prompt + reply).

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
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from . import export, quant
from .architecture import BANKS, HASH_SALTS, ORDERS, RMS_EPS, ROPE_THETA

F32 = ("attention_gain", "ffn_gain", "reread_gain", "final_gain",
       "route_offset", "engram.filter", "route_ema")
W8 = ("embedding.weight",) + tuple(f"core.{i}.router.weight" for i in range(5))


# A 128- or 256-wide hybrid expert is 2 or 4 console experts of 32 private + 32 shared hidden units (entries n*e to n*e+n-1).
# The quantizer takes the hidden units in this order before it chooses scales, so the split below only cuts.
def hidden_order(hidden):
    half = hidden // 2
    return [i for q in range(hidden // 64) for i in (*range(32 * q, 32 * q + 32), *range(half + 32 * q, half + 32 * q + 32))]


def pieces(kind, stack, n):
    """A (64*n)-wide expert stack in hidden_order -> codes, scales, exponents of n times as many 64-wide experts."""
    c, s = stack.codes, stack.scales                # [experts, rows, cols], [experts, 64-column groups, rows // 8]
    E, rows, cols = c.shape
    if kind == "down":                              # columns are hidden units: one scale group per half
        c = c.reshape(E, rows, n, cols // n).transpose(0, 2, 1, 3).reshape(n * E, rows, cols // n)
        s = s.reshape(n * E, 1, rows // 8)
    else:                                           # rows are hidden units
        c = c.reshape(n * E, rows // n, cols)
        s = s.reshape(E, s.shape[1], n, rows // (8 * n)).transpose(0, 2, 1, 3).reshape(n * E, s.shape[1], rows // (8 * n))
    return c, s, np.repeat(np.asarray(stack.exponents, np.uint8), n)


def sha256(path):
    return subprocess.check_output(["zhash", str(path)], text=True).split()[0]


def bank_sizes(rows, o4_bits=18):
    """Infer three-word banks after accounting for four configured four-word banks."""
    if not 10 <= o4_bits <= 24:
        raise SystemExit(f"unexpected engram_o4_bits {o4_bits}")
    four = (1 << o4_bits,) * 4
    o3 = (rows - BANKS[0] - sum(four)) // 3
    if o3 <= 0 or o3 & (o3 - 1) or BANKS[0] + 3 * o3 + sum(four) != rows:
        raise SystemExit(f"unexpected memory table size {rows}")
    return (BANKS[0], o3, o3, o3, *four)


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
    context = pack.header["config"].get("context")
    if context != 128:
        raise SystemExit("N1 console export requires 128 total tokens (prompt + reply), "
                         f"got {context!r}. Other contexts are PC only.")
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model = state["model"]
    arrays, manifest = {}, {}

    hidden = int(pack.header["config"].get("expert_hidden", 64))
    wide = hidden in (128, 256)
    if wide and pack.header["config"].get("hidden_order") != hidden_order(hidden):
        raise SystemExit("a wide pack must be quantized in the console's hidden order (config hidden_order)")

    for entry in pack.header["tensors"]:
        name = entry["name"]
        if entry["kind"] != "w4" or name in W8:
            continue
        m = pack.w4(name)
        stack = isinstance(m, quant.W4Stack)
        if stack and wide:
            codes, scales, exps = pieces(name.rsplit(".", 1)[1], m, hidden // 64)
        else:
            codes, scales = m.codes, m.scales
            exps = np.asarray(m.exponents, np.uint8) if stack else np.uint8(m.exponent)
        arrays[f"{name}.codes"], arrays[f"{name}.scales"], arrays[f"{name}.exp"] = codes, scales, exps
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
    if any(k.endswith("attention.gate_weight") for k in model):   # attention gate: [stem0 stem1 core A-E coda][8 heads][512], the trainer's fake_w8 rounding
        blocks = ("dense.0", "dense.1", *(f"core.{i}" for i in range(5)), "dense.2")
        rows = [quant.quantize_w8(model[f"{b}.attention.gate_weight"].float().numpy()) for b in blocks]
        arrays["attention.gate.codes"] = np.stack([m.codes for m in rows])
        arrays["attention.gate.scales"] = np.stack([m.scales.astype(np.uint16) for m in rows])
        arrays["attention.gate.bias"] = np.stack([model[f"{b}.attention.gate_bias"].float().numpy() for b in blocks])
        manifest.update({f"{b}.attention.gate_{k}": t for b in blocks for k, t in (("weight", "w8"), ("bias", "f32"))})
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
        engram_hash=dict(banks=bank_sizes(len(arrays["engram.rows.weight"]),
                                         int(pack.header["config"].get("engram_o4_bits", 18))),
                         orders=ORDERS, salts=HASH_SALTS),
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
