"""Quantize n1lr W4 tensors with gptq_act (tile-respecting GPTQ + act scale search).

Reads extracted weights_npz and calibrated Hessians (from calibrate_n1lr.py),
quantizes every W4 single matrix and every expert stack plane, validates the
console W4 format, writes an n1lr gptq_act t64pack, and verifies pack roundtrip.

Single matrices that are attention Q/K are stored in exporter half-split row
layout (rows permuted before quantization), matching the old gptq_act pack.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

from .model_config import file_digest

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

STACK_RE = re.compile(r"^core\.(\d+)\.(gate|up|down)$")
SUPPORTED = (0, 1)


def validate_w4(q, shape):
    rows, cols = shape
    groups = (cols + 63) // 64
    errs = []
    if int(q.exponent) not in SUPPORTED:
        errs.append(f"exponent {q.exponent}")
    if q.codes.shape != (rows, cols) or q.codes.dtype != np.int8:
        errs.append(f"codes {q.codes.shape} {q.codes.dtype}")
    if int(q.codes.min()) < -8 or int(q.codes.max()) > 7:
        errs.append("codes out of range")
    if q.scales.shape != (groups, rows // 8) or q.scales.dtype != np.uint16:
        errs.append(f"scales {q.scales.shape} {q.scales.dtype}")
    if int(q.scales.min()) < 1 or int(q.scales.max()) > 32767:
        errs.append("scales out of range")
    dq = q.dequant()
    if dq.shape != (rows, cols) or not np.isfinite(dq).all():
        errs.append("dequant")
    return errs


G = {}


def init_globals(
    weights,
    H_mod,
    H_final,
    H_exp_gate,
    H_exp_up,
    H_exp_down,
    H_up_shared,
    up_shared_keys,
    V,
    order=None,
    blend=1,
):
    G["order"] = order
    G["weights"] = weights
    G["H_mod"] = H_mod
    G["H_final"] = H_final
    G["H_exp_gate"] = H_exp_gate
    G["H_exp_up"] = H_exp_up
    G["H_exp_down"] = H_exp_down
    G["H_up_shared"] = H_up_shared
    G["up_shared_keys"] = list(up_shared_keys)
    G["V"] = V
    G["blend"] = blend


def get_H(key, plane):
    if plane is not None:
        m = STACK_RE.match(key)
        l = int(m.group(1))
        kind = m.group(2)
        return G[f"H_exp_{kind}"][l, plane]
    if key == "embedding.weight":
        return G["H_final"]
    if key in G["up_shared_keys"]:
        l = int(key.split(".")[1])
        return G["H_up_shared"][l]
    return G["H_mod"][key]


def worker(task):
    key, plane = task
    V = G["V"]
    raw = G["weights"][key]
    w = raw[plane] if plane is not None else raw
    w = np.ascontiguousarray(w, dtype=np.float32)
    H = get_H(key, plane)
    if plane is None and (".attention.q." in key or ".attention.k." in key):
        wq = V.quant.permute_interleaved_to_half_split(w, 64)
    else:
        wq = w
    if key == "embedding.weight":
        # 4-bit copies only: exponent 1 holds -16..+14; the console ships the embedding as 8-bit with a per-row scale, unclipped
        n = int(((wq < -15.999) | (wq > 13.999)).sum())
        wq = np.clip(wq, -15.999, 13.999)
        print(f"embedding 4-bit comparison copy: clipped {n} values", flush=True)
    H64 = np.asarray(H, dtype=np.float64)
    o = G["order"]
    if (
        o is not None and plane is not None
    ):  # 128-wide expert: hidden units in console order before any scale is chosen
        kind = key.rsplit(".", 1)[1]
        if kind == "gate":
            wq = np.ascontiguousarray(wq[o])
        elif kind == "down":
            wq, H64 = np.ascontiguousarray(wq[:, o]), H64[np.ix_(o, o)]
    h = np.diag(H64).copy()
    q = V.quantize_w4_gptq(wq, H64, h=h, scale_policy="act", blend=G["blend"])
    errs = validate_w4(q, wq.shape)
    if errs:
        raise AssertionError(f"{key} plane {plane}: {errs}")
    return key, plane, q.codes, q.scales, int(q.exponent)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--run-meta", required=True)
    ap.add_argument("--tree", required=True, type=Path)
    ap.add_argument("--out-pack", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hblend", type=float, default=1)
    args = ap.parse_args(argv)
    if not np.isfinite(args.hblend) or args.hblend < 0:
        ap.error("--hblend must be finite and nonnegative")

    sys.path.insert(0, str(args.tree.resolve()))
    from trainer_core.l1 import export, quant

    from . import w4 as V

    t0 = time.time()
    run_meta = json.loads(Path(args.run_meta).read_text(encoding="utf-8"))
    with np.load(args.weights) as wz:
        wkeys = list(map(str, wz["keys"]))
        weights = {
            k: np.ascontiguousarray(wz[f"W_{i}"], dtype=np.float32)
            for i, k in enumerate(wkeys)
        }
    print(
        f"loaded weights keys={len(wkeys)} elapsed={time.time() - t0:.1f}s", flush=True
    )

    with np.load(args.calib) as cz:
        module_keys = list(map(str, cz["module_keys"]))
        H_mod = {k: cz[f"H_mod_{i}"] for i, k in enumerate(module_keys)}
        H_final = cz["H_final"]
        H_exp_gate = cz["H_exp_gate"]
        H_exp_up = cz["H_exp_up"]
        H_exp_down = cz["H_exp_down"]
        H_up_shared = cz["H_up_shared"]
        up_shared_keys = list(map(str, cz["up_shared_keys"]))
    print(
        f"loaded calib module_keys={len(module_keys)} H_exp_gate={H_exp_gate.shape} "
        f"H_up_shared={H_up_shared.shape} elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    tasks = []
    expected_mats = 0
    for k in wkeys:
        if STACK_RE.match(k):
            planes = weights[k].shape[0]
            for p in range(planes):
                tasks.append((k, p))
            expected_mats += planes
        else:
            tasks.append((k, None))
            expected_mats += 1
    print(
        f"tasks={len(tasks)} matrices={expected_mats} workers={args.workers}",
        flush=True,
    )

    H = int(
        run_meta["moe"][1]
    )  # 128/256-wide experts: console order, as export_n1.hidden_order
    order = (
        [
            i
            for q in range(H // 64)
            for i in (
                *range(32 * q, 32 * q + 32),
                *range(H // 2 + 32 * q, H // 2 + 32 * q + 32),
            )
        ]
        if H in (128, 256)
        else None
    )
    init_globals(
        weights,
        H_mod,
        H_final,
        H_exp_gate,
        H_exp_up,
        H_exp_down,
        H_up_shared,
        up_shared_keys,
        V,
        order,
        args.hblend,
    )
    results = {}
    ctx = mp.get_context("fork")
    done = 0
    with ctx.Pool(args.workers) as pool:
        for key, plane, codes, scales, exp in pool.imap_unordered(
            worker, tasks, chunksize=4
        ):
            results[(key, plane)] = (codes, scales, exp)
            done += 1
            if done % 200 == 0 or done == len(tasks):
                print(
                    f"done {done}/{len(tasks)} elapsed {time.time() - t0:.1f}s",
                    flush=True,
                )

    writer = export.PackWriter(
        {
            "context": int(run_meta.get("ctx", 128)),
            "width": run_meta["width"],
            "vocab": run_meta["vocab"],
            "experts": int(run_meta["moe"][0]),
            "expert_hidden": int(run_meta["moe"][1]),
            "topk": int(run_meta["moe"][2]),
            "passes": int(run_meta.get("passes", 3)),
            "shared_ffn": int(run_meta.get("shared_ffn", 0)),
            "refinement": int(run_meta.get("refinement", 128)),
            "gqa": bool(run_meta.get("gqa", True)),
            "pregate": bool(run_meta.get("pregate", False)),
            "expert_form": run_meta.get("expert_form"),
            **(
                {"engram_o4_bits": int(run_meta["env"]["T64_ENGRAM_O4_BITS"])}
                if run_meta["env"]["T64_ENGRAM_O4_BITS"] != "18"
                else {}
            ),
            **({"hidden_order": order} if order else {}),
            "rope_layout": "guest half-split (q/k projection rows de-interleaved)",
            "quant": "gptq_act (tile-respecting GPTQ + act Q15 scale search, 8x64 tiles)",
        },
        {
            "checkpoint_file": run_meta.get("checkpoint_file"),
            "checkpoint_sha256": run_meta.get("checkpoint_sha256"),
            "checkpoint_progress": run_meta.get("checkpoint_progress"),
            "storage_layout": "guest_half_split_qk",
            "run_meta": str(args.run_meta),
        },
    )
    meta_entries = {}
    for k in wkeys:
        raw = weights[k]
        if STACK_RE.match(k):
            planes = raw.shape[0]
            codes = np.stack([results[(k, p)][0] for p in range(planes)], axis=0)
            scales = np.stack([results[(k, p)][1] for p in range(planes)], axis=0)
            exps = tuple(results[(k, p)][2] for p in range(planes))
            writer.add_w4_stack(k, quant.W4Stack(codes, scales, exps))
            meta_entries[k] = {
                "kind": "stack",
                "shape": list(raw.shape[1:]),
                "planes": planes,
                "exponents_hist": {str(e): exps.count(e) for e in sorted(set(exps))},
            }
        else:
            codes, scales, exp = results[(k, None)]
            writer.add_w4(k, quant.W4(codes, scales, exp))
            meta_entries[k] = {
                "kind": "single",
                "shape": list(raw.shape),
                "planes": 1,
                "exponent": exp,
            }
    outp = Path(args.out_pack)
    outp.parent.mkdir(parents=True, exist_ok=True)
    writer.write(outp)
    print(
        f"wrote pack {outp} bytes {outp.stat().st_size} elapsed {time.time() - t0:.1f}s",
        flush=True,
    )

    # Verify pack roundtrip bit-exact.
    pack = export.Pack(outp)
    entries = [e for e in pack.header["tensors"] if e["kind"] == "w4"]
    if len(entries) != len(wkeys):
        raise AssertionError(f"pack entries {len(entries)} != {len(wkeys)}")
    mats = 0
    for k in wkeys:
        raw = weights[k]
        if STACK_RE.match(k):
            planes = raw.shape[0]
            rd = pack.w4(k)
            mats += planes
            for p in range(planes):
                c, s, e = results[(k, p)]
                pl = rd.plane(p)
                if not (
                    pl.exponent == e
                    and np.array_equal(pl.codes, c)
                    and np.array_equal(pl.scales, s)
                ):
                    raise AssertionError(f"roundtrip mismatch {k} plane {p}")
        else:
            rd = pack.w4(k)
            mats += 1
            c, s, e = results[(k, None)]
            if not (
                rd.exponent == e
                and np.array_equal(rd.codes, c)
                and np.array_equal(rd.scales, s)
            ):
                raise AssertionError(f"roundtrip mismatch {k}")
    if mats != expected_mats:
        raise AssertionError(f"roundtrip matrices {mats} != {expected_mats}")
    print(
        f"pack roundtrip verified: entries={len(entries)} matrices={mats}", flush=True
    )

    meta = {
        "pack": str(outp),
        "pack_bytes": int(outp.stat().st_size),
        "pack_sha256": file_digest(outp),
        "weights": str(args.weights),
        "calib": str(args.calib),
        "run_meta": str(args.run_meta),
        "checkpoint_sha256": run_meta.get("checkpoint_sha256"),
        "entries": len(entries),
        "matrices": mats,
        "elapsed_seconds": round(time.time() - t0, 1),
        "per_key": meta_entries,
    }
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote meta {args.out_meta}", flush=True)


if __name__ == "__main__":
    main()
