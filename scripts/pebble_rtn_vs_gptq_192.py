#!/usr/bin/env python3
"""Score a built Pebble-25M T64PBL01 pack on the 192-position panel, next to GPTQ.

Why: the adopted λ=0.01 policy's quality figures (KL 0.017615 bits, argmax 175/192)
were measured with GPTQ group-64 quantization (archive/.../w5-format-probe), but
scripts/build_pebble_pack.py quantizes with round-to-nearest absmax. This script puts
the actual pack bytes on the same panel so the two can be compared directly.

Method (reuses the archived harness unchanged):
  1. FP32 references on mp.PANEL (8 prompts x 24 positions), exactly as
     pebble25_chosen_policy_192.py builds them.
  2. Control: the GPTQ policy from PEBBLE25_POLICY_DECISION.json must reproduce
     KL 0.017615 / 175 of 192 (PEBBLE25_CHOSEN_POLICY_192.json); otherwise refuse.
  3. The pack: dequantize every quantized tensor with scripts/pebble_pack_ref.py
     and score the same rows.

Needs: torch, safetensors, tokenizers (mac.local tiny21 venv), the pinned FP32
checkpoint, and the archived harness folders. HOST evidence only.

Usage:
  python pebble_rtn_vs_gptq_192.py --snap DIR --pack PACK --policy JSON \
      --probe-dir W5PROBE --src QUALITYDIR [--out RESULT.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=Path, required=True,
                    help="dir with config.json, tokenizer.json, model.safetensors (pinned)")
    ap.add_argument("--sha", default=None,
                    help="expected sha256 of snap/model.safetensors (default: the pinned base checkpoint)")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, required=True,
                    help="archive/paperclip-workspace/lead/pebble25-opt/w5-format-probe")
    ap.add_argument("--src", type=Path, required=True,
                    help="t64-pebble25-quality-20261121 (pebble25_mixed_quant.py)")
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    t0 = time.monotonic()
    # probe_dir must win: src holds an older gptq_group64.py without 5-bit support.
    for p in reversed((a.probe_dir, a.src, a.probe_dir.parent, a.scripts)):
        sys.path.insert(0, str(p))
    import torch
    import pebble25_mixed_quant as ex
    import pebble25_mixed_alloc_probe as mp
    from gptq_group64 import collect_activations, quantize_gptq_group64
    import pebble_pack_ref as ref
    torch.set_num_threads(4)

    ex.SNAP = a.snap
    if a.sha:
        ex.SHA = a.sha
    model, tok, _cfg = ex.model_load()
    params = ex.matrices(model)
    names = list(params)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    bits_by = json.loads(a.policy.read_text())["adopted_policy_numbers"]["bits_by_matrix"]
    assert set(bits_by) == set(names), "policy names != model matrices"
    print(f"model + policy loaded ({time.monotonic() - t0:.1f} s)", flush=True)

    # GPTQ at the policy's own width per matrix (the control path).
    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    obs = collect_activations(model, cal, params)
    quant: dict = {}
    for n, w in orig.items():
        deq, stat, _st = quantize_gptq_group64(w, obs[n], bits_by[n], damp_pct=0.01,
                                               return_storage=True)
        quant[(n, bits_by[n])] = (deq, stat)
    print(f"GPTQ policy quantized ({time.monotonic() - t0:.1f} s)", flush=True)

    # The pack, dequantized from its own bytes; key 100 + bits marks "from pack".
    raw_sha = hashlib.sha256(a.pack.read_bytes()).hexdigest()
    _h, tensors = ref.load_tensors(a.pack, None)
    pack_bits = {}
    _raw, _hh, entries = ref.read_pack(a.pack)
    for e in entries:
        if e["kind"] == 0:
            pack_bits[e["name"]] = e["bits"]
    assert set(pack_bits) == set(names), f"pack tensors differ: {set(pack_bits) ^ set(names)}"
    for n in names:
        assert pack_bits[n] == bits_by[n], (n, pack_bits[n], bits_by[n])
        w = orig[n]
        t = np.asarray(tensors[n], dtype=np.float64)
        t = t.reshape(w.shape[0], -1)[:, : w.shape[1]]
        quant[(n, 100 + pack_bits[n])] = (torch.from_numpy(t.astype(np.float32)), {})
    print(f"pack dequantized, sha {raw_sha[:16]} ({time.monotonic() - t0:.1f} s)", flush=True)

    runs = [mp.greedy_decode(model, tok, text, params, orig, quant, 32) for _k, text in mp.PANEL]
    cases = [{"input_tokens": torch.tensor([r["ids"] + r["tokens"]], dtype=torch.long),
              "start_index": len(r["ids"]) - 1} for r in runs]
    full32 = {n: 32 for n in names}
    refrows = mp.aligned_rows(model, cases, params, orig, quant, full32)

    def measure(policy: dict) -> dict:
        rows = mp.aligned_rows(model, cases, params, orig, quant, policy)
        kls, match, n = [], 0, 0
        for ci in range(len(cases)):
            for s in range(mp.N_NEW):
                kls.append(mp.kl_bits(refrows[ci][s], rows[ci][s]))
                match += int(rows[ci][s].argmax()) == int(refrows[ci][s].argmax())
                n += 1
        return {"positions": n, "argmax_matches": match,
                "mean_KL_bits": float(np.mean(kls)), "max_KL_bits": float(np.max(kls))}

    ident = measure(full32)
    assert ident["mean_KL_bits"] == 0.0 and ident["argmax_matches"] == ident["positions"], ident
    gptq = measure({n: bits_by[n] for n in names})
    pack = measure({n: 100 + bits_by[n] for n in names})
    # Receipt PEBBLE25_CHOSEN_POLICY_192.json: 0.017615 bits, 175/192. Reproduced here as
    # 0.0176320 on torch 2.15 (0.1 % off, argmax exact); allow 0.2 % relative.
    ok_control = (abs(gptq["mean_KL_bits"] - 0.017615) / 0.017615 < 2e-3
                  and gptq["argmax_matches"] == 175)
    res = {
        "schema": "t64.pebble25.pack_vs_gptq_192.v1",
        "pack": str(a.pack), "pack_sha256": raw_sha,
        "identity": ident, "gptq_policy": gptq, "pack_rtn": pack,
        "gptq_control_reproduces_receipt": ok_control,
        "kl_ratio_pack_over_gptq": pack["mean_KL_bits"] / gptq["mean_KL_bits"],
        "seconds": round(time.monotonic() - t0, 1),
        "evidence_class": "HOST (FP32 torch reference, dequantized weights)",
    }
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0 if ok_control else 2


if __name__ == "__main__":
    raise SystemExit(main())
