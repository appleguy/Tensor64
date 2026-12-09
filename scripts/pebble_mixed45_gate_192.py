#!/usr/bin/env python3
"""Mixed 4/5-bit policy: the owner margin gate on the 192 panel.

Why: `pebble_rtn_vs_gptq_192.py` gives KL/argmax but not the owner criterion
("never changes a confident choice"). This script adds the margin gate from
`pebble25_gate_eval.py` for one explicit policy and one built pack:

  violation = a position whose FP32 top-1 margin (logit[top1]-logit[top2]) is
  m and whose policy top-1 differs. A policy passes at tau iff tau > max(m).
  tau* = nextafter(W5's worst-violation margin, +inf) = 0.54917...

Report half = prompts 1,3,5,7 (mixed policies were selected on 0,2,4,6).
Uniform W5 GPTQ is measured as the control that reproduces tau*.

HOST evidence only (FP32 torch reference, dequantized weights).

Usage:
  python3 pebble_mixed45_gate_192.py --snap DIR --policy JSON --pack PACK \
      --probe-dir .../w5-format-probe --src .../t64-pebble25-quality-20261121 \
      --out RESULT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

TAU_STAR = math.nextafter(0.5491704940795898, math.inf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    t0 = time.monotonic()
    for p in reversed((a.probe_dir, a.src, a.probe_dir.parent,
                       Path(__file__).resolve().parent)):
        sys.path.insert(0, str(p))
    import torch
    import pebble25_mixed_quant as ex
    import pebble25_mixed_alloc_probe as mp
    from gptq_group64 import collect_activations, quantize_gptq_group64
    import pebble_pack_ref as ref
    torch.set_num_threads(4)

    ex.SNAP = a.snap
    model, tok, _cfg = ex.model_load()
    params = ex.matrices(model)
    names = list(params)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    bits_by = json.loads(a.policy.read_text())["adopted_policy_numbers"]["bits_by_matrix"]
    assert set(bits_by) == set(names), "policy names != model matrices"

    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    obs = collect_activations(model, cal, params)
    quant: dict = {}
    for n, w in orig.items():
        deq, stat, _st = quantize_gptq_group64(w, obs[n], bits_by[n], damp_pct=0.01,
                                               return_storage=True)
        quant[(n, bits_by[n])] = (deq, stat)
    for n, w in orig.items():
        if (n, 5) not in quant:
            deq, stat, _st = quantize_gptq_group64(w, obs[n], 5, damp_pct=0.01,
                                                   return_storage=True)
            quant[(n, 5)] = (deq, stat)
    print(f"GPTQ policy + uniform-W5 control quantized ({time.monotonic() - t0:.1f} s)", flush=True)

    raw_sha = hashlib.sha256(a.pack.read_bytes()).hexdigest()
    _h, tensors = ref.load_tensors(a.pack, None)
    _raw, _hh, entries = ref.read_pack(a.pack)
    pack_bits = {e["name"]: e["bits"] for e in entries if e["kind"] == 0}
    assert set(pack_bits) == set(names), "pack tensors != model matrices"
    for n in names:
        assert pack_bits[n] == bits_by[n], (n, pack_bits[n], bits_by[n])
        w = orig[n]
        t = np.asarray(tensors[n], dtype=np.float64).reshape(w.shape[0], -1)[:, : w.shape[1]]
        quant[(n, 100 + pack_bits[n])] = (torch.from_numpy(t.astype(np.float32)), {})
    print(f"pack dequantized, sha {raw_sha[:16]} ({time.monotonic() - t0:.1f} s)", flush=True)

    runs = [mp.greedy_decode(model, tok, text, params, orig, quant, 32)
            for _k, text in mp.PANEL]
    cases = [{"input_tokens": torch.tensor([r["ids"] + r["tokens"]], dtype=torch.long),
              "start_index": len(r["ids"]) - 1} for r in runs]
    full32 = {n: 32 for n in names}
    all_idx = list(range(len(mp.PANEL)))

    def aligned(policy, idx):
        return mp.aligned_rows(model, [cases[i] for i in idx], params, orig, quant, policy)

    ref = aligned(full32, all_idx)
    margins: list[list[float]] = []
    for ci in range(len(cases)):
        row = []
        for s in range(mp.N_NEW):
            r = ref[ci][s]
            order = np.argsort(r)
            row.append(float(r[order[-1]] - r[order[-2]]))
        margins.append(row)
    print(f"FP32 references + margins ({time.monotonic() - t0:.1f} s)", flush=True)

    def measure(policy, idx):
        rows = aligned(policy, idx)
        kls, viol = [], []
        match = n = 0
        for cl, ci in enumerate(idx):
            for s in range(mp.N_NEW):
                kls.append(mp.kl_bits(ref[ci][s], rows[cl][s]))
                same = int(rows[cl][s].argmax()) == int(ref[ci][s].argmax())
                match += same
                n += 1
                if not same:
                    viol.append(margins[ci][s])
        viol.sort()
        return {"positions": n, "argmax_matches": match,
                "mean_KL_bits": float(np.mean(kls)),
                "max_KL_bits": float(np.max(kls)),
                "violations": len(viol),
                "worst_violation_margin": (viol[-1] if viol else None),
                "violation_margins": [round(v, 6) for v in viol]}

    out: dict = {}

    def add(tag, policy):
        rec = {"report": measure(policy, mp.REPORT_IDX),
               "full": measure(policy, all_idx)}
        out[tag] = rec
        print(f"{tag}: report {rec['report']['argmax_matches']}/{rec['report']['positions']} "
              f"KL {rec['report']['mean_KL_bits']:.6g} "
              f"worst-viol {rec['report']['worst_violation_margin']}", flush=True)

    add("identity", full32)
    add("w5_gptq", {n: 5 for n in names})
    add("mixed_gptq", {n: bits_by[n] for n in names})
    add("mixed_pack", {n: 100 + bits_by[n] for n in names})

    # tau* is defined by W5's worst violation margin. Derive it from this run's
    # W5 control (the archived receipt value 0.5491704940795898 is reproduced
    # to 2.4e-6 by this torch build; the run's own value is the gate).
    w5w = out["w5_gptq"]["report"]["worst_violation_margin"]
    tau_run = math.nextafter(w5w, math.inf)
    for tag, rec in out.items():
        for half in ("report", "full"):
            r = rec[half]
            r["passes_at_tau_star"] = (r["worst_violation_margin"] is None
                                       or tau_run > r["worst_violation_margin"])
    print(f"tau*(run) = {tau_run!r} (W5 worst {w5w!r}); "
          f"mixed_gptq pass {out['mixed_gptq']['report']['passes_at_tau_star']}",
          flush=True)

    res = {"schema": "t64.pebble25.mixed45_gate_192.v1",
           "policy": str(a.policy), "bits_by_matrix": bits_by,
           "pack": str(a.pack), "pack_sha256": raw_sha,
           "tau_star_receipt": TAU_STAR, "tau_star_run": tau_run,
           "fp32_top1": [int(np.asarray(r).argmax()) for r in ref],
           "fp32_margins": [[round(float(m), 6) for m in row] for row in margins],
           "prompts": [t for _k, t in mp.PANEL],
           "results": out,
           "seconds": round(time.monotonic() - t0, 1),
           "evidence_class": "HOST (FP32 torch reference, dequantized weights)"}
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
