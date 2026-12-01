#!/usr/bin/env python3
"""Export GPTQ group-64 codes + fp16 scales for a Pebble-25M width policy, for
scripts/build_pebble_pack.py --codes.

The adopted λ=0.01 policy's quality (KL 0.017615 bits, argmax 175/192) was measured with
the archived GPTQ quantizer (archive/paperclip-workspace/lead/pebble25-opt/w5-format-probe/
gptq_group64.py, damp 0.01, calibration = pebble25_mixed_quant.CALIBRATION). Packing the
same checkpoint with round-to-nearest gives 2.6x that KL (172/192;
docs/research_notes/2026-12-01_pebble25_gptq_pack.md). This script reproduces the measured
quantization exactly and writes, per matrix: <name>::codes (int8 [rows, cols_padded]),
<name>::scales (float16 [rows, groups], real scale), <name>::bits.

Needs torch + safetensors + tokenizers (e.g. mac.local ~/T64-build/venv-pebble).

Usage:
  python pebble_gptq_codes.py --snap DIR --policy JSON --probe-dir W5PROBE --src QUALITYDIR \
      --out codes.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=Path, required=True)
    ap.add_argument("--sha", default=None,
                    help="expected sha256 of snap/model.safetensors (default: the pinned base checkpoint)")
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    # probe_dir must win: src holds an older gptq_group64.py without 5-bit support.
    for p in reversed((a.probe_dir, a.src, a.probe_dir.parent)):
        sys.path.insert(0, str(p))
    import torch
    import pebble25_mixed_quant as ex
    from gptq_group64 import collect_activations, quantize_gptq_group64
    from wbit_packing import unpack_signed_group64
    torch.set_num_threads(4)

    ex.SNAP = a.snap
    if a.sha:
        ex.SHA = a.sha
    model, tok, _cfg = ex.model_load()
    params = ex.matrices(model)
    doc = json.loads(a.policy.read_text())
    bits_by = doc.get("bits_by_matrix") or doc["adopted_policy_numbers"]["bits_by_matrix"]
    assert set(bits_by) == set(params), "policy names != model matrices"
    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    obs = collect_activations(model, cal, params)

    out: dict[str, np.ndarray] = {}
    for name, p in params.items():
        w = p.detach().float().clone()
        bits = int(bits_by[name])
        _deq, stats, storage = quantize_gptq_group64(w, obs[name], bits, damp_pct=0.01,
                                                     return_storage=True)
        rows, groups = stats["rows"], stats["groups"]
        codes = unpack_signed_group64(storage["code_bytes"], rows, groups, bits)
        scales = np.frombuffer(storage["scale_bytes"], dtype="<f2").reshape(rows, groups)
        out[f"{name}::codes"] = np.asarray(codes, dtype=np.int8).reshape(rows, groups * 64)
        out[f"{name}::scales"] = scales.astype(np.float16)
        out[f"{name}::bits"] = np.array(bits, dtype=np.int16)
        print(f"{name:40s} {bits}b rows {rows} groups {groups} "
              f"codes {stats['signed_codes_sha256'][:12]} scales {stats['scale_sha256'][:12]}",
              flush=True)
    np.savez(a.out, **out)
    print(f"wrote {a.out} sha256 {hashlib.sha256(a.out.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
