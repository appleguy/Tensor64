#!/usr/bin/env python3
"""Pebble-25M W5 group64: the missing point on the format fidelity curve.

`PLAN-25M-OPTIMIZATION.md` §5 prices W5 at 40 B/group (15,828,000 B of codes,
1.2300 codes-only tok/s, 18.70% compute headroom at 1 tok/s) but the row is
marked `recorded: false`: nobody has measured what W5 costs numerically at 25M.
The fidelity anchors that exist are W8 5.8812e-4, W6 8.88307e-3 and W4
1.6488061e-1 mean KL, all GPTQ group64 on the pinned checkpoint. This probe
fills W5 with the same quantizer, the same calibration/evaluation prompts and
the same metric, so the row is comparable rather than merely adjacent.

Validity guards (a failure here voids the W5 number, and the script exits 1):
  * identity policy (all 32 bits) reproduces the FP32 reference: KL == 0.0.
  * W8, W6 and W4 reproduce the published anchors. The published anchors are
    the *evaluation* KL values (the plan's 8.88307e-3 is this probe's W6
    evaluation row, not its calibration row - the first run of this probe
    compared against calibration and the guard fired), so the comparison is
    made on the evaluation metric. Same deterministic code path, so a mismatch
    means this is not the same measurement and W5 must not be compared to it.
  * W5 storage: pack -> unpack round-trips the signed codes, the packed codes
    plus FP16 scales equal `total_packed_bytes`, and the exact FP32 decode
    witness holds (`return_storage=True` does all three inside the quantizer).

Host CPU only. No GPU, console, SC64, admission, timing or N64 claim.

Usage: python3 pebble25_w5_probe.py [--out JSON]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent
SRC = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")

# Vendored quantizer/packer first (adds 5 bits); the rest of the harness is
# imported read-only from the Web lane's quality run directory.
sys.path.insert(0, str(WS))
sys.path.insert(1, str(SRC))

import torch                                          # noqa: E402
import pebble25_mixed_quant as ex                     # noqa: E402
from gptq_group64 import collect_activations, quantize_gptq_group64  # noqa: E402
from wbit_packing import physical_bytes               # noqa: E402

torch.set_num_threads(4)

ANCHORS = {"W8-GPTQ": 0.00058812, "W6-GPTQ": 0.00888307, "W4-GPTQ": 0.16488061}
ANCHOR_RTOL = 1e-4
# Plan §5: W5 codes-only stream over every matrix, and the scale overhead.
W5_CODES_BYTES = 15_828_000
W5_TOTAL_BYTES = 16_619_400


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    start = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None

    model, tok, cfg = ex.model_load()
    ex.MODEL = model
    params = ex.matrices(model)
    orig = {n: p.detach().float().clone() for n, p in params.items()}

    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    ev = ex.teacher_cases(model, tok, ex.EVALUATION)
    ex.reference_logits(model, cal)
    ex.reference_logits(model, ev)
    observations = collect_activations(model, cal, params)
    print(f"model loaded, {len(params)} matrices, {len(observations)} calibrated, "
          f"{time.monotonic() - start:.1f} s", flush=True)

    q: dict = {}
    receipts: list[dict] = []
    for name, w in orig.items():
        for bits in (4, 5, 6, 8):
            t = time.monotonic()
            deq, stat, storage = quantize_gptq_group64(
                w, observations[name], bits, damp_pct=0.01, return_storage=True)
            expected = physical_bytes(w.shape[0], w.shape[1], bits)
            assert stat["total_packed_bytes"] == expected["total"], (name, bits)
            assert len(storage["code_bytes"]) == expected["codes"], (name, bits)
            q[(name, bits)] = (deq, stat)
            receipts.append({
                "tensor": name, "bits": bits,
                "code_bytes": len(storage["code_bytes"]),
                "scale_bytes": len(storage["scale_bytes"]),
                "payload_bytes": stat["total_packed_bytes"],
                "signed_codes_sha256": stat["signed_codes_sha256"],
                "scale_sha256": stat["scale_sha256"],
                "code_range": [stat["signed_code_min"], stat["signed_code_max"]],
                "group_sample_output_NMSE": stat["group_sample_output_NMSE"],
                "seconds": round(time.monotonic() - t, 3),
            })
        print(f"quantized {name} at 4/5/6/8 bits", flush=True)

    # Guard 1: identity must be bit-exact against the FP32 reference.
    ex.apply_variant(params, orig, q, {n: 32 for n in params})
    ident = ex.score(model, cal)
    assert ident["mean_KL_bits"] == 0.0 and ident["argmax_match_rate"] == 1.0, ident
    print("guard identity: KL 0.0, argmax 1.0", flush=True)

    results: dict[str, dict] = {}
    for label, bits in (("W8-GPTQ", 8), ("W6-GPTQ", 6), ("W5-GPTQ", 5), ("W4-GPTQ", 4)):
        policy = {n: bits for n in params}
        ret = ex.variant_summary(label, policy, params, orig, q, cal, ev)
        results[label] = ret

    ex.apply_variant(params, orig, q, {n: 32 for n in params})

    # Guard 2: the published anchors must reproduce through this exact path.
    bad = []
    for label, anchor in ANCHORS.items():
        got = results[label]["evaluation"]["mean_KL_bits"]
        if abs(got - anchor) > ANCHOR_RTOL * anchor:
            bad.append({"label": label, "anchor": anchor, "got": got})
    if bad:
        print("ANCHOR MISMATCH:", json.dumps(bad), flush=True)
        print("W5 number is NOT comparable to the published curve; exiting 1")
        return 1

    # Storage: per-width totals over every matrix, and the plan's W5 figures.
    by_bits: dict[int, dict] = {}
    for bits in (4, 5, 6, 8):
        rows = [r for r in receipts if r["bits"] == bits]
        codes = sum(r["code_bytes"] for r in rows)
        scales = sum(r["scale_bytes"] for r in rows)
        by_bits[bits] = {"codes": codes, "scales_fp16": scales, "total": codes + scales}
    assert by_bits[5]["codes"] == W5_CODES_BYTES, by_bits[5]
    assert by_bits[5]["total"] == W5_TOTAL_BYTES, by_bits[5]
    print(f"W5 storage: {by_bits[5]['codes']:,} B codes + {by_bits[5]['scales_fp16']:,} B "
          f"FP16 scales = {by_bits[5]['total']:,} B", flush=True)

    w5 = results["W5-GPTQ"]
    record = {
        "schema": "t64.pebble25.w5_group64_fidelity/1",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "classification": ("HOST-CPU teacher-forced KL on the pinned 25M checkpoint; "
                           "GPTQ group64; no N64/RSP/PI/ROM claim"),
        "checkpoint_sha256": ex.SHA,
        "revision": ex.PIN,
        "harness": {
            "module": str(SRC / "pebble25_mixed_quant.py"),
            "module_sha256": sha(SRC / "pebble25_mixed_quant.py"),
            "vendored_quantizer": str(WS / "gptq_group64.py"),
            "vendored_quantizer_sha256": sha(WS / "gptq_group64.py"),
            "vendored_packer": str(WS / "wbit_packing.py"),
            "vendored_packer_sha256": sha(WS / "wbit_packing.py"),
            "vendor_change": "bits 5 admitted; pack/unpack/physical_bytes otherwise unchanged",
            "calibration_prompts": ex.CALIBRATION,
            "evaluation_prompts": ex.EVALUATION,
            "max_context": ex.MAX_CONTEXT,
            "max_new": ex.MAX_NEW,
            "positions_per_case": ex.MAX_NEW,
            "damp_pct": 0.01,
        },
        "anchors_published": ANCHORS,
        "anchors_reproduced": {k: results[k]["evaluation"]["mean_KL_bits"] for k in ANCHORS},
        "anchor_metric": "evaluation mean KL (teacher-forced, 24 positions x 2 eval prompts)",
        "identity_control": {"mean_KL_bits": ident["mean_KL_bits"],
                             "argmax_match_rate": ident["argmax_match_rate"]},
        "rows": {
            label: {
                "bits": bits,
                "calibration": results[label]["calibration"],
                "evaluation": results[label]["evaluation"],
                "matrix_payload_bytes": results[label]["matrix_payload_bytes"],
            }
            for label, bits in (("W8-GPTQ", 8), ("W6-GPTQ", 6), ("W5-GPTQ", 5), ("W4-GPTQ", 4))
        },
        "w5_storage": by_bits[5],
        "storage_by_bits": {str(k): v for k, v in by_bits.items()},
        "quantizer_tensor_records": receipts,
        "wall_clock_host_cpu_s": round(time.monotonic() - start, 3),
        "not_claimed": [
            "any N64, RSP, PI, ROM or hardware timing",
            "held-out blinded quality beyond five invented prompts",
            "that W5 is admissible under the owner's acceptance criterion (unsettled)",
        ],
    }
    text = json.dumps(record, indent=2) + "\n"
    if out_path:
        out_path.write_text(text)
        print(f"wrote {out_path}")
    print(f"W5 calibration mean KL {w5['calibration']['mean_KL_bits']:.8g} bits "
          f"(max {w5['calibration']['max_KL_bits']:.4g}), argmax "
          f"{w5['calibration']['argmax_match_rate']:.4f}")
    print(f"W5 evaluation  mean KL {w5['evaluation']['mean_KL_bits']:.8g} bits, argmax "
          f"{w5['evaluation']['argmax_match_rate']:.4f}")
    print(f"curve: W8 {results['W8-GPTQ']['calibration']['mean_KL_bits']:.4g} < "
          f"W6 {results['W6-GPTQ']['calibration']['mean_KL_bits']:.4g} < "
          f"W5 {w5['calibration']['mean_KL_bits']:.4g} < "
          f"W4 {results['W4-GPTQ']['calibration']['mean_KL_bits']:.4g}")
    print(f"wall clock (host CPU, labelled): {record['wall_clock_host_cpu_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
