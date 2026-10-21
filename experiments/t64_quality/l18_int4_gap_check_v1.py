#!/opt/anaconda3/bin/python3
"""L18 NorMuon INT4 Export-Gap and Parameter Distortion Check (MEASURED-HOST-CPU).

Compares pilot checkpoints C_normuon_s1997 vs C_adamw2e3_s1997:
1. Export path contract analysis: 8x64 INT4 tile symmetric quantization.
2. Per-matrix relative Frobenius error: ||W_quant - W||_F / ||W||_F.
3. Tile scale / outlier ratio: max(|W|) / median(tile_scales) and max(|W|) / mean(tile_scales).
4. Validation NLL rescoring (fixed val seed 1996, n 1024 sequences).
5. Rule-for-verdict gate checking:
   - INT4 val NLL delta (NorMuon - AdamW) <= -0.0098 nats/token.
   - NorMuon per-matrix mean relative error <= 1.25x AdamW.

Pure CPU execution, read-only on model checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.model import fake_quantize_tile_int4


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def audit_matrix_quantization(state_dict: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
    records = []
    for k in sorted(state_dict.keys()):
        v = state_dict[k]
        if not torch.is_tensor(v) or v.ndim != 2:
            continue
        # Skip 1D / non-tileable embedding tables
        if k.startswith("step_embed") or k.startswith("engram.tables"):
            continue
        rows, cols = v.shape
        if rows % 8 != 0 or cols % 64 != 0:
            continue

        w = v.detach().float()
        q = fake_quantize_tile_int4(w, tile_rows=8, tile_cols=64)
        err = q - w
        frob_w = float(w.norm())
        frob_err = float(err.norm())
        rel_frob = frob_err / frob_w if frob_w > 0 else 0.0

        # Tile scale analysis: 8x64 tiles
        w_tiles = w.view(rows // 8, 8, cols // 64, 64).permute(0, 2, 1, 3)
        tile_max = w_tiles.abs().amax(dim=(-2, -1))
        scales = torch.clamp(tile_max / 7.0, min=1e-8)
        max_abs = float(w.abs().max())
        mean_scale = float(scales.mean())
        median_scale = float(scales.median())
        outlier_ratio_median = max_abs / median_scale if median_scale > 0 else 0.0
        outlier_ratio_mean = max_abs / mean_scale if mean_scale > 0 else 0.0
        scale_peak_to_mean = float(scales.max()) / mean_scale if mean_scale > 0 else 0.0

        records.append({
            "name": k,
            "shape": list(v.shape),
            "numel": v.numel(),
            "frob_w": frob_w,
            "frob_err": frob_err,
            "rel_frob": rel_frob,
            "max_abs": max_abs,
            "mean_scale": mean_scale,
            "median_scale": median_scale,
            "outlier_ratio_median": outlier_ratio_median,
            "outlier_ratio_mean": outlier_ratio_mean,
            "scale_peak_to_mean": scale_peak_to_mean,
        })
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--normuon-ckpt", type=Path, required=True)
    ap.add_argument("--adamw-ckpt", type=Path, required=True)
    ap.add_argument("--rescore-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ck_muon = torch.load(args.normuon_ckpt, map_location="cpu", weights_only=False)
    ck_adam = torch.load(args.adamw_ckpt, map_location="cpu", weights_only=False)

    sha_muon = sha256_file(args.normuon_ckpt)
    sha_adam = sha256_file(args.adamw_ckpt)

    records_muon = audit_matrix_quantization(ck_muon["model_state_dict"])
    records_adam = audit_matrix_quantization(ck_adam["model_state_dict"])

    assert len(records_muon) == len(records_adam), f"Matrix count mismatch: {len(records_muon)} vs {len(records_adam)}"

    table = []
    for m, a in zip(records_muon, records_adam):
        assert m["name"] == a["name"], f"Name mismatch: {m['name']} vs {a['name']}"
        ratio = m["rel_frob"] / a["rel_frob"] if a["rel_frob"] > 0 else 1.0
        table.append({
            "name": m["name"],
            "shape": m["shape"],
            "numel": m["numel"],
            "normuon_rel_frob": m["rel_frob"],
            "adamw_rel_frob": a["rel_frob"],
            "ratio_muon_to_adamw": ratio,
            "normuon_max_abs": m["max_abs"],
            "adamw_max_abs": a["max_abs"],
            "normuon_outlier_median": m["outlier_ratio_median"],
            "adamw_outlier_median": a["outlier_ratio_median"],
            "normuon_outlier_mean": m["outlier_ratio_mean"],
            "adamw_outlier_mean": a["outlier_ratio_mean"],
        })

    mean_muon_err = sum(r["normuon_rel_frob"] for r in table) / len(table)
    mean_adam_err = sum(r["adamw_rel_frob"] for r in table) / len(table)
    max_muon_err = max(r["normuon_rel_frob"] for r in table)
    max_adam_err = max(r["adamw_rel_frob"] for r in table)
    mean_err_ratio = mean_muon_err / mean_adam_err

    mean_muon_outlier_med = sum(r["normuon_outlier_median"] for r in table) / len(table)
    mean_adam_outlier_med = sum(r["adamw_outlier_median"] for r in table) / len(table)
    mean_muon_outlier_mean = sum(r["normuon_outlier_mean"] for r in table) / len(table)
    mean_adam_outlier_mean = sum(r["adamw_outlier_mean"] for r in table) / len(table)

    print("=" * 110)
    print("L18 NORMOON INT4 MATRIX QUANTIZATION ERROR AUDIT (MEASURED-HOST-CPU)")
    print("=" * 110)
    print(f"NorMuon checkpoint: {args.normuon_ckpt} (SHA: {sha_muon})")
    print(f"AdamW checkpoint:   {args.adamw_ckpt} (SHA: {sha_adam})")
    print(f"Total tileable 2D weight matrices analyzed: {len(table)}")
    print("-" * 110)
    print(f"{'Tensor Name':36s} | {'Shape':12s} | {'NorMuon RelErr':15s} | {'AdamW RelErr':15s} | {'Err Ratio':10s} | {'Muon OutMed':12s} | {'Adam OutMed':12s}")
    print("-" * 110)
    for r in table:
        print(f"{r['name']:36s} | {str(r['shape']):12s} | {r['normuon_rel_frob']:15.6f} | {r['adamw_rel_frob']:15.6f} | {r['ratio_muon_to_adamw']:10.4f} | {r['normuon_outlier_median']:12.2f} | {r['adamw_outlier_median']:12.2f}")
    print("-" * 110)
    print(f"{'MEAN':36s} | {'':12s} | {mean_muon_err:15.6f} | {mean_adam_err:15.6f} | {mean_err_ratio:10.4f} | {mean_muon_outlier_med:12.2f} | {mean_adam_outlier_med:12.2f}")
    print(f"{'MAX':36s} | {'':12s} | {max_muon_err:15.6f} | {max_adam_err:15.6f} | {max_muon_err/max_adam_err:10.4f} | {max(r['normuon_outlier_median'] for r in table):12.2f} | {max(r['adamw_outlier_median'] for r in table):12.2f}")
    print("=" * 110)

    # Optional rescore data
    rescore_data = None
    verdict = {}
    if args.rescore_json and args.rescore_json.exists():
        rescore_list = json.loads(args.rescore_json.read_text())
        by_dir = {Path(item["run_dir"]).name: item for item in rescore_list}
        rescore_data = by_dir
        print("\nVAL RESCORE SUMMARY (fixed val seed 1996):")
        print("-" * 80)
        for k, item in by_dir.items():
            print(f"  {k:30s}: seqs={item['val_seqs']} general={item['val_nll_general']:.4f} simplewiki={item['val_nll_simplewiki']:.4f} facts={item['val_nll_facts']:.4f}")
        
        # Check rule if both INT4 runs exist
        int4_muon = by_dir.get("int4_weights_qat_normuon")
        int4_adam = by_dir.get("int4_weights_qat_adamw2e3")
        if int4_muon and int4_adam:
            delta_general = int4_muon["val_nll_general"] - int4_adam["val_nll_general"]
            delta_simplewiki = int4_muon["val_nll_simplewiki"] - int4_adam["val_nll_simplewiki"]
            delta_facts = int4_muon["val_nll_facts"] - int4_adam["val_nll_facts"]
            
            gap_pass = delta_general <= -0.0098
            err_pass = mean_err_ratio <= 1.25
            overall_pass = gap_pass and err_pass

            verdict = {
                "delta_val_nll_general": delta_general,
                "delta_val_nll_simplewiki": delta_simplewiki,
                "delta_val_nll_facts": delta_facts,
                "floor_target": -0.0098,
                "gap_pass": gap_pass,
                "mean_relative_error_ratio": mean_err_ratio,
                "error_threshold": 1.25,
                "error_pass": err_pass,
                "overall_pass": overall_pass,
            }
            print("-" * 80)
            print(f"INT4 Gap Delta (NorMuon - AdamW general): {delta_general:+.4f} (floor <= -0.0098: {'PASS' if gap_pass else 'FAIL'})")
            print(f"Mean Relative Error Ratio (NorMuon / AdamW): {mean_err_ratio:.4f} (threshold <= 1.25: {'PASS' if err_pass else 'FAIL'})")
            print(f"RULE-FOR-VERDICT PART C STATUS: {'PASS' if overall_pass else 'FAIL'}")
            print("-" * 80)

    out = {
        "metadata": {
            "normuon_checkpoint": str(args.normuon_ckpt),
            "normuon_sha256": sha_muon,
            "adamw_checkpoint": str(args.adamw_ckpt),
            "adamw_sha256": sha_adam,
            "export_format": "8x64_tile_int4_symmetric_fp16_scale",
            "device": "MEASURED-HOST-CPU",
        },
        "summary": {
            "num_matrices": len(table),
            "normuon_mean_rel_frob": mean_muon_err,
            "adamw_mean_rel_frob": mean_adam_err,
            "ratio_muon_to_adamw": mean_err_ratio,
            "normuon_max_rel_frob": max_muon_err,
            "adamw_max_rel_frob": max_adam_err,
            "normuon_mean_outlier_median": mean_muon_outlier_med,
            "adamw_mean_outlier_median": mean_adam_outlier_med,
            "normuon_mean_outlier_mean": mean_muon_outlier_mean,
            "adamw_mean_outlier_mean": mean_adam_outlier_mean,
        },
        "matrices": table,
        "rescore": rescore_data,
        "verdict": verdict,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2))
        print(f"Wrote audit output to {args.out_json}")


if __name__ == "__main__":
    main()
