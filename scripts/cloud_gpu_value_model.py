#!/usr/bin/env python3
"""Cloud GPU value model for the T64 training workload (no network, no spend).

Value = estimated tokens per dollar = rel_speed * BASE_TOK_S * 3600 / price_per_h.
rel_speed is relative to a RunPod Linux RTX 4090 on the compiled L255 recipe
(MEASURED 327.9k tok/s, ledger 16:4x). Only the 5090 (1.28-1.31x) is measured;
every other rel_speed is a spec-derived PRIOR (lo, mid, hi), to be replaced by a
paired 100-step probe before any real use.

Usage: cloud_gpu_value_model.py [live.json]
  live.json = {"RTX 4090": {"price": 0.34, "avail": "NONE"}, ...} from list-gpu-types
  (cloud=COMMUNITY, product=POD); without it the 2026-10-21 01:4x catalog is used.
"""
import json, sys

BASE_TOK_S = 327_900.0
BASE_PRICE = 0.34          # Community RTX 4090 list price, the value baseline
BASE_VALUE = BASE_TOK_S * 3600 / BASE_PRICE
NEED_GB = 18.8 * 1.10      # wave41 arms peak 18.3-18.8 GB (progress.jsonl) + 10 % headroom
# name: (VRAM GB, rel_speed lo, mid, hi, reasoning)
CARDS = {
 "RTX 4090":   (24, 1.00, 1.00, 1.00, "baseline, measured"),
 "RTX 5090":   (32, 1.28, 1.30, 1.31, "MEASURED stage 1; ~SM-count scaling (170/128=1.33): workload is compute/SM-bound, not bandwidth-bound"),
 "RTX 5080":   (16, 0.60, 0.68, 0.80, "84 SM vs 128 (0.66), BW 960 vs 1008; 16 GB cannot hold the 18.8 GB wave arms, only the ~8-9 GB L255 compiled arms"),
 "RTX 3090":   (24, 0.40, 0.45, 0.55, "71 vs 165 dense bf16/fp32-acc TF = 0.43; BW 936"),
 "RTX A5000":  (24, 0.50, 0.60, 0.70, "pro Ampere full-rate fp32-acc: ~111 TF dense = 0.67; BW 768 = 0.76; the only cheap card that might beat the 4090 on value"),
 "RTX A6000":  (48, 0.70, 0.80, 0.95, "155 TF dense = 0.94, BW 768; 48 GB lets big-batch / 817M arms fit"),
 "L40S":       (48, 1.20, 1.50, 1.80, "362 TF dense = 2.2x spec, BW 864; our MFU is 30 % so real gain is far below spec"),
 "RTX 6000 Ada":(48, 1.30, 1.50, 1.80, "142 SM (1.1x SM), 960 GB/s; priced near 4090 x2"),
 "H100 PCIe":  (80, 1.80, 2.40, 3.00, "stage-1 lesson: bigger GPUs only help to the launch/occupancy limit"),
 "RTX 4070 Ti":(12, 0.0, 0.0, 0.0, "12 GB: does not fit any current arm"),
 "RTX 5070":   (12, 0.0, 0.0, 0.0, "12 GB, not in the RunPod catalog on 2026-10-21: does not fit"),
}
# 2026-10-21 01:4x list-gpu-types COMMUNITY/POD read
LIVE = {"RTX 4090": (0.34, "NONE"), "RTX 5090": (0.69, "NONE"), "RTX 5080": (0.39, "LOW"),
        "RTX 3090": (0.22, "NONE"), "RTX A5000": (0.16, "NONE"), "RTX A6000": (0.33, "NONE"),
        "L40S": (0.79, "NONE"), "RTX 6000 Ada": (0.74, "NONE"), "H100 PCIe": (1.99, "NONE"),
        "RTX 4070 Ti": (0.19, "NONE")}

def main():
    live = LIVE
    if len(sys.argv) > 1:
        live = {k: (v["price"], v["avail"]) for k, v in json.load(open(sys.argv[1])).items()}
    print(f"baseline value {BASE_VALUE/1e9:.2f} B tok/$ (Community 4090 ${BASE_PRICE}/h x {BASE_TOK_S:.0f} tok/s); VRAM need >= {NEED_GB:.1f} GB for wave arms")
    print(f"{'card':13}{'GB':>4}{'$/h':>7}{'avail':>6}{'fits':>5}{'speed lo/mid/hi':>17}{'value x4090 (mid)':>19}{'break-even $/h':>16}  verdict")
    for name, (gb, lo, mid, hi, why) in CARDS.items():
        price, av = live.get(name, (None, "n/a"))
        fits = gb >= NEED_GB
        if price is None or mid == 0:
            print(f"{name:13}{gb:>4}{'-':>7}{av:>6}{'Y' if fits else 'N':>5}{'-':>17}{'-':>19}{'-':>16}  {why}"); continue
        val = mid * BASE_TOK_S * 3600 / price / BASE_VALUE
        vlo = lo * BASE_TOK_S * 3600 / price / BASE_VALUE
        be = mid * BASE_PRICE
        grab = "GRAB-CANDIDATE" if (av not in ("NONE", "n/a") and fits and vlo >= 0.9) else ("probe-only" if av not in ("NONE", "n/a") else "no stock")
        if not fits: grab += " (VRAM short for wave arms)"
        print(f"{name:13}{gb:>4}{price:>7.2f}{av:>6}{'Y' if fits else 'N':>5}{f'{lo:.2f}/{mid:.2f}/{hi:.2f}':>17}{val:>19.2f}{be:>16.2f}  {grab}")

if __name__ == "__main__":
    main()
