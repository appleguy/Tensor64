#!/usr/bin/env python3
"""Pre-registered SIM-PIPE-UNVALIDATED prediction for the RSP lane-sum signature kernel variant (written BEFORE any build).

Arms (same body as the stopwatch probe, `benchmarks/n64/rsp_stopwatch_probe`):
  baseline   production unpack_preloaded, separate constants v24-v27
  merged     constants v25-v27 merged into v24 e1-e3, no signature (cost of the merge alone)
  sig        merged + one vaddc per vand/vmudl quad (placement P2)
Pipe counts the loop-body issue path only (4 inner blocks = one 2,048-MAC tile); SP DMA, harness setup and RSPQ overhead are outside it.
Usage: predict_pipe.py [OUT_JSON]
"""
import json
import sys
from pathlib import Path

import lanesum_transform as lt

price = lt.price
text = lt.kernel_text()
base = price.resid.inner_block_cycles(text)
prod_mac = lt.production_macro(text)
arms = {
    "baseline": price._tile_cycles(text, prod_mac),
    "merged": price._tile_cycles(text, lt.merged_macro(text)),
    "sig": price._tile_cycles(text, lt.variant_macro(text)),
}
placements = {n: price._tile_cycles(text, price.with_signature(lt.merged_macro(text), pl)).cycles - base.cycles
              for n, pl in price.SIG_PLACEMENTS.items()}
out = {
    "evidence": "SIM-PIPE-UNVALIDATED; registered before any build or console use",
    "unit": "RSP clk per 2,048-MAC tile (loop body only, 4 inner blocks)",
    "clk_per_tile": {k: v.cycles for k, v in arms.items()},
    "instructions_per_tile": {k: v.instructions for k, v in arms.items()},
    "delta_clk_per_tile_vs_baseline": {k: arms[k].cycles - arms["baseline"].cycles for k in arms},
    "placement_deltas_all": placements,
    "chosen_placement": lt.PLACEMENT,
    # 4 static copies of unpack_preloaded in the inner block x 4 vaddc x 4 bytes; the 64 per-tile executed adds are 4 inner iterations x 16
    "imem_delta_bytes_expected": 4 * 4 * 4,
    "decision_rule_phys": {
        "metric": "paired slope difference sig minus baseline, CPU Count ticks per tile x 4/3 = RSP clk/tile, 4 fixtures, ABBA, 95% CI (t, df 3), same estimator as the stopwatch note",
        "within_prediction": "point estimate in [56, 72] clk/tile (64 +/- 8, 12.5%)",
        "cheaper_than_pipe": "point estimate < 56: some signature adds are absorbed (stall slots or dual issue); the 27.2 ms/token price is then an upper bound",
        "dearer_than_pipe": "point estimate > 72: the adds create a hazard Pipe does not model (VCO or accumulator interlock); the route price must be re-derived",
        "merged_alone": "merged minus baseline within +/- 2 clk/tile (Pipe: 0)",
        "bit_exact": "output hash of sig and merged equals baseline for all 4 fixtures; sig accumulators v25/v26/v27 equal the Python lane sums of the tile exactly",
    },
    "price_if_confirmed": "weight_check_price_v1: 1,328 tiles x 10 packs x 2 passes x 64 clk / 62.5 MHz = 27.2 ms/token (G5L2)",
}
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("predictions_pipe.json")
dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out, indent=1, sort_keys=True))
