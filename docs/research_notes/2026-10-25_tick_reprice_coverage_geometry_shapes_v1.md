# Tick coverage for the five geometry shapes (A, B, C, D, H): what can be priced today

2026-10-25 PDT, t64-codesign. Source: the geometry thread's recommendation (disposition rows G1-G6 in `2026-10-25_chatgpt_queue_c_disposition_v1.md`) left one item open: re-price the five shapes with Tick on the production K/V semantics and register the predictions first. This note records what Tick's code can and cannot price, read from the code on 10-25 (no run, no new number). Sum stays frozen; nothing here is a prediction.

## Shapes (read from `experiments/geometry_compute_bound_v1/geometry_matched_compute.py` GEOMETRIES; K/V basis corrected in rows G1-G2)

| shape | width | heads (Q:KV) | FFN | unique blocks x passes |
|---|---|---|---|---|
| D (production-like) | 512 | 8:2 | 1344 | 10 x 2 |
| A | 512 | 8:2 | 1152 | 11 x 2 |
| B | 448 | 7:1 | 1344 | 12 x 2 |
| C | 512 | 8:2 | 1344 | 20 x 1 (unshared) |
| H | 512 | 8:1 | 1376 | 10 x 2 |

## What Tick's code supports (read, not run)

- `codesign/event_sim/shape_generator.py:generate(calibration, groups, loops)` builds a shape from the single calibrated g5l2 program. It raises outside groups <= 6 and loops <= 4 (line 36) and always emits two physical layers per group (`for l in range(2)`), so the layer count is even and at most 12 per loop.
- `codesign/event_sim/capacity.py` holds `HIDDEN = 512` and `VOCAB = 8192` as module constants; `scale_dense_calibration(cal, g, r, f, rate)` scales only the three FFN GEMVs per pass by `f` (linear rows x cols, header: "not verified for unbuilt FFN widths"). It has no width, head-count or KV-head parameter; the extra-state bytes hard-code the 2-KV-head cache.
- `codesign/event_sim/arm_pricing_v1.py:price_arm(ArmSpec)` takes width, FFN, KV heads and layers, but its own docstring limits it to a known-work lower bound that is "prune-only, never sufficient for a PASS", and it streams and applies each layer once (no pass count), so it cannot represent a looped block without an added pass multiplier.

## Coverage verdict

| shape | calibrated Tick price today | what is missing (named extension) |
|---|---|---|
| D | yes: `run_dense(5, 2, 1344, ...)`, the measured shape (PHYS fast-PI plain 839 ms/token; SIM split 713 / 358 / 472 in row G5) | none |
| A | no | an odd 11th block (generator emits layers in pairs) and FFN 1152 (FFN scaling exists but is unverified for unbuilt widths) |
| B | no | width 448 and 7:1 heads: every GEMV and stage constant is width 512 and no width or head parameter exists (12 blocks = 6 groups x 2 loops is inside the generator range, so only the width / KV-head extension is missing) |
| C | no | 20 unshared blocks = 10 groups, outside groups <= 6; no weight-reload-per-pass program was calibrated |
| H | no | a 1-KV-head K/V GEMV and cache size (the loop-1 K/V commands and the 2-head cache are fixed in the templates); FFN 1376 is only a scaled-FFN extrapolation |

Consequence: only D is priced by calibrated Tick. A, B, C and H can receive known-work lower bounds from `price_arm` (prune-only) and nothing registrable as a whole-token prediction. Registering predictions for them first requires a Tick extension per row above, each with held-out validation against a built ROM, which is a new CPU-only increment, not a re-run. The geometry thread's first pair (A against D) therefore needs the odd-block extension before the console probe; the lowest-cost fallback is A' = 10 blocks at FFN 1152 (calibrated shape, scaled FFN), which Tick can already price and which isolates the FFN width effect without the odd block.

Decided 2026-10-25 10:41 PDT: the A' fallback; Tick prediction registered in `2026-10-25_tick_aprime_prediction_registered_v1.md` (A' 774.5 ms against D 836.2 ms, EXTRAPOLATED). The extensions for A, B, C and H remain open. Hand-off: none yet (CPU lane; no console needed).
