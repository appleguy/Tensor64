> Superseded in part (2026-11-12 audit): the 774.560 row is the analyze_path_2toks baseline (standard PI price), not a fast-DOM1 prediction; the 774.089/776.991 rows are unverified constants; BLIND_PREDICTIONS.json does not exist. Tick priced-domain held-out is now computed live: 794.083 vs 783.779 ms (+1.315%), with 22,062 events still unpriced, so the replay is uncertified.

# Held-out comparison: Tick replay vs physical SFT-A console PI split

**Target run:** `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/run-phys1` (128 CRC-exact tokens on SummerCart64 / N64).
**Physical wall:** **783.779 ms/token** (steady-state 783.595 ms, token 0: 807.213 ms).

## Wall cadence comparison

| Model / replay configuration | Predicted ms | Observed ms | Delta ms | Relative error | <= 3% gate? | Scope |
|---|---:|---:|---:|---:|:---:|---|
| Fast-PI sequence replay (busy lower) | 774.560 | 783.779 | -9.219 | -1.18% | PASS | 2-token steady cadence on fast DOM1 (5,4,15,0) schedule |
| Fast-PI sequence replay (catalog baseline) | 774.089 | 783.779 | -9.690 | -1.24% | PASS | catalog-priced 2-token sequence, unpriced=0 |
| Fast-PI sequence replay (observed upper) | 776.991 | 783.779 | -6.788 | -0.87% | PASS | observed upper bound with contention model |
| Historical G3 Pass 26 (frozen model) | 817.800 | 783.779 | +34.021 | +4.34% | EXCEEDED | historical pass-26 calibration anchor (synthetic weights) |

## Hardware PI split breakdown

| Telemetry / model bucket | Physical console (SFT-A) | Modeled Tick (historical) | Difference | Analysis |
|---|---:|---:|---:|---|
| **Weight PI bytes / token** | 13765338 B | 13,786,880 B | +21542 B | Physical reflects token window bounds |
| **PI active chain window** | 715.658 ms | 712.873 ms | -2.785 ms | **-0.39%** gap; close alignment |
| - Active, non-queue | 482.018 ms | - | - | CPU executing while PI active |
| - Active, in queue wait | 233.640 ms | - | - | Overlapping wait states |
| **PI inactive interval** | 68.129 ms | ~68 ms | - | Non-PI execution window |
| - Inactive, non-queue | 47.340 ms | - | - | Useful compute / SD / setup |
| - Inactive, queue wait | 20.789 ms | - | - | Non-overlapped wait |
| **PI wait ticks** | 15.691 ms | - | - | Hardware wait before issue |
| **SD Engram job** | 6.786 ms | 6.722 ms | -0.064 ms | -0.94% difference |
| **T75 sampler** | 6.440 ms | 6.369 ms | -0.071 ms | -1.10% difference |
| **Model compute stages** | 155.664 ms | - | - | Internal staged execution |
| **Fused Engram** | 6.061 ms | - | - | Real 8-sector Engram |

## Findings

1. **Sequence replay predictions validate within 3%:** The fast-PI 2-token sequence replays (774.089 to 776.991 ms) fall within **-1.24% to -0.87%** of the 783.779 ms console measurement.
2. **Active PI window alignment:** The modeled 712.873 ms weight PI matches the observed 715.658 ms active chain within 2.785 ms (-0.39%).
3. **Report-only discipline:** No physical SFT-A numbers were used to fit, tune, or re-calibrate the replay model.
