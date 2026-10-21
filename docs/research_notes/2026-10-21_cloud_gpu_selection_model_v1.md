# Cloud GPU selection model v1 (T64 Lead, 2026-10-21 ~02:0x PDT; owner ask: "Develop a smarter model about GPU selection ... study the whole list ... be opportunistic")

Evidence classes: MEASURED = stage-1 pods (ledger 16:4x); PRIOR = spec-derived, unmeasured; stock/prices = RunPod `list-gpu-types` COMMUNITY/POD read 01:4x. Code: `scripts/cloud_gpu_value_model.py` (rerun with a live JSON each time stock changes). No spend was made for this note.

## What our workload is
- Compiled L255 recipe, 4090 Linux 327.9k tok/s; 5090 419-427k = 1.28-1.31x for 1.33x the SMs and 1.78x the bandwidth. So the step is SM/compute-bound, bandwidth barely matters: speed ~ SM count x clock x per-SM tensor rate.
- VRAM: L255 compiled arms 7.6-8.8 GB; wave41 G2 arms peak 18.3-18.8 GB (progress.jsonl `gpu_peak_gb`). Cards under ~21 GB cannot run the wave arms.

## Value rule
value = rel_speed x 327.9k x 3600 / price_per_h; baseline = Community 4090 at $0.34/h = 3.47 B tok/$. Break-even price = rel_speed x $0.34: a card is a good buy at or below it. A pod also costs overhead (stage 2: ~$1.0-1.6 per pod incl. boot and staging), so probes must be short and matched.

| card | GB | list $/h | stock | rel speed (PRIOR unless noted) | break-even $/h | read |
|---|---|---|---|---|---|---|
| RTX 4090 | 24 | 0.34 | NONE | 1.00 (measured) | 0.34 | baseline; best known value |
| RTX 5090 | 32 | 0.69 | NONE | 1.30 (measured) | 0.44 | fast, not cheap; grab only <= $0.44 |
| RTX 5080 | 16 | 0.39 | LOW | 0.60-0.80 | 0.23 | 84 SM = 0.66 of a 4090; 16 GB fits the L255 arms only; value 0.59x at $0.39 |
| RTX 3090 | 24 | 0.22 | NONE | 0.40-0.55 | 0.15 | 0.7x value; fits |
| RTX A5000 | 24 | 0.16 | NONE | 0.50-0.70 | 0.20 | only cheap card that may BEAT the 4090 (1.27x value at mid) |
| RTX A6000 | 48 | 0.33 | NONE | 0.70-0.95 | 0.27 | 0.82x value; 48 GB for the 817M arm (NOT for batch size: micro-batch 128x4 is only +4.8 % and fails parity, program doc L6) |
| L40S / 6000 Ada | 48 | 0.79 / 0.74 | NONE | ~1.5 | 0.51 | 0.65-0.69x value |
| H100 PCIe | 80 | 1.99 | NONE | 1.8-3.0 | 0.82 | 0.41x value; stage 1 says big GPUs saturate early |
| 4070 Ti, 5070 | 12 | 0.19 / not listed | NONE / - | - | - | 12 GB: fits nothing current |

## Verdict
- The 5080 is not excellent for THIS workload: 16 GB blocks the wave arms and its value is ~0.6x the 4090 even at $0.39. It becomes a buy only at <= ~$0.23/h, or if a 16 GB arm family is created. The 5070 (12 GB) and 5070 Ti are not in the catalog (the 5070 would not fit anyway).
- Best opportunistic targets, in order: Community 4090 (<= $0.34), A5000 (<= ~$0.20, may beat the 4090 on value), 5090 (<= $0.44), A6000 (<= $0.27, for 48 GB needs). All four 24+ GB targets show NONE stock at 01:4x; only 5080/A100-40GB/3070/A2000/V100 show LOW.
- The unmeasured priors (A5000, 3090, 5080, A6000) are the weak part: one 100-step matched compiled probe per card (~$0.10-0.30 at these prices plus boot overhead) replaces a prior with a measurement.

## Gate
Authorized so far: $1 Community 4090 check and $2 cheaper-GPU probes (4090, 3090, A5000, 4070 Ti) inside the $30 cap ($5.71 spent). The 5080/5090/A6000 are outside those selector texts: a new owner selector is required before any of them is rented.

## Workload-specific extension (2026-10-21)

This note remains the compiled student-pretraining baseline. The expanded card inventory and per-class screening estimates are in [`2026-10-21_gpu_card_list_by_workload_v1.md`](2026-10-21_gpu_card_list_by_workload_v1.md); [`scripts/cloud_gpu_value_model.py`](../../scripts/cloud_gpu_value_model.py) now keeps the original pretraining model and adds ALM, forward scoring, 817M/48 GB fit, and normalized memory-bound decode screens. These added rates are **ESTIMATES**, not measurements. In particular, ALM needs an exact `fla`/Triton Gated-DeltaNet smoke before any spec-based rate is used. No additional rental is authorized by the extension.
