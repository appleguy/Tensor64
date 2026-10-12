# Tensor64 / Ultra: verified overnight frontier and next scheduled experiments

**Date:** October 12, 2026. Workstream: private research training and actual Nintendo 64 architecture co-design. All figures below derive from finished checkpoints and read-only audits or are explicitly labeled projections. No model or source-data release authorized.

## Full integrity audit complete

The independent SHA-256 auditor `experiments/t64_quality/audit_dual_host_overnight_receipts.py` recomputed and compared BOTH `final.pt` and `latest.pt` SHA-256 checksums against each training receipt; also checked completed steps, total learning tokens, QAT enabled, actual architecture in `run_meta.json`, per-run frozen persona hash and private-only state.

- **Mac Pro: 23 / 23 verified** (9 canaries, 6 pilot studies, 4 follow-on canaries, 4 studies). Exactly **442,368,000** combined completed 1k/12k training-study tokens, not including canaries.
- **WRX80: 15 / 15 verified** (6 canaries, 6 20k studies, 3 independent 80k studies). Exactly **2,949,120,000** completed training-study tokens, excluding canaries.
- Overall study-only total: **3,391,488,000 tokens**, plus **1,867,776** canary tokens. All previous checkpoints, source bytes, locked Ultra SFT/evaluation fixtures and unrelated processes preserved.
- A Windows audit adapter initially rejected 3 valid 80k receipts because their frozen persona digest is called `input_hashes.persona_sha256` rather than `source_pins.persona_sha256`. Code was corrected in `6f1ed9e`, all 3 rehashed cleanly and final audit returned zero errors.
- Private machine-readable complete audits: `/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/overnight_mac_audit_20261012_v1.json`; `T:\z-scratch\t64q1\runs\overnight_windows_audit_20261012_v2.json`.

**Data caveat:** FineWeb independence from actual upstream raw records is not certified; existing TinyStories and instruction holdouts contain known train/validation overlap. Cross-host persona binaries differ, so do not claim sample-for-sample Mac vs WRX comparison. Only within-series matched arms are candidates for provisional comparison.

## Windows: 20,000 steps each / 163.84M learning tokens per arm

| Grouped architecture | Params | FineWeb NLL, exploratory | Legacy instruct NLL, contaminated | Host training tok/s | Analytical native N64 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1: 3 groups×2 layers×2 passes, FFN1408 | 21.1M | 3.8228 | 2.3779 | 110,337 | 1.10 |
| G2: 3×2×2, FFN1792 | 24.7M | 3.7814 | 2.3498 | 112,120 | 0.94 |
| G3: 2×2×3, FFN2304 | 21.0M | 3.8153 | 2.3894 | 115,949 | 1.10 |
| G4: 3×2×2, width640 FFN1536 | 28.9M | 3.7672 | 2.3356 | 55,661 | 0.81 |
| G5: 2×2×2, FFN2304 | 21.0M | 3.8361 | 2.4095 | 162,943 | 1.11 |
| G6: 3×2×2, FFN2304 | 29.4M | **3.7602** | 2.3375 | 112,342 | 0.79 |

RDRAM projections include model weights, 256-token hot KV and model streaming buffers, **not** the complete executable/runtime, stack and DMA reserve. All projected tok/s are analytical and must be measured on the actual N64; Windows training tok/s have **no equivalence** to native N64 inference speed.

## Windows: matched 80,000 steps / 655.36M training tokens per arm

| Model | FineWeb NLL at 20k | FineWeb NLL at 80k | Instruct NLL at 20k -> 80k | Host tok/s (80k) |
| --- | ---: | ---: | ---: | ---: |
| G1 | 3.8228 | **3.7725** | 2.3779 -> **2.5357** (worse) | 108,990 |
| G2 | 3.7814 | **3.7599** | 2.3498 -> **2.5895** (worse) | 108,773 |
| G3 | 3.8153 | **3.7599** | 2.3894 -> **2.5416** (worse) | 115,019 |

Each 80k run was trained **from scratch on a new, matched longer cosine schedule**, NOT continued from the 20k checkpoint. At 80k, G3 matches G2 FineWeb loss with a better modeled N64 rate (1.10 versus 0.94 tok/s), while G1 has marginally better contaminated instruction loss. This makes **G3 a provisional N64-target Pareto candidate**, not a proven overall winner. The longer regimen improved FineWeb NLL but lost instruction behavior on the legacy split; investigate mixture, forgetting, optimizer/QAT schedule and clean heldout before more undifferentiated long training.

## Mac Pro original 1,000-step studies (matched 8.192M tokens)

| Model | Exploratory FineWeb NLL | Legacy persona score | Training tok/s |
| --- | ---: | ---: | ---: |
| A1 3-pass, separate KV | 5.4957 | 29.8 | 34,428 |
| A2 3-pass, shared KV | 5.3371 | 31.2 | 35,839 |
| R5 5-pass, shared KV | 5.1715 | 32.1 | 22,727 |
| R6 6-pass, shared KV | 5.2265 | 31.2 | 19,224 |
| E1 Engram-only + shared KV | 4.7863 | 28.9 | 26,371 |
| M3 per-layer Top-2 MoE + shared KV | 4.7604 | 30.0 | 10,448 |

Shared KV improved NLL while reducing hot-KV memory, and the fifth pass helped at the 1k-step scale; a sixth pass did NOT improve FineWeb NLL and was slower. E1 and M3 have far more parameters and cannot be credited with parameter-efficiency from the raw loss values.

## Mac Pro 12,000-step, 98.304M-token follow-on comparisons

| Model | FineWeb NLL | Legacy persona | Expert drop at training final |
| --- | ---: | ---: | ---: |
| F5 elastic 3–6 passes, no embedding reinjection | 4.1955 | 26.4 | n/a |
| F6 elastic 3–6 passes, learned embedding reinjection | **4.1640** | 35.4 | n/a |
| F1 Engram + route-tied Top-1 MoE, capacity1.5 | **3.8702** | 35.8 | 1.69% |
| F2 same architecture, capacity3.0 | 3.8772 | 30.9 | **0.00%** |

Increasing expert training capacity from 1.5 to 3.0 completely removed final dropped assignments but did **not** improve NLL or the small legacy persona score at matched budgets. Capacity alone is not the gating quality bottleneck. Embedding reinjection modestly improves F6 over F5 at this budget, but all are still subject to heldout limitations.

## Depth and causal Engram findings

A read-only evaluation of mature 12k F5/F6 models at active recurrence depth 3/4/5/6 (identical 2×96 pinned FineWeb token sample) found:
- F5 no reinjection: 3 passes **3.96859**, 4 **3.96891**, 5 **3.98226**, 6 **4.00036** NLL.
- F6 reinjection: 3 passes **4.00885**, 4 **3.99739**, 5 **4.00099**, 6 **4.01001** NLL.
This small sample shows **no monotonic improvement** as more loops are applied, and reinforces adaptive-depth evaluation rather than hardcoding 6 loops. Source: `docs/research_notes/2026-10-12_elastic_depth_mature_checkpoint_3to6_v1.json`.

A second read-only intervention **ablated Engram injection without changing learned weights** on the 12k F1/F2 checkpoints, preserved INT4 QAT, and evaluated matching frozen FineWeb token batches. The numbers are NLL with Engram ON vs OFF, lower better:

| Candidate | Seed1996, 8×256 | Seed2026, 8×256 |
| --- | --- | --- |
| F1, cap1.5 | 4.23699 **vs 4.15475 OFF** | 4.22375 **vs 4.14861 OFF** |
| F2, cap3.0 | 4.25258 **vs 4.14856 OFF** | 4.23988 **vs 4.15121 OFF** |

The retrieved memory pathway was active, but disabling it **improved loss** by about 0.075–0.104 nats/token on both seed-defined minibatches. This is a reproducible **diagnostic warning**, not proof that Engram cannot ever help: small, legacy validation samples, trained checkpoint distribution shift, and no independent source-disjoint factual retention test. Revalidate on stronger source-disjoint heldouts; do not promote microSD Engram to production architecture purely on activation or overall parameter count.

Results: `docs/research_notes/2026-10-12_engram_causal_ablation_mature_F1_F2_{v2,seed2026_v1}.json`. Older 4×128 sample is retained in `..._v1.json`. No writes to model checkpoints.

## Active next experiments, separately gated and confirmed STARTED

- **WRX80**: `experiments/t64_quality/run_streamed_groups_windows_longnight_v2.py` is running two new 80,000-step from-scratch grouped models **G6 and G4** (655.36M tokens each), to compare width/depth with earlier 80k G1/G2/G3 on identical host source revisions and 1996 seed. At last sample G6 reached 6,000/80,000 steps, ~123,915 training tokens/sec, peak ~2.76 GiB trainer CUDA allocation. Path `T:\z-scratch\t64q1\runs\overnight_streamed_long_20261012_v2\events.jsonl`. Neither 80k follow-up is completed yet; run with create-only outputs and fail-stop process boundaries.
- **Mac Pro**: `experiments/t64_quality/run_ultra_mac_mature_ablations.py` is running the first **A2 3-pass shared-KV control**, then queueing **E1 Engram-only** and **M3 route-tied Top-2 MoE**, each 12,000 steps/98.304M tokens with matched Mac training mixture, source bytes and evaluator cap. At last sample A2 reached 1,300/12,000 steps, about 40,526 training tokens/sec. Path `/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/mature_control_20261012_v1/matched_mature_events_v1.jsonl`. Not yet completed.
- Models serve throughout: neither Colibri inference nor Windows llama-swap gateway was restarted, stopped, or moved. Model training queues are sequential, free-memory and input-checksum guarded; no overwriting of previous checkpoints, no N64/tape intervention.

## Next autonomous research decisions

1. Review terminal receipts, hash all new checkpoints, evaluate paired 80k Windows G4/G6 vs earlier 80k G1/G2/G3; compare training tokens, capacity, N64 modeled bytes, and source-normalized validation.
2. On Mac evaluate mature 12k A2/E1/M3 under identical inference-token and all-metric protocols. Independently rerun Engram-on/off ablation for the new pure E1 checkpoint and consider retrieval only if causal predictive improvement appears on genuinely independent data.
3. Build an independent source-record-disjoint heldout with exact data revisions, no contaminated TinyStories/Alpaca examples, and no training exposure to the locked Ultra style/embodiment tests.
4. Native physical N64 decoder profiling with stream double-buffering, 256-token hot KV, ROM/SC64 DMA/SD contention, CPU/RSP overlap; promote candidates **only** if measured quality and hardware speed jointly meet owner goals.
5. Preserve all current inference, agents, N64 and production tape. Do not run simultaneous training on the same host, and never overwrite a partial run.
