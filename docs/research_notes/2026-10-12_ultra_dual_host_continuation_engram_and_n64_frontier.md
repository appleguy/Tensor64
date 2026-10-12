# Tensor64 / Ultra: dual-host continuation, Engram causal diagnosis and N64 deployment frontier

**Date:** October 12, 2026; continuation from commit `b9db776`. All tools and source work on **main only**. This is owner-approved **private personal research**, not model/source redistribution. No production tape, physical N64, existing serving model or other agents were changed.

## Verified training snapshots (never equate in-progress with completed)

- Earlier overnight SHA256 audit: **Mac 23/23** checkpoints verified, **WRX80 15/15**, including `final.pt` / `latest.pt`, launch receipts, per-arm frozen persona hashes, architecture, steps, tokens, final QAT state. Completed mature studies total **3,391,488,000 verified learning tokens**, excluding canaries.
- **Mac matched mature run**: journal `/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/mature_control_20261012_v1/matched_mature_events_v1.jsonl`. A2 12,000-step shared-KV dense control completed successfully: **98,304,000 learning tokens**, exploratory FineWeb NLL **4.1539**, legacy persona **34.3**, cumulative host **38,763 training tok/s**. The sequential runner then started **E1 Engram-only**; latest sampled progress **7,500/12,000**, interim NLL 3.9832 at step7500 *before QAT*. **M3 route-tied Top-2 MoE is queued but not running yet**. Memory free ~71%; service processes remain active. Do not promote E1 until its final receipt and QAT hash pass.
- **Windows matched grouped 80k followup**: journal `T:\z-scratch\t64q1\runs\overnight_streamed_long_20261012_v2\events.jsonl`; **G6** new from-scratch 80,000-step study at **68,500/80,000**, QAT true, trainer GPU allocation ~2.76 GiB during earlier observations, RTX4090 utilization ~61%, free VRAM ~10.2 GiB. **G4 width640 is next**, contingent on G6 verified success. Historical 80k G1/G2/G3 passed integrity audit previously. Do not infer G6's final NLL from intermediate checkpoint.
- Both machines have private run roots, source SHA-bound admission, no overwrites, sequential runners, fail-closed behavior. Avoid touching in-use files and unrelated repository untracked `training_material/sources/nintendo_power/`.

## Current best *provisional* model comparisons

At 80,000 steps on WRX80, **G3 (2 groups, 2 physical layers each, 3 passes, width512 FFN2304)** reached FineWeb NLL **3.7599**, equal to G2 at 80k and with a better modeled N64 rate (1.10 vs 0.94 tok/s), but was trained on a different cosine schedule than the 20k studies. All val scores exploratory, instruction/TinyStories known contaminated and some legacy instruction scores worsened during longer pretraining.

On Mac, the mature 12k F1 (Engram+Top-1 MoE route-tied cap1.5) had FineWeb NLL **3.8702** and F2 cap3 **3.8772**; capacity3 eliminated routed training expert drops but did **not** improve NLL. Elastic recurrence F5/F6 benefits from learned embedding reinjection in matched 12k *training*, while frozen inference sampling suggests increasing loops 3->6 is not monotonically beneficial.

Direct 12k A2/E1/M3 matched comparison is currently in progress and explicitly targeted next.

## Engram diagnostic results (frozen, no training)

### Full causal strength curve

`experiments/t64_quality/probe_ultra_engram_gain_curve.py` wraps `HashedEngram` in a runtime-only scale `x + alpha*(engram(x)-x)` without altering model weights or optimizer and evaluates identical SHA-pinned FineWeb token sequences at 3 seed-defined minibatches (1996, 2026, 4096; batch4×seq128 each). Frozen model in saved QAT mode. No data words or token IDs emitted.

| Engram gain | F1 NLL | F2 NLL |
| ---: | ---: | ---: |
| 0% | **4.202012** | **4.216601** |
| 25% | 4.204005 | 4.229312 |
| 50% | 4.216286 | 4.252595 |
| 75% | 4.244450 | 4.281426 |
| 100% | 4.285180 | 4.335149 |

Engram-on has a learned mean gate ~0.50–0.54 but **full injection is worst among tested gains** for both checkpoints, while 0% is best on these 12 token sequences. Thus failure isn't merely a single outlier caused by binary ON/OFF ablation. This is not a gold accuracy benchmark, not a proof Engram is intrinsically impossible or of memory knowledge retrieval. Numeric report `docs/research_notes/2026-10-12_engram_gain_mature_F1_F2_three_seeds_v1.json`.

### New external-source-family probe

`experiments/t64_quality/eval_ultra_pandocs_external_holdout.py` evaluates exact SHA-pinned **three Pan Docs Game Boy OAM, Palettes and Tile Data** documents from `/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_pilot_20261011/raw`. Pinned manifest `training_material/source_manifests/pandocs_cc0_pilot.lock.json` and tokenizer SHA-256. No text or token IDs exported. The Pan Docs family is **not intentionally part of the frozen FineWeb/TinyStories/instruct/retro-persona mixture**. Yet overlap with unknown FineWeb raw-source revisions and topical generalization is **not fully ruled out**. Modern wording is not individually certified before Sep 2002.

| Mature 12k checkpoint | External Pan Docs next-token NLL |
| --- | ---: |
| A2 dense shared-KV | 4.446042 |
| F1 Engram+MoE, Engram **ON** | 4.361770 |
| F1 Engram+MoE, Engram **OFF** | **4.249009** |
| F2 Engram+MoE, Engram **ON** | 4.356392 |
| F2 Engram+MoE, Engram **OFF** | **4.263222** |

This is out-of-training-mixture family evidence that the hybrid's **non-Engram** components may be more useful than its additive memory. It is still not a certified independent generalization benchmark. Result `docs/research_notes/2026-10-12_pandocs_external_holdout_mature_12k_v1.json`.

### Fixed-hash slot aliasing

`experiments/t64_quality/audit_ultra_engram_hash_aliasing.py` verifies source memmap SHA-256, samples **150,000 random positions per source** (seeded, discarding EOS-spanning ngrams), deduplicates the 2- and 3-token keys, then applies the **same uint32 hash and 524,287 slots** as the trained model. No model weights or data mutated.

| Source | Unique sampled 2-grams | 2-gram aliased unique keys | Unique sampled 3-grams | 3-gram aliased unique keys |
| --- | ---: | ---: | ---: | ---: |
| FineWeb | 90,841 | 8.21% | 137,086 | 12.00% |
| TinyStories | 38,879 | 3.75% | 85,851 | 7.74% |
| Instruct | 71,310 | 6.46% | 117,728 | 10.38% |

The *sample alone* already exhibits many cases where **different n-grams map to the same learned embedding slot**. The full training set likely contains more unique keys. The model's current learned n-gram lookup does **not** have the fingerprint guard found in its prototype sector store: different keys silently share a table entry. This is a credible *hypothesis* for retrieval interference, **not yet causal proof**. Controlled fix candidates: explicit exact-match key fingerprints; frequency-weighted collision admission; no-hit output zero; larger/associative tables where SD budget permits; a zero-initialized learned residual scale; collision-free on-disk engrams for high-confidence facts. Report `docs/research_notes/2026-10-12_ultra_engram_hash_aliasing_three_sources_v1.json`.

## Critical N64 physical evidence and RAM audit

Read-only `experiments/t64_quality/audit_ultra_n64_streaming_sensitivity.py` computes the memory and bus-only budget under two distinct rate regimes:
1. A **physically verified but non-optimized segmented ROM PI transfer primitive**, 262,144-byte transfer at **5.25794 decimal MB/s**, source `docs/research_notes/2026-10-11_sc64_pi_large_physical_attributed.json`.
2. The **11.7 decimal MB/s optimized pipeline model assumption**, NOT verified for the grouped decoder.

For 256-token INT8 hot KV and modeled core/stream buffers, apply the Q1-proxy runtime+GUI+DMA+heap+tokenizer+safety reserve of **1.23 MiB** from `docs/research_notes/2026-10-11_hybrid_256_itemized_frontier.json`. No native hybrid ELF or heap high-water measurements exist; proxies may overlap allocation and must not be mistaken for proven hard constraints.

| Grouped candidate | Modeled remaining RDRAM **after reserve** | Physical primitive bus-only bound | Hypothetical optimized-pipeline bus-only bound |
| --- | ---: | ---: | ---: |
| G1 3×2×2 FFN1408 | 2.30 MiB | 0.49 tok/s | 1.10 tok/s |
| G2 3×2×2 FFN1792 | 1.45 MiB | 0.42 tok/s | 0.94 tok/s |
| **G3 2×2×3 FFN2304** | **0.45 MiB** | **0.50 tok/s** | **1.11 tok/s** |
| G4 3×2×2 width640 FFN1536 | 0.68 MiB | 0.36 tok/s | 0.81 tok/s |
| G6 3×2×2 FFN2304 | **0.31 MiB** | 0.36 tok/s | 0.79 tok/s |

Values are **traffic-only upper bounds** if the specified throughput applies at inference time, with zero CPU/RSP overhead. They are **not actual generated tokens/s**. Physical primitive has room for optimization and should not be taken as the best possible ROM throughput. Actual project target remains 1.0–1.5 tok/s, stretch 2.0. The larger models' lower NLL does not justify promoting them until **N64 native physical DMA/CPU/RSP stream overlap** demonstrates both performance and memory fit. Output `docs/research_notes/2026-10-12_n64_grouped_streamed_bandwidth_sensitivity_v1.json`.

## Continuation priorities

1. Finish ongoing Mac E1 then M3 and Windows G6 then G4; audit exact final hashes and receipts without restarting active processes.
2. Re-run Pan Docs out-of-family holdout with **new finished 12k E1 and M3**, compare A2/E1/M3 at exactly equal learning tokens, including Engram-on/off.
3. On the WRX80 evaluate 80k G1/G2/G3/G4/G6 on separate out-of-family source-family holdout with *same* tokenizer and model precision; protect Windows source data and VRAM for inference.
4. Design isolated **collision-aware Engram** and low/zero-initialized residual intervention, compare against simple Engram disabled and MoE-only at matched learning tokens. Never modify current production N64 inference/runtime or model definitions without new separate canary and unit tests.
5. Physical N64 benchmark streaming candidate's representative **entire grouped-core transfer sequence**, DMA double buffer and CPU/RSP overlap, plus RDRAM allocation high-water. Only the console can certify native tok/s and a usable ROM image.
6. Deduplicate/document the raw acquisition revisions and source-record IDs, resolve known TinyStories and instruct evaluation contamination. Quarantine candidate validation remains research-only, never a gold model selection benchmark.

## Preserved state

- No checkpoints, raw source text, locked Ultra SFT or 120 style/40 embodiment eval artifacts committed, distributed or used in training.
- All new programs use read-only pinned evidence, create-only outputs, and main-only Git. Data acquired after 2002 is not silently reclassified as era-factual.
- No interruption of macOS Colibri model serving, WRX80 llama-swap, ongoing user agents, production LTO or actual N64.
- Every next `Next` should inspect live journal/receipts before scheduling any new training on a host.
