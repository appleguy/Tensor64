# Tensor64 / Ultra: real G3 PI/RSP overlap, 256-token physical memory, and verified mature MoE

**Date:** October 12, 2026. **Continuation from `f32a8d2`.** Private owner-authorized research only. Main branch. Historical weights, locked style/eval, LTO tape, ongoing inference and unrelated agents preserved.

## 1. All three matched Mac 12k experiments completed and SHA256 verified

`docs/research_notes/2026-10-12_mac_mature_A2_E1_M3_verified_sha256_v1.json` independently rehashed both `final.pt` and `latest.pt`, verified trained tokens **98,304,000 per arm**, 12,000 steps, final QAT, frozen private persona SHA, architecture, and all launch receipts; **3/3 complete, 3/3 valid**.

| 12k experiment | Params | Exploratory FineWeb NLL | Legacy instruction NLL (contaminated) | Legacy persona /100 | Independent-source-family Pan Docs NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| A2: recurrent shared-KV dense | 15.5M | 4.1539 | 2.7401 | 34.3 | 4.446042 |
| E1: Engram-only shared-KV | **284.4M** | 3.8975 | 2.4934 | 33.7 | 4.389164 (retrieval ON) |
| M3: route-tied Top-2 MoE shared-KV | 91.0M | **3.7310** | **2.3309** | 33.2 | **4.213611** |

The Pan Docs source bytes (three hardware manuals) are independently SHA-pinned and absent from the **declared** training-mixture sources, but FineWeb raw web-source duplication has not been exhaustively excluded. These are useful out-of-source-family **exploratory**, not independently gold-certified. Source score: `docs/research_notes/2026-10-12_pandocs_M3_12k_external_holdout_v1.json`. Existing TinyStories and instruction splits have known contamination: never rank on those splits alone.

**M3 verdict:** Best loss among the matched 12k Mac arms, but not matched model size or compute. Final drop fraction **0.0058** confirms functional (not collapsed) expert routing. Analytical `footprint_report` estimates M3 has **46.0 MB** SC64/cartridge model bytes (under the 64 MB cartridge target), **~4.49 MB streamed/token**, ~**6.953 MiB** of model-specific RDRAM before runtime/heap reserve, **2.67 tok/s PI-only upper bound** at the measured N64 11.978 MB/s, and **~1.12 tok/s** CPU/RSP/PI current-kernel *estimate*. The model-specific memory leaves only ~**1.047 MiB** for runtime before reserve; the prior Q1 provisional runtime/safety reserve was **1.23 MiB**, so **full 8 MiB decoder fit is not certified and may fail without budget reductions**. E1's 284M host parameters are dominated by external n-gram tables, not resident N64 weights; cannot treat parameter count as interchangeable with ROM footprint.

Existing E1 causal Pan Docs ablation: Engram ON NLL 4.389164, OFF 4.277325, i.e. OFF better by 0.111839. M3 has no Engram. This reinforces exploring MoE and redesigning memory independently.

## 2. New physical G3 256-token grouped-allocation admission

New build option `GROUPED_MEM256=1` produces a uniquely hashed N64 ROM with optimized PI LAT/PWD/PGS/RLS=**5/7/15/1**. Physical execution on the **actual 8 MiB N64 + SummerCart64 2.20.2** successfully admitted **all simultaneously**:

| Component | Bytes |
| --- | ---: |
| One complete resident G3 group | 4,227,072 |
| One next-layer prefetched group slice | 2,113,536 |
| 256-token INT8 shared KV, 4 layers | 262,144 |
| Resident model metadata proxy | 28,672 |
| Activation scratch proxy | 65,536 |
| Two 128 KiB DMA/readback buffers | 262,144 |
| **Total modeled simultaneous allocations** | **6,959,104** |

Guest then performed distinct ROM group reads, verified same-content 3-pass reuse and repeat reads. Full strict verifier independently checked SRAM DONE/CRC, unique ROM SHA/build ID, all expected events and geometry. Physical PI throughput **11.977847 MB/s**. Evidence: `docs/research_notes/2026-10-12_physical_g3_256kv_fullgroup_admission_v1.json`, private unique ROM/ELF/SRAM `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_7f755b136f4d/`.

This **proves synthetic modeled allocations can coexist**, not that real decoder executable+UI+tokenizer+RSP task buffers reach their peak at the same instant or that the model generates a token.

## 3. Physical PI plus RSP SP-DMA contention evidence

New `GROUPED_PI_SP=1` mode invokes the project's existing independent real-RSP SP-DMA versus PI contention calibrations with the **same optimized PI register configuration** following the grouped G3 staging. Exact strict verifier demands 2 sizes ×5 samples ×3 modes, guard success, identical standalone and concurrent source signatures.

| PI bytes | Concurrent work | Median combined/serialized time | Samples beating serial |
| --- | --- | ---: | ---: |
| 4,096 | 4,096 B RSP SP-DMA | **0.852805** | 5/5 |
| 16,384 | 16,384 B RSP SP-DMA | **0.916276** | 5/5 |

This is true physical overlap with the RSP memory subsystem, **not arithmetic GEMV** and not simultaneous with full multi-MiB group fetch. Reports `docs/research_notes/2026-10-12_physical_g3_256kv_pi_sp_overlap_v1.json` and `2026-10-12_physical_g3_pi_sp_overlap_analysis_v1.json`. Private ROM and SRAM `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_73399c23a53e/`.

## 4. Real physical RSP Q16 *compute* concurrent with PI DMA

Next isolated `GROUPED_RSP_COMPUTE=1` mode used the **same optimized console PI configuration**, added an independent RSP vector arithmetic workload, and verified its arithmetic against a CPU oracle. Concurrently dispatched **16 KiB PI DMA and 1,024 RSP Q16 vector transforms**. Five trials, all successful CRC/build-ID checks, CPU/RSP oracle pass, PI readback guard and source signature match, and all 5 faster than serialized reference.

| Metric | CPU Count ticks, median over 5 |
| --- | ---: |
| PI only | 64,664 |
| RSP Q16 vector arithmetic only | 71,611 |
| Concurrent wall duration | **71,831** |
| Per-sample serial sum median | **136,296** |
| Median simultaneous/serial ratio | **0.527224** |
| Relative improvement in wall time | **~47.3%** |

This is **nearly full latency overlap at these work sizes**; observed wall time is near the slower standalone RSP work duration, without corrupting PI payloads. It directly demonstrates useful real RSP arithmetic and PI DMA overlap. It **does not** execute G3's actual production INT4 GEMV kernel, concurrently stage an entire 4.2MiB group, or measure decoded tokens/sec. The RSP mode runs after the grouped allocation test, not within it.

Strict numeric reports `docs/research_notes/2026-10-12_physical_g3_pi_rsp_compute_overlap_v1.json` and `docs/research_notes/2026-10-12_physical_g3_rsp_compute_overlap_summary_v1.json`. Private built ROM, ELF, SRAM `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_8c2cf690a2a1/`.

**Note:** Generic `extract_hardware_telemetry.py` still doesn't support this new experiment's `META,schema`; its code 2 error must NOT be treated as passing generic validation. The dedicated strict independent `scripts/verify_grouped_stream_physical.py` checks exact SRAM DONE, CRC, unique ROM SHA/build-ID, observed PI profile, G3 group geometry, 256-memory geometry, all SP-DMA sample tuples, 5 Q16 samples, CPU oracle and matching source signatures.

## 5. Controlled collision-aware Engram *training*, not Ultra LM training

`experiments/t64_quality/train_collision_aware_engram_mechanism_canary.py` constructs two distinct synthetic token triples with exact **same bigram and trigram hash slots**, freezes the same non-informative backbone and compares `none`, current `HashedEngram`, and new fingerprint-guarded `ExactKeyEngram` (zero-initialized gain). Each of three seeds runs 250 optimization steps per arm (batch 64) and tests 256 balanced synthetic examples.

| Mechanism | Held-out synthetic classification accuracy |
| --- | ---: |
| No memory | 50% on all 3 seeds |
| Current aliased HashedEngram | 50% on all 3 seeds |
| Exact-key guarded, trainable zero-residual | **100% on all 3 seeds** |

Across the three seeds the exact-key model reached NLL roughly 0.005–0.006 while controls stayed ~0.694. This proves **mechanistic learnability under deliberately forced double collisions**, not any benefit on factual knowledge, clean source-disjoint language modeling, or N64 runtime. The exact admission tags add external storage cost; avoid routing all slots through 8 MiB RDRAM. No live trainer/checkpoint changed. Numeric results `docs/research_notes/2026-10-12_collision_aware_engram_mechanistic_training_canary_v1.json`.

## 6. Next machines/jobs

- **Mac Pro**: A2/E1/M3 12k journal now `MATURE_SERIES_COMPLETE` with independently rehashed final and latest checkpoints 3/3, no heavy model training still running; both GLM-5.3 and DeepSeek-V4.1 Colibri servers survived, memory last 80% free.
- **WRX80 RTX4090**: sequential **80,000-step G8 FFN1792 then G9 FFN2048** study on 2×2×3 grouped recurrent architectures remains active; last checked G8 at **25,000/80,000 steps**, 72% GPU utilization, **~10.8 GiB free VRAM**. Source and seed matched to existing Windows G1/G2/G3/G4/G6 80k comparisons. No verified final metrics until terminal receipts+SHA checks.
- LTO production and unrelated agents untouched; only physical console benchmark ROM was intentionally warmed/relaunched under shared hardware supervisor and single capture lock. Do not infer that the running console currently hosts a production decoder; it is executing the isolated benchmark ROM.

## High-value next increment

1. Build and run **real INT4 RSP GEMV + SC64 4.2MiB grouped DMA overlap**, with correct input/output and no busy-spin during timed compute, then validate full 256KV decoder peak RDRAM and true native tok/s. Compare actual 2-pass/3-pass and streamed section schedules to measured physical frontier.
2. Complete verified 80k G8/G9 matched Pareto; rerun external source-family holdout using identical tokenizers/checkpoint quantization, and preserve instruction/TinyStories contamination caveats.
3. Design isolated trainer-adapted **collision-aware Engram full-LM 1k pilot** against a same-seed no-Engram and current Engram control at matched token/compute budgets, with zero-residual verified gradients, working keys/frequency census, source disjointness and external SD lookup cost. Do not change existing trainer/serving checkpoints.
4. Compare M3's route-tied Top-2 MoE against size-matched dense recurrent and sparse lower-capacity MoE in a prospective 64MB ROM/8MiB usable decoder memory envelope, not on raw FineWeb NLL alone.
5. Preserve private source byte pins, synthetic-only physical test payloads, all production workflows and Git clean main-only policy.

**Owner continuation:** reply **Next**. Inspect live receipts first; continue highest-value safe unfinished task without clarification.
