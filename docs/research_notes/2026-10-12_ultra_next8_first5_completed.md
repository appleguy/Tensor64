# Tensor64 / Ultra: eight-increment plan and the first five executed

**Date:** 2026-10-12. **Owner direction:** Plan eight bounded increments, implement the first five. Private testing only; not a release claim. Main branch, production tape/inference and all historical checkpoints protected. No Nintendo Power raw sources touched. All physical ROMs used the established N64 SC64 shared supervisor.

## Eight increments and completion criteria

| Increment | Deliverable | Current |
|---|---|---|
| **1. Independently replay actual N64 INT4 captures** | Strict ROM SHA/unique build-ID and SRAM DONE/CRC; no-flush negative versus flushed positive; actual INT4 signatures and heap lifecycle | **COMPLETE** |
| **2. WRX80 G8/G9 full source and receipt rehash** | Frozen six train/val files plus tokenizer/persona, both final/latest weights, complete 80k/655.36M/QAT arch admission, PI quality frontier | **COMPLETE** |
| **3. Mac MPS training integrity** | Fail closed on out-of-vocabulary bytes before host/device upload, CPU/MPS tensor and Engram hash parity on multiple seeds with frozen sources | **COMPLETE** |
| **4. Matched full LM Engram post-training audit** | Strict 600-step/614,400-token check for no/hashed/exact models; replay external-source-family NLL and exact retrieval ablation; source-only hit census | **COMPLETE** |
| **5. G3 physical RDRAM recovery and G8/G9 resource matrix** | Reduce speculative prefetch reservation from whole-layer 2.11 MiB to 256 KiB; build/upload/capture new ROM; verify actual peak heap and production INT4/PI concurrency unchanged; conditional candidate frontier | **COMPLETE** |
| **6. Matched architecture retrain** | Repeat corrected-MPS A2/E1/M3 at equal token/compute budgets, and evaluate equal-token G3/G8/G9 on genuinely independent source-family holdouts. Data contamination and zero-run feature flags explicit | **NOT STARTED** |
| **7. MoE/Engram/tiered-SD systems** | Sparse router admission, exact-key Engram capacity/hit census with collocated fingerprints; physical SC64/microSD random read throughput and latency; compare 2-/3-pass grouped schedules and QAT | **NOT STARTED** |
| **8. End-to-end 64 MB / 8 MiB N64 Ultra** | Versioned real quantized weights, precise host oracle, tokenizer/head, 256-token shared KV, attention and deployed INT4 GEMV; genuine multi-token physical decoder speed at 1.0–1.5 tok/s target, stretch 2 | **NOT STARTED** |

## Increment 1: Strict physical G3 replay, no-flush vs flush

New source `experiments/t64_quality/audit_native_grouped_int4_profiles.py`; numeric evidence `docs/research_notes/2026-10-12_increment1_four_physical_g3_int4_replay_v1.json`. **Four distinct physical ROM+SRAM captures** each independently passed the dedicated verifier, including 32 KiB SRAM DONE+CRC, matching unique ROM SHA/build ID, exact group geometry/PI register profile **5/7/15/1**, three repeated full-group INT4 kernel output signatures, and correct group checksums.

- `4a0c7b00dcd1` unflushed negative control: median concurrent/(PI + RSP INT4 solo) **0.999973** (no useful overlap).
- `535af8ebfaba` explicit `rspq_flush()`: median **0.893885**.
- `27b0ca79b878` same flush, with native heap instrumentation: median **0.894797**.
- `84350145a63b` flush + 256 KiB prefetch reservation: median **0.894836**, matched full 4,227,072-byte PI group and 4,194,304 actual INT4 kernel MACs. No output mismatch.

This directly establishes native PI/RSP INT4 concurrency with proper queue wakeup. It **does not** establish an actual model layer, trained weights, full decoder high-water or generated tokens/sec.

## Increment 2: Deep WRX80 Windows source/checkpoint integrity

Windows private immutable audit `T:\z-scratch\t64q1\runs\overnight_streamed_long_20261012_v3\source_checkpoint_integrity_full_audit_v1.json`; numeric-only exact copy `docs/research_notes/2026-10-12_increment2_wrx80_G8G9_deep_sha_pins_v1.json`.

Recomputed all six train/val file SHA256 hashes, tokenizer and persona SHA, both `final.pt` and `latest.pt` SHA, receipt exit/status/arch, **80,000 optimizer steps × 8,192 tokens/step = 655,360,000 training tokens per model** and final INT4 QAT. All fields **PASS**. Both arms share the same frozen mix, model width 512, two core groups × two physical layers × three recurrence passes and seed 1996; only FFN width differs. Historical G3 80k is an earlier control, not freshly rehashed on Windows in this increment.

| Model | Parameters | Exploratory FineWeb NLL | Legacy persona | Measured-G3-PI *conditional* bus ceiling |
| --- | ---: | ---: | ---: | ---: |
| G3: FFN2304 | ~21.0 M | **3.7599** | older comparator | **1.13373 tok/s** |
| G8: FFN1792 | 17,836,544 | 3.7982 | 34.2 | **1.33380 tok/s** |
| G9: FFN2048 | 19,409,408 | 3.7826 | 35.2 | **1.22565 tok/s** |

G8/G9 meet neither 1.5 tok/s **bus-only ceiling**; G8 is the fastest bus/weight-cost alternative. Actual CPU/RSP end-to-end speeds and truly disjoint LM heldout remain unknown. FineWeb/TinyStories/Alpaca heldouts have provenance caveats. **Do not promote based on these metrics.**

## Increment 3: MPS strict input/hash parity

Patched `experiments/t64_quality/train_t64cs.py`:
- Existing `MixtureSampler` retains positional compatibility; new optional `vocab_size` argument fails closed if any CPU-source train/eval ID is out of range, before CUDA/MPS transfer.
- Canonical trainer passes actual tokenizer size. MPS copies remain **blocking** instead of the original unsafe `non_blocking=True` from short-lived NumPy arrays. CUDA path unchanged.
- Regression test injects invalid token 9000 against vocab 8192 into ephemeral test-only memory and confirms train **and** evaluation fail safely.

The MPS bug affected earlier Mac training evaluations: incorrect backend n-gram hashes and occasional impossible token IDs (historically observed up to 105,553,173,299,512). The 600-step small model pilot was therefore retrained from scratch under fixed parity; old checkpoints remain immutable.

New real-data stress `experiments/t64_quality/audit_mps_sampler_backend_parity.py` verifies original source SHA pins and frozen persona, then runs CPU ↔ MPS batches at seeds 1996, 2026, and 4096, 256 batches ×8×128 each, **786,432 token positions**, **3,145,728 bigram+trigram slot identities** checked (two slot sizes, two n-gram types). **Zero mismatches**. Evidence `docs/research_notes/2026-10-12_increment3_three_seed_real_data_MPS_parity_v1.json`. This validates the input/hashing code path, **not** historical Mac checkpoint recovery.

## Increment 4: Strict full-LM collision-aware Engram ablation

`experiments/t64_quality/audit_collision_aware_engram_lm_pilot.py` independently rehashes three 600-step QAT model checkpoints, receipt/source frozen SHA, 614,400 tokens per arm, and replays the pinned Pan Docs external-source-family set. Existing v1/v2 failed trial folders are preserved for provenance.

| Arm | 614,400-token exploratory FineWeb NLL | Pan Docs NLL |
| --- | ---: | ---: |
| No Engram | 6.695270 | **6.667312** |
| Corrected-hash Engram | 6.703983 | 6.701766 |
| Exact-key + zero-start residual | **6.673601** | 6.694185 |

The exact-key checkpoint's **retrieval-on** NLL 6.694185 improves its own **retrieval-gain-zero** NLL 6.701656 by **0.007471**, but the separately trained no-Engram checkpoint remains **0.026873 NLL better**. Learned exact-key `tanh(gain_raw)=-0.0754436`, not direct evidence of positive retrieval gating.

Source-only slot admission hit fractions (8,192 sampled training positions/family):
- FineWeb bigram/trigram **18.7866% / 2.7832%**.
- TinyStories **47.4487% / 18.1152%**.
- Instruction **26.6602% / 7.7515%**.

Low especially FineWeb trigram coverage shows that a frequency-admitted 8,191-slot exact-key table is extremely sparse. Increasing hit rate or SD granularity may be useful, but cannot be promoted without bigger, multi-seed, clean evaluations. Pan Docs is outside **declared** training mix, yet overlap in raw FineWeb has not been exhaustively excluded. Evidence `docs/research_notes/2026-10-12_increment4_engram_600step_replay_ablation_v1.json`.

## Increment 5: New native 256 KiB prefetch allocation and conditional admission

Changed `benchmarks/n64/grouped_stream_probe.c` and isolated build script, with compile-only `GROUPED_PREFETCH_BYTES=262144`. This selects a **256 KiB next-layer reserve**, rather than the previous **2,113,536 B full-layer prefetch reserve**; strictly limits choices to 128/256/512 KiB or legacy full-layer mode. The new ROM still holds the **full 4,227,072 B G3 group**, **256-token INT8 hot KV** (262,144 B), two DMA slabs, activation/metadata buffers and real RSP INT4 fixture simultaneously, retaining standard **5/7/15/1** optimized PI settings. The strict independent verifier checks the build's exact prefetched reserve and explicitly rejects any claim that a true tiled transfer path has been implemented.

New physical ROM ID `t64rom1:84350145a63b9c3d311590e2`, ROM SHA256 `03cb547c4ac72098bef873b3efae78ae67a7ac72f22144abf008f4b69fbc10bf`. Raw immutable ROM/ELF/SRAM at `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_84350145a63b/`; matching SRAM SHA256 `9be0d1fa0d43a63200ed4500c6ca4775d86bb10ed1abee29fd9eaba08b187035`.

| Physical N64 result | Full-layer prefetch | **256 KiB reserve** |
| --- | ---: | ---: |
| Dynamic heap used at sampled peak | 7,780,752 B | **5,929,360 B** |
| Dynamic heap remaining at sampled peak | 326,088 B | **2,177,480 B** |
| Free heap recovered | baseline | **1,851,392 B** |
| PI throughput | 11.980892 MB/s | **11.980890 MB/s** |
| INT4 + full-group PI concurrency ratio | 0.894797 | **0.894836** |

**Physical safety caveat:** This proves a smaller **allocation reservation** and unchanged synthetic workload; it does NOT yet prove real block-prefetch tile ordering, GQA/attention, tokenization, frame/UI pressure, KV updates or complete decoder-generated tok/s. Heap high-water is from named lifecycle samples, not instrumented entire decoder.

`experiments/t64_quality/audit_n64_grouped_frontier.py` projects G8/G9 free heap under the *counterfactual simplifying assumption* only their resident group size changes: G8 **2,970,056 B**, G9 **2,573,768 B**. Only G3's **2,177,480 B** is physically measured. The illustrative 1,230,000 B reserve is a scenario, not an owner-approved minimum. All actual-model decoder admission flags remain FALSE. Report `docs/research_notes/2026-10-12_increment5_g3_g8_g9_256k_prefetch_frontier_v1.json`.

## Proceed on the next turn

Advance increment 6: put a native **actual 256 KiB tiled PI staging schedule** into the real G3/G9 pipeline, keeping RSP queue flush correctness and non-destructive console/SRAM locks; also run a clean MPS retrain of the previous A2/E1/M3 architecture trio under the fixed tokenizer/hash and sampler semantics at equal budgets. Follow with G8/G9 separate provenance-controlled source-family validation. Do not treat prior synthetic PI upper bounds as generated-token rates. Start from the latest clean `main`, run `./scripts/check_upstream_main_only.sh` before any file mutation, stage only named files, never modify the untracked Nintendo Power source tree, and preserve local inference/tape/checkpoint stores.
