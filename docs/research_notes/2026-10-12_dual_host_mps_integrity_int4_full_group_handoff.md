# Tensor64 / Ultra continuation: corrected dual-host experiments and native G3 INT4 overlap

**Date:** 2026-10-12. Continues from `5ad1149`. Everything here is PRIVATE personal research, not model release authorization. Work on main, no private training bytes committed. All existing checkpoints preserved. Mac GLM/DeepSeek serving, WRX80 inference, unrelated agents, and LTO production untouched. N64 was intentionally warm-relaunched under its serial supervisor for separately attributed physical tests.

## 1. WRX80 G8/G9 completion: hashes, token budgets, source data

The overnight runner `T:\z-scratch\t64q1\runs\overnight_streamed_long_20261012_v3\events.jsonl` ended with `LONG_SERIES_COMPLETE`. Independently recalculated hashes of `final.pt` AND `latest.pt` for each model, matching immutable receipt SHA256. Checked 80,000 steps, **655,360,000 tokens per arm**, final QAT=true, exact receipt/cfg match, frozen persona/tokenizer pins and zero exit. Independently hashed all six current train/val `.bin` files on Windows against the receipt pins: **6/6 match**.

| Same-budget arm | Parameters | FineWeb NLL (exploratory) | Legacy heldout persona | Checkpoint SHA256 |
|---|---:|---:|---:|---|
| G8, 2 groups ×2 layers ×3 passes, FFN1792 | 17,836,544 | 3.7982 | 34.2 | `bf3ef1bba498026beb464ff61a799bfcc520e33ddd566f557f4421a9e0b488c9` |
| G9, 2×2×3, FFN2048 | 19,409,408 | 3.7826 | 35.2 | `92cdb940da5810d32d843a83ce1e30e669c91f266a0aeaae658287ac395e114c` |
| G3, 2×2×3, FFN2304 historical control | ~21.0M | **3.7599** | not matched in this note | previous checkpoint validated |

Physical measured PI group throughput ~11.981 decimal MB/s gives **bandwidth-only analytical upper bounds**, G8 **1.3338**, G9 **1.2257**, G3 **1.1337 tok/s**. Native decoder token rates remain UNMEASURED. G9 is a plausible quality/traffic Pareto point, but not a recommendation to promote without source-family-heldout comparative validation, CPU/RSP cost, deployment executable and live RAM budget. Contaminated TinyStories/instruction validations are never considered independent gold.

## 2. Two severe Mac MPS integrity bugs found and fixed

### A. Engram hash wrong on MPS

`ngram_slot_ids()` uses 64-bit multiplication, uint32 mask and XOR. Apple MPS returned rounded/different slot IDs for identical token sequences compared with exact CPU semantics. Across three seeds, nearly **97–99%** of the 384 sampled bigram/trigram entries differed. This means earlier Mac Engram training and CPU/N64 evaluation could address different learned hash buckets. Patch in `experiments/t64_quality/t64cs_hybrid.py`: calculate no-gradient slot hashes on CPU for MPS input, transfer small slot indices back to MPS. Exact-key Engram fingerprints are also now compared on CPU for MPS to avoid 64-bit fingerprint rounding; embedding lookup and gradients stay on MPS.

### B. Nonblocking temporary host→MPS transfers corrupted token IDs

`MixtureSampler.batch` did `torch.from_numpy(np.stack(rows)).to(mps,non_blocking=True)`, while the NumPy-backed temporary could be freed or reused before readback. We observed impossible token IDs up to **105,553,173,299,512** despite maximum input corpus token ID 8,191. Original seeded 600-batch check failed at batch 44; after `non_blocking=(device.type=='cuda')`, **600/600 CPU↔MPS full batch tensors were identical**. Tests `test_mps_sampler_transfer_parity.py` (256 synthetic seeded parity batches) and `test_engram_mps_hash_consistency.py` (three seeds, various slot sizes, exact fingerprint forward+grad) pass.

**Research consequence:** The prior Mac A2/E1/M3 quality ranking and learned Engram gate ablations are now *historical exploratory*, not clean apples-to-apples evidence. Retrain at matched budgets after input/hash parity fixes before model promotion. Existing checkpoints never touched.

## 3. True-language-model controlled Engram pilot (fixed backend)

Isolated driver `experiments/t64_quality/train_collision_aware_engram_lm_pilot.py`; private immutable output `/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/engram_full_lm_matched_20261012_v3/`.

Three controls: no memory; current hashed memory with **CPU-correct hash**; exact-key guarded, frequency-admitted memory with **zero-initialized trainable residual**. Same from-scratch seed 1996, frozen mixture, tokenizer and persona SHA pins, 600 steps ×8 batch ×128 seq = **614,400 learning tokens per arm**, QAT final quarter. Small 128-dimensional dense recurrent model, 2 layers ×2 passes; model params **1.345M / 1.886M / 1.886M**. Exact-key tags add external cost. Independent SHA256 rehash of all three model checkpoints and receipt checks passed.

| Model | Exploratory FineWeb NLL | External-source-family Pan Docs NLL |
|---|---:|---:|
| No Engram | 6.695270 | **6.667312** |
| Current hashed | 6.703983 | 6.701766 |
| Exact-key collision-aware | **6.673601** | 6.694185 |

Exact-key gain learned from zero to **tanh(raw)=−0.07544**, not necessarily a positive retrieval benefit. Results mixed: exact wins FineWeb by 0.0217 NLL but trails no-memory by 0.0269 NLL on Pan Docs. This is small, single-seed and Pan Docs is absent only from **declared** mix, not exhaustively proven absent from entire FineWeb web source. **DO NOT PROMOTE**. Earlier aborted `v1`/`v2` pilots and logs preserved, never silently merged.

Numeric report `docs/research_notes/2026-10-12_engram_full_lm_corrected_mps_600steps_v1.json`.

## 4. Native real G3 full-group INT4 RSP overlap and queue scheduling

On actual N64 + Expansion Pak + SC64 firmware 2.20.2, `MODEL_GROUPED_I4_PI=1` adds a physically executed, independent fixture:

- Keep modeled full **4,227,072 B** current G3 core group, **2,113,536 B** next-layer prefetch, **262,144 B** hot 256-token shared-KV, model metadata, scratch, and two DMA slabs allocated *simultaneously*.
- Deploy the **real `gemv_i4v_submit` RSP INT4 kernel**, 32×64×2,048 repetitions = **4,194,304 MACs** alongside a second full 4,227,072-byte SC64 ROM→RDRAM group streaming pass.
- Run 3 matched trials with PI-only, INT4-only and concurrent. Verify full group sample signatures match, RSP standalone output equals concurrent output, all full-case allocator results passed, and independently verify unique ROM SHA, correct PI 5/7/15/1 registers, guest DONE/CRC, bounded clock and all expected event counts.

**The first physical ROM `4a0c7b0` had no explicit RSPQ flush** before PI. Its matched median simultaneous/(PI+RSP serialized) time was **0.999973**, nearly zero overlap. Reading the pinned libdragon `rspq.h` established that `rspq_block_run` alone does NOT guarantee an idle RSP wakes and starts; `rspq_flush()` is necessary. A one-line scheduling fix caused the second physical ROM `535af8e` to achieve median **0.893885**, with essentially all of the ~1.98 million INT4 ticks hidden under ~16.55 million PI ticks. The stage durations in Count ticks (median):

| Metric | Without flush | With explicit flush |
|---|---:|---:|
| PI-only full group | ~16,546,079 | ~16,546,486 |
| INT4-only 4.19M MACs | ~1,940,652 | ~1,976,643 |
| Concurrent full group + INT4 | ~18,486,837 | **~16,557,451** |
| Concurrent / serial reference | 0.999973 | **0.893885** |

Physical optimized full grouped-stage throughput remained **~11.981 MB/s**. This corrects the prior Q16 proxy's ambiguity: the **deployed INT4 kernel** can overlap with PI, provided the RSP queue is flushed. It still represents a repeated 32×64 INT4 fixture, not all layer attention/FFN/GQA/KV and not actual generated tokens/sec.

Independent strict verifier and private ROM/SRAM artifacts:
`scripts/verify_grouped_stream_physical.py`
`/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_4a0c7b00dcd1/` (negative scheduling control)
`.../grouped_pi_g3_535af8ebfaba/` (fixed timing)
`.../grouped_pi_g3_27b0ca79b878/` (fixed timing + native heap checkpoints)

The generic older extractor deliberately emits exit 2 for this G3 experiment's unregistered schema. Only the stricter experiment-specific independent verifier is accepted. Never claim a generic schema pass.

### Actual sampled physical heap headroom

A third ROM measured `sys_get_heap_stats` and `mallinfo` at four lifecycle milestones while the RSP overlay, INT4 block and all modeled 256-token allocations were live.

| Runtime milestone | Heap used | Heap remaining |
|---|---:|---:|
| Before grouped buffers | 754,704 B | 7,352,136 B |
| Full group + prefetch + 256-token hot KV | 7,714,088 B | 392,752 B |
| INT4 fixture and RSPQ block alive | **7,780,752 B** | **326,088 B** |

System heap size measured **8,106,840 bytes**; console RDRAM is 8,388,608 bytes. This is a **sampled synthetic benchmark heap peak**, not an end-to-end decoder high-water; page/framebuffer/tokenizer/full operator demand unknown. 326,088 B remaining gives very little safe deployment margin. The **2,113,536 B whole-layer prefetch buffer** is the leading target for tiled reduction, preferably ≤128–512 KiB staged buffers, with real INT4+PI overlap and memory high-water retested.

Numeric reports:
`docs/research_notes/2026-10-12_physical_g3_production_int4_gemv_overlap_v1.json` (negative control)
`2026-10-12_physical_g3_int4_rspq_flushed_v1.json` (positive)
`2026-10-12_physical_g3_int4_heap_highwater_v1.json` (native heap)
`2026-10-12_g3_native_int4_flush_memory_frontier_v1.json` (matched 80k model quality/bandwidth frontier)

## 5. Bounded next work from here

1. Port packed **G3/G9 native model weights**, tokenizer/head, INT4 operator ordering and recursive shared KV into a versioned <64 MiB ROM; compare 24-token bit-exact host oracle first, then physical end-to-end multi-token decode. Actual tok/s remains **NOT MEASURED**.
2. Reduce whole-layer prefetch from 2.11 MiB toward segmented slabs using the verified no-loss PI latency, issue `rspq_flush` for concurrent INT4 work, measure native true heap high-water including tokenizer, attention scratch, UI, allocator and RSPQ. Protect at least a healthy safety margin.
3. Rerun the equal-budget Mac A2/E1/M3 architecture trio using fixed MPS sampler/hash behavior; before that do not promote the older M3 or Engram checkpoint on contaminated training arithmetic.
4. For Engram, run larger/multi-seed matched clean language-model pilots, add key/admission hit and miss census, compare to no-memory with collision-aware and zero-start residual, measure external SD lookup latency and cache; do not promote from the 600-step mixed result.
5. Evaluate 80k Windows G3/G8/G9 on a separate provenance-audited source family with the same tokenizer/quant mode. Preserve all historical runs, inference, unrelated agents and paused/prod tape.

Responding **Next** should start by checking live queues/receipts and current console supervisor state, not by repeating this report.
