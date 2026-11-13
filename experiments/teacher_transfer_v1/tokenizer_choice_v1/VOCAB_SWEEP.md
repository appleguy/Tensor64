# Student vocabulary sweep: BPE efficiency, placement and latency screen

## Fit and held-out results

Reused `build_teacher_written_tokenizers.py`, `fit_v3.jsonl`, the matched 1,593-record seed files, the same 15% `source_family` holdout (1,364 train / 229 held out), NFKD-to-ASCII normalization, P1 controls 0–8, ByteLevel pretokenization, and `min_frequency=2`. The qwen-mix and nemo-mix fits at 24,576, 32,768 and 49,152 use fit_v3 plus teacher train-split answers.

| Tokenizer | Vocab | tok/char reviewed | tok/answer reviewed | tok/char Qwen-written | tok/answer Qwen | tok/char Nemo-written | tok/answer Nemo | prompt mean / p95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P16 control | 16,384 | 0.2150 | 38.42 | 0.2102 | 38.49 | 0.2057 | 36.12 | 19.7 / 28 / 28 |
| qwen-mix | 16,384 | 0.2135 | 38.14 | 0.2086 | 38.19 | 0.2029 | 35.64 | 20.2 / 29 / 31 |
| nemo-mix | 16,384 | 0.2133 | 38.12 | 0.2085 | 38.17 | 0.2028 | 35.62 | 20.2 / 29 / 31 |
| qwen-mix | 24,576 | 0.2045 | 36.53 | 0.1997 | 36.57 | 0.1938 | 34.03 | 19.7 / 29 / 30 |
| nemo-mix | 24,576 | 0.2045 | 36.53 | 0.1997 | 36.57 | 0.1938 | 34.03 | 19.7 / 29 / 30 |
| qwen-mix | 32,768 | 0.2003 | 35.79 | 0.1952 | 35.73 | 0.1896 | 33.30 | 19.2 / 28 / 29 |
| nemo-mix | 32,768 | 0.2003 | 35.79 | 0.1952 | 35.73 | 0.1897 | 33.31 | 19.2 / 28 / 29 |
| qwen-mix | 49,152 | 0.1950 | 34.84 | 0.1902 | 34.83 | 0.1842 | 32.35 | 18.8 / 28 / 28 |
| nemo-mix | 49,152 | 0.1951 | 34.86 | 0.1903 | 34.84 | 0.1843 | 32.38 | 18.8 / 28 / 28 |

Reviewed tok/char falls 4.9%, 6.8% and 9.3% at 24k/32k/48k vs P16. Qwen/Nemo fits are nearly tied; this is a vocabulary-size effect, not evidence of teacher-specific tokenizer quality.

## Corrected physical baseline and placement

The actual baseline is **783.774520 ms/token and 7,579,584 B measured RDRAM high-water**, mean of physical captures B1/B2 (`codesign/binding_chain_750/RESULT.md`; baseline ROM source_ref `8e73370`, SHA-256 `e79a90fa…abacf55`). The matching physical build manifest records `g3_rows.bin` 4,456,448 B and `z3_head.bin` 1,089,792 B. Runtime source keeps embedding rows at the cart ROM address and reads one 272 B row/token; `load_asset()` copies the head into RDRAM. `e2e_core.h` keeps both float32 logits[V] and int32 q6[V] arrays in RDRAM state. Build map `.bss` is 1,142,680 B (`.bss.state` 868,320 B); it is supporting build evidence, not the measured high-water.

The previous 8,673,016 B P16 estimate counted the resident head twice and omitted a second 4V scratch vector. Correct residual calibration: `core_rest = 7,579,584 - A(33,024) - B(1,056,768) - logits(4V) - q6(4V) = 6,358,720 B`. `core_rest` is a measured-baseline residual, not an independent static allocation proof. The requested RDRAM layout is `core_rest + head A/B + logits + q6`. Rows and tokenizer tables stay on SC64 SDRAM; the source head asset also remains in the cart image while its loaded copy resides in RDRAM.

The table's cart totals include only these scoped assets: embedding rows, tokenizer tables, and source head (not the whole ROM). The deterministic forced-tier solver checks both the current 7,597,480 B strict RDRAM policy and 8,388,608 B physical capacity. `OPTIMAL_EXPERIMENTAL` is a solver result, not a deployable layout certification.

| Vocab | Tokenizer tables B | Rows + tables on SC64 B | Head source in cart B | Scoped cart assets B | Requested RDRAM B | Strict margin / fit | Physical margin / fit | Head A+B RDRAM B | Head MAC proxy ms | PI bytes/token (delta vs P16) | PI service estimate ms/token |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 295,725–296,042 | 4,752,173–4,752,490 | 1,089,792 | 5,841,965–5,842,282 | 7,579,584 | +17,896 / yes | +809,024 / yes | 1,089,792 | 20.875 | 286 (+0) | 0.018400 |
| 24,576 | 451,656–451,677 | 7,136,328–7,136,349 | 1,618,176 | 8,754,504–8,754,525 | 8,173,504 | −576,024 / no | +215,104 / yes | 1,618,176 | 30.996 | 286 (+0) | 0.018400 |
| 32,768 | 608,941–608,970 | 9,521,837–9,521,866 | 2,146,560 | 11,668,397–11,668,426 | 8,767,424 | −1,169,944 / no | −378,816 / no | 2,146,560 | 41.118 | 287 (+1) | 0.018452 |
| 49,152 | 925,336–925,420 | 14,294,680–14,294,764 | 3,203,328 | 17,498,008–17,498,092 | 9,955,264 | −2,357,784 / no | −1,566,656 / no | 3,203,328 | 61.360 | 287 (+1) | 0.018452 |

The 24k layout fits physical RDRAM but exceeds the current strict budget. 32k/48k exceed physical capacity. These are the old resident-head layouts; the streamed-head alternatives below satisfy the strict scoped solver budget.

PI service prices one 272 B embedding-row request, one 8 B tokenizer-offset request and one mean token-piece request/token using the PI-v2 linear law (`57.967 + 2.407765*bytes` ticks/request at 46.875 MHz). These totals are estimated at 286/287 B per token; the 32k/48k estimates add 1 B/token vs P16. The law was fit from 512 B upward, so the tiny requests extrapolate below its fit floor. Prompt-side BPE search is not priced. Head MAC is the rank-128 analytic proxy `40.4851 ms × [128×(512+V)] / [8192×512]`, A+B only, not unpack/argmax.

## Net latency screen

The latency anchor is the measured physical P16 mean, 783.774520 ms/token. Only the source Tick profile's deltas (0, 14.019, 27.996, 55.909 ms at 16k/24k/32k/48k) are transferred onto that anchor; charge only candidate-minus-P16 PI cost because baseline PI is already in the physical anchor. Candidate anchored times are 783.774520, 797.793520, 811.770571 and 839.683571 ms/token. Tick deltas come from the G5/R2/F1344 `p5_sd8_hold_steady` simulation, extrapolated from 8k calibration; physical head-ratio probes cover only through 16k. Values above 16k are projections, not measurements.

| Vocab | Reviewed tok/char | Token saving ms/char | Added per-token cost ms | Added cost ms/char | Net ms saved/char |
|---:|---:|---:|---:|---:|---:|
| 16,384 P16 | 0.2150 | 0 | 0 | 0 | 0 |
| 16,384 qwen/nemo mix | 0.2135 / 0.2133 | 1.176–1.332 | 0 | 0 | +1.176 to +1.332 |
| 24,576 qwen/nemo | 0.2045 | 8.230 | 14.019 | 2.867 | +5.363 |
| 32,768 qwen/nemo | 0.2003 | 11.521 | 27.996–27.9961 | 5.608 | +5.914 |
| 49,152 qwen/nemo | 0.1950 / 0.1951 | 15.597–15.675 | 55.909–55.9091 | 10.902–10.908 | +4.689 to +4.773 |

Net formula: `(0.215 − candidate reviewed tok/char) × 783.774520 − candidate tok/char × (Tick delta + candidate PI − P16 PI)`. These are resident-head counterfactuals, not the streamed-head estimates below. No vocabulary selection is made; student-quality evaluation remains necessary.

Tokenizer hashes, full metrics, component inventories, solver results, model inputs and per-variant net rows are in `VOCAB_SWEEP.json`.

## Solver-generated streamed full-head alternatives

`n64_cost_rows.streamed_head_layout` extends the deterministic `optimize.solve` model: A stays resident, B is on cart and scanned once per output token through one 8,192 B RDRAM stage; both V-length output vectors stay resident. Embeddings and merge/decode tables remain cart-resident. This is a hypothetical layout, not a runnable ROM or implemented kernel. The fit is scoped: the solver packs only the inventoried vocabulary assets, not the rest of the ROM, its reserved windows, or other runtime allocations. The baseline physical ROM is already 66,715,648 B (`codesign/binding_chain_750/RESULT.md`); whole-cart packing, bank placement and actual RAM lifetimes remain unverified and may prevent deployment. The 6,358,720 B baseline residual is not a proof of lifetime coexistence.

| Vocab | RDRAM B | Strict margin B | Scoped cart assets B | B-head PI B/token | 8 KiB requests | B-head PI ms/token | Tick head delta ms/token | Modeled total ms/token | Net ms saved/char |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24,576 | 6,596,544 | 1,000,936 | 8,754,504–8,754,525 | 1,585,152 | 194 | 81.662 | 14.019 | 879.456 | −11.337 |
| 32,768 | 6,662,080 | 935,400 | 11,668,397–11,668,426 | 2,113,536 | 258 | 108.882 | 27.996 | 920.653 | −15.895 |

The 16k anchor remains the **measured** 783.774520 ms/token and 7,579,584 B; 24k/32k numbers are models, not measurements. Head PI uses the same linear PI-v2 service law, charging every B byte and request; no overlap is assumed. Input row is 272 B/token (about 0.015 ms), and detokenization offset/piece requests are about 0.003 ms/token; only their difference vs P16 is added. Tick deltas represent the head/decoder compute proxy, not a measured streamed-head kernel. Formula: `783.774520 + Tick delta + streamed PI − baseline PI`, then multiply by reviewed tok/char and compare with `0.215 × 783.774520`. Actual layout may require repacking tiled codes/scales; stage handling, PI contention/overlap, cache effects, prompt-side merge traffic and all runtime/kernel changes are unpriced. The PI law is extrapolated for tiny tokenizer requests. No shortlist behavior or quality is assumed. These strict-tier scoped solutions do not establish whole-system viability; vocabulary choice stays open for quality evaluation.

## Whole-image inventory (partial, not a fit certification)

`whole_image/inventory.py` reproduces the pinned physical ROM byte for byte by hashing each manifest extent and each intervening range, and validates fixed asset offsets with `codesign/rdram_placer/optimize.py`. `whole_image/pinned_16k.json` records all 66,715,648 cartridge bytes; the flat 64 MiB image has 393,216 B remaining. The unclassified intervals include runtime, filesystem metadata and padding and are **not** assumed reclaimable. The 429,504,512 B trained Engram bank is a separate SD asset, not a mapped flat-ROM section; its export-manifest hash is recorded, not freshly verified by this checker. The baseline guest takes pretokenized prompts: the diagnostic BPE tokenizer tables and visitor tokenizer runtime are not in this physical image.

This is an **incomplete** whole-image implementation: 24k/32k shape-only images, tokenizer sections and placement, and strict/physical RDRAM lifetime and stack bounds are not implemented. The 7,579,584 B physical high-water is a sample, not a complete allocation bound. Separate SD streaming, the 512 MB banking frontier, vocabulary-dependent trained weights, head-streaming runtime, and student quality are not established by this inventory; no selection or measured speed claim follows.

A relaxed shape-only asset bound (core4 reduced to its unpadded export size; runtime, tokenizer, metadata, SD and all alignment omitted) is 67,217,556 B at 24k and 69,974,164 B at 32k. Both exceed 67,108,864 B before the omitted sections, assuming unchanged non-vocabulary tensor shapes. This is a conditional negative flat-cartridge bound, not a trained model or a complete projected inventory.

### Three-space baseline and tokenizer-bound counterfactuals

`whole_image/spaces.py` checks the pinned image's manifest asset slices against all staged file hashes, validates row/head read windows, maps all eight trained Engram tables over the checked SD extents, verifies the 429,504,512 B SD bank hash, and partitions the ELF/map-derived 8 MiB RDRAM address space. The 66,715,648 B ROM and SD bank are **independent media**: the actual 16k physical control uses both and is not a flat-all-assets deployment. RDRAM's 7,579,584 B high-water and margins (17,896 B strict; 777,644 B hard) are sampled, not worst-case heap/stack lifetime proofs. `whole_image/physical_16k_spaces.json` contains the address partition and exact SD table/extent mapping; 512 MB cartridge banking is not assumed. Physical B1 reports eight 512 B SD reads/token and mean SD job duration 6.798574 ms/token across 128 tokens; that time is already within the measured token anchor and is **not added again**.

`whole_image/projections.py` converts the hash-verified actual four diagnostic BPE files to the existing SC64 visitor layout and hashes every header, byte-ID, decode-index/pool, merge-hash and control range. Exact built visitor sizes are 1,404,968 B (24k) and 1,529,384 B (32k). Adding those to the deliberately relaxed unpadded shape-only model asset bound yields 68,622,524 B / 71,503,548 B: both exceed the 67,108,864 B flat cartridge limit even before executable code, filesystem metadata, and placement padding, assuming unchanged non-vocabulary tensor shapes. The SD bank remains separate. This is a conditional negative bound, not an actual candidate ROM, proof about different model geometries, or a measured speed. The existing latency projections price marginal full-head PI and Tick CPU proxy against the same physical anchor; prompt tokenization, concurrency and actual streaming-kernel costs remain unmeasured.

Next experiment: train and export matched 24k and 32k students with checkpoint-to-export verification and shared held-out quality evaluation; implement an actual tokenizer-integrated streamed-head runtime with explicit heap/stack bounds, repack assets and retain the pinned SD-bank contract; then run locked physical console captures with guards, token/CRC correctness, SD/PI traffic and per-token timings against the same 16k control. No vocabulary choice is frozen by this bound.

### Whole-image counterfactual reservations

`whole_image/whole_fit.py` and `whole_image/counterfactual_layouts.json` retain every byte of the measured 16k ROM—including the 1,786,048 B core-4 gap and all unclassified code/filesystem/padding ranges—replace only rows/head with shape-only sizes, add the hash-verified diagnostic visitor tokenizer sections, and record every new alignment byte. The deterministic candidate reservations occupy **70,877,224 B (24k)** and **73,758,248 B (32k)**, overflowing flat 64 MiB by 3,768,360 / 6,649,384 B. These are not ROM builds: retained filesystem pointers are not relocated, the code/metadata may grow, and candidate rows/head and tokenizer runtime do not exist. The previous smaller asset-only negative bound remains the stronger conditional impossibility result; this reservation demonstrates explicitly what was not dropped, not a claim that this packing is optimal. The SD bank is separate in both cases.

The same checker derives counterfactual 6,596,544 / 6,662,080 B sampled RDRAM from the physical ELF/map non-heap partition and captured heap usage: subtract the actual loaded head, add its A component and an 8 KiB staging buffer, then grow two V-length output arrays. The existing solver checks this sample-derived decomposition against both 7,597,480 B strict and 8,357,228 B usable hard tiers (the physical device has 8,388,608 B). Its abstract addresses and margins are **not** an allocation/lifetime proof: allocator overhead, changing code and data, simultaneous heaps and worst-case task/interrupt stack remain unknown. The missing trained model, actual runtime/build and quality/hardware experiments are explicit fields in the machine-readable report; no arbitrary baseline residual or manufactured model weights are used.
