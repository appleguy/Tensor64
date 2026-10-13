# Tensor64 / Ultra: scale, data diversity, experts, Engram, attention and QAT

**Date: October 13, 2026.** Canonical Tensor64 owner policy: **all model training on native Windows WRX80 CUDA**; Mac Pro coordinates repository, runs N64 hardware and inference only. Keep prior final/latest checkpoints and model sources immutable, preserve existing serving, N64, tapes, and unrelated agents. Private research authorized; no model publication authorized.

## Decision: more capable models REQUIRE more and different data, not only more passes

Independent source audit on WRX80 `T:\\z-scratch\\t64q1\\runs\\training_data_capacity_audit_20261013_v1.json`, numeric mirror in `docs/research_notes/2026-10-13_wrX80_frozen_corpus_capacity_and_integrity_v1.json`:

| Family | Frozen train tokens | Share | 80k-study exposures / train bytes | % of 4000 random 256-token windows containing EOS |
| --- | ---: | ---: | ---: | ---: |
| FineWeb-Edu | 138,211,316 | 45% | 2.13× | 20.7% |
| TinyStories | 87,552,452 | 20% | 1.50× | 86.6% |
| Alpaca-style instruction | 25,101,044 | 33% | **8.62×** | 78.4% |
| Synthetic persona (G11 snapshot) | 3,230,791 | 2% | 4.06× | not measured |

The three main sources contain ~251M distinct-position token *storage* (not certified distinct content). The old sampler draws random **256-token windows with replacement**, including windows crossing EOS/document boundaries. 20k steps exposes 163.84M tokens; 80k exposes 655.36M. The instruction source is small relative to its 33% share. Exact 64-token hash-screening sampled 40k train windows/family against stride-32 validation yielded zero exact collisions, but DOES NOT prove raw-document provenance/disjointness, semantic deduplication or source-family disjointness. Known historical TinyStories duplication warrants a deeper audit. Large additional 80k+ studies on these same source bytes risk diminishing returns and memorization.

The archived **128-token G11 generations** in `T:\\z-scratch\\t64q1\\runs\\generation_snapshots_G11_20261013_v1.json` are deeply unreliable: hallucinated Expansion Pak description about early transistors and railroads, generic Zelda story with no Zelda. Output conditioning and knowledge coverage must join FineWeb NLL as admission criteria.

**Proposed diverse v2 dataset:** start with ~1–2B de-duplicated source-document-level tokens, then scale to >2B once improving/holding quality. Blend high-quality educational/general facts, reference history and retro/modern computing, verified tutorials and code, some fiction/common-sense, structured arithmetic/reasoning, and *separate* high-quality multi-turn dialogue/instruction SFT. Do not let a 25M-token Alpaca-style instruction corpus supply 33% of every long pretraining budget by repeated re-sampling. Consider curated FineWeb-Edu, Cosmopedia v2 (synthetic educational content), and SmolTalk2-like multi-turn SFT as vetted candidate source families, preserving dataset provenance and user-private authorization. No new source bytes have been fetched by this increment.

Implemented **opt-in** `experiments/t64_quality/build_document_disjoint_corpus_v2.py` from SHA-pinned JSONL manifests, with global exact-document hash dedup, deterministic split independent of source/ordering, optional locked-document hash exclusion, frozen8K tokenizer, per-document offset spans, and aligned uint8 assistant-only loss masks. Implemented `document_masked_sampler_v2.py`, which samples **within** document boundaries, uses Engram sentinel context at document starts, never trains on user-turn targets, and computes masked cross entropy safely. Test fixtures use synthetic text and require aligned masks, document-hash split, loss gradient, and fail-closed SHA source mutation. The old trainer is **not** automatically connected to these files: no new actual model training may use this sampler until v2 trainer/source data gates pass and split-level quality tests are complete.

## Larger models and sparse experts fitting the actual N64 envelope

Verified CPU-instantiated parameter counts via `T64CSHybrid`, and static `footprint_report` at 8k vocab, four physical dense layers, 12 effective steps, hot KV=256 tokens. **Numbers below are analytical**; actual N64 streaming/random expert fetches have NOT been measured for these models.

| Candidate | Trained parameters | Predicted SC64 model footprint | Predicted PI bytes/token | Why test |
| --- | ---: | ---: | ---: | --- |
| G8 dense FFN1792 reference | 17.84M | 9.01MB | 8.98MB | Current quality/speed control |
| Dense width640 FFN2304 | 26.88M | 13.58MB | 13.54MB | Larger-quality teacher; bandwidth-challenged N64 |
| MoE16 Top2 expert FFN256 | 34.38M | 17.40MB | 6.21MB | Larger sparse capacity |
| MoE32 Top2 expert FFN256 | **59.58M** | **30.15MB** | **6.21MB** | ~60M parameter, flat 64MB cartridge-eligible if N64 fetch works |
| MoE8 Top1 expert FFN512 | 34.37M | 17.37MB | 6.21MB | Coarse expert, Top-1 routing control |
| MoE32 Top2 expert FFN128 | 34.42M | 17.46MB | **5.42MB** | Fine-grained, fewer active bytes |
| Hashed Engram131071×32 ×2 | 26.29M | 9.04MB, plus **16.78MB external table** | 8.98MB | N-gram retrieval capacity/control |
| GQA one KV head | comparable dense | 8.88MB | 8.85MB | Halve 256-context resident KV from 256 to 128KiB |

The MoE models use **route_mode=per_layer** to reuse the selected experts across recurrence passes. This yields eight selected expert loads/token for Top-2 with 4 unique layers, or four for Top-1, versus 24 loads if the router selected new experts on all 12 effective steps. Need measure expert-cache hit rate, router entropy, top1/top2 stability, expert load CV, capacity overflow, and data-specific QAT error. Routers should be balanced but not forced to the detriment of specialization. Evaluate aux balancing versus load-free online bias/EMA approaches, each as new opt-in controlled arm (see `phi-balancing` ICML 2026 and DeepSeek 2024 loss-free routing). Track physical cartridge PI DMA and SD locality; `cart_sdram_bytes` and `pi_stream` are **not** actual decode speed.

Engram is NOT default. Current 20k CUDA hash16k study E0 no-Engram FineWeb 3.8567 vs EH Engram3.8297, an exploratory improvement; older source-family Pan Docs pilot did not favor exact-key Engram. Follow up with controlled 131k×32 hashed table, **fingerprint-verified exact-key and frequency-admitted** alternative, different slot density, paired retrieval-on/off frozen checkpoint, heldout factual/retro/general-memory tests, and per-token microSD seek/latency (not just nominal bytes). The `E131k` pilot does NOT itself implement exact-key collision protection; distinguish variants. Headroom and caching matter more than raw SD table size.

**Attention:** compare 2 versus 1 KV heads at fixed query heads8, 256-token resident KV, attention over 128/256 training contexts, source-disjoint multi-turn tasks and N64 off-cart history tiers. Current hybrid QAT **fake quantizes INT4 weights**, but does NOT in the same hybrid attention path simulate full native INT8 KV and INT16 activation rounding; native N64 parity requires an isolated opt-in numerically verified version. Full attention still needed for hot 256; different tiered memory retrieval is separate from nominal 4096 context.

## QAT loss and longer QAT schedule

On the **same** complete CUDA-trained G11 `final.pt` (SHA256 `972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322`), 16 validation sequences/family were evaluated read-only on CPU, toggling the model's INT4 fake quantization without changing weights. Report `docs/research_notes/2026-10-13_G11_same_weights_Float_vs_INT4QAT_gap_v1.json`:

| Eval family | FP32 master NLL | INT4-QAT NLL | INT4 penalty |
| --- | ---: | ---: | ---: |
| FineWeb | 3.623724 | 3.673458 | **+0.049734** |
| TinyStories | 1.791538 | 1.820540 | **+0.029002** |
| Instruction | 2.805983 | 2.924678 | **+0.118695** |

This is a **matched-weight** quantization ablation, stronger than comparing a floating checkpoint to a later quantized checkpoint. It remains small/unlocked validation with known provenance caveats. G11 longitudinal study: FineWeb pre-QAT step60k=3.6176, immediately after QAT at65k=3.7978 and final80k=3.7136. The final INT4 model recovers partially, but quantization still costs quality. The 75%-step FP→QAT handoff is not sufficiently justified. Apple 2025 compute-optimal QAT research indicates optimal allocation varies by model/budget; 2026 WinQ addresses poor QAT convergence, and MoE quantization work emphasizes low-utilization experts needing better calibration.

**Test two QAT schedules at matched tokens:** full precision 50% → INT4-QAT 50%, versus 75/25 current. Then add an 80k/160k longer FP pretraining + gradual 8→6→4-bit phase and independent late low-LR recovery, but **only after expanded high-diversity data is pinned**. Include explicit FP32/QAT evaluation on identical final weights and eventual INT8 KV + INT16 activation parity, calibration per expert, head/output logits and RSP INT4 tile packing tests. Do not infer training improves simply by increasing old-source 80k steps.

## New v7 native CUDA queue prepared behind v6

`experiments/t64_quality/run_cuda_capacity_qat_v7.py` performs **nine** matched 48-step INT4-QAT canaries then 20k-step **163.84M-token** studies on native Windows WRX80 **sequentially**, after v6 terminal success and rehash of all its final/latest checkpoints. The arms are Q50 and Q75 dense controls, MoE16 Top2, MoE32 Top2, MoE8 Top1, MoE32 fine FFN128 Top2, Engram131k ×32, Dense640, GQA KV1. All use frozen original 8k tokenizer/Windows source pins, seed1996, exact 8k tokens per optimizer step, 64-token persona smoke samples, full final/latest SHA, CUDA free-VRAM and no-competing-trainer preflight. Any failed canary/checkpoint/source aborts future stages without touching other processes. Studies are **capacity screening only**; no automatic 80k+ on current small source. Use output-first genuine 96–128 token generation snapshots and independent decontaminated holdout before promoting anything.

## Next mandatory quality gates

1. Verify v5/v6 terminal receipts and preserve actual G11 128-token hallucination evidence. Check new model samples before NLL.
2. Ensure pending v7 launch stays blocked until v6 finished, and all models remain single heavy CUDA job at a time.
3. Prepare 1–2B diverse unique-document tokens under the v2 source manifest, and test a masked loss-aware trainer with no cross-document windows, keeping frozen tokenizer for this first curriculum experiment.
4. Set up matched Q50 versus Q75 paired model, zero-initialized exact-key Engram plus bigger hashed memory, expert utilization histograms/EMA routing, attention KV1 vs2. Keep 64MB flat ROM / 8MiB N64 / 256 hot KV constraints.
5. Once new corpus proven disjoint, train longer 80k–160k or 2B-token candidate(s) and distill a larger quality teacher into a smaller N64-deployable MoE, using QAT and actual N64 kernel latency as promotion gates.
