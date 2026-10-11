# Ultra: owner decisions and architecture research charter (2026-10-11)

> **Subsequent owner revision (2026-10-11):** See [canonical tiered-memory execution](2026-10-11_ultra_tiered_memory_execution.md). 256 resident fast-path tokens, tiered 512–4096 effective context, and 1.0–1.5 tok/s primary (2.0 stretch) supersede the 512-resident-context interpretation and earlier 2-seconds-per-token shorthand below. Historical decisions are retained for provenance.

## Canonical decisions

1. Optimize balanced intelligence: reasoning, knowledge, instruction following, conversational fluency, and personality. Do not optimize one metric at the expense of a severe weakness.
2. Approximately 2 seconds per generated token is acceptable; multi-second thinking pauses for difficult queries are permitted.
3. Guarantee at least 512 tokens of conversational context, with summarization; investigate 1024/2048/4096 only when quality and memory warrant it.
4. Use cartridge SDRAM, ROM, microSD and retrieval freely if they improve intelligence. Distinguish bounded latency and worst-case lookup stalls from average latency.
5. Text-only N64 interface; aggressively reclaim framebuffer, heap fragmentation and temporaries. Do not compromise safe N64 execution.
6. Ultra has a retro female character and console-era voice, but modern factual knowledge is allowed. The previous September-2002 knowledge cutoff is superseded; retain historical context as a personality attribute, not a factual prohibition.
7. Invest weeks in ambitious architecture research, matched training and hardware measurements.

## Revised memory policy

Retire the ungrounded 2 MiB blanket reserve. The analytic Pareto model now explicitly includes provisional Q1-derived proxies: static ELF 202 KiB, stacks/runtime 128 KiB, single text framebuffer 150 KiB, activation scratch 123 KiB, tokenizer index 16 KiB. Safety headroom is 512 KiB beyond these items. These are NOT a verified T64-CS allocation map. The previous 2 MiB reserve was an arbitrary hypothesis and was not evidence of required runtime memory.

Measure actual linker sections, stack high-water, framebuffer mode, tokenizer, scratch/arena lifetimes, KV cache, RSP DMEM and DMA staging. A future allocator should alias buffers only when their lifetimes provably do not overlap; validate at hardware runtime with canaries and high-water logging. Treat analytical fits as candidates, never as proof of deployment feasibility.

## Revised architecture frontier

- A0: completed dense 5-layer baseline, non-recurrent reference for instruction quality.
- A1: completed hybrid 3-loop, Top-2, 2-KV-head reference for general-text quality.
- A2: 3-loop, shared KV, 2-KV-head variant. Preferred first memory intervention because it avoids MQA quality risk.
- A3: shared KV + MQA, 3-loop, Top-2. Test only after A2 for longer-context tradeoffs.
- A4: Top-1 or per-layer expert reuse with matched training. Treat modeled bandwidth advantage as hypothetical until N64 measurements.
- A5: adaptive recurrence: 1-2 normal passes, 3-4 on difficult prompts, with explicit quality/latency thresholds.
- A6: external-memory augmented models (Engram/retrieval), with retrieval hit rate, worst-case latency, hallucination and source-quality tests.
- A7: alternative state-space / hybrid recurrent core; only advance on matched quality and true hardware throughput.

## Experimental priorities

P0: verify data/tokenizer hashes and checkpoint evaluation comparability across hosts; frozen 210-question set is candidate-not-gold and answer NLL is not accuracy. Evaluate instruction loss discrepancy and inspect real generations.
P1: verify 512-token runtime with itemized allocations and actual memory high-water; measure 1024/2048 sensitivity without promising those contexts.
P2: matched pilot shared-KV Top-2 vs original hybrid, then MQA, Top-1 and expert routing. Preserve existing WRX80/Mac queues.
P3: N64 hardware traces for PI/RSP/CPU overlap, actual expert reuse, DMA staging and full-token latency; no unmeasured speed claims.
P4: adaptive-depth and retrieval studies under 2 seconds/token average budget, allowing longer difficult-query pauses.
P5: modern-knowledge training and persona evaluation with explicit separation between character consistency and historical factual restrictions.

## Stop/go criteria

Do not promote an architecture solely for token/s or loss on one dataset. Require instruction quality, factual QA, free-form conversation, persona consistency, measured N64 latency, measured RDRAM high-water and reproducibility. Flag missing measurements rather than inventing them. Do not modify active training queues or production tape operations.
