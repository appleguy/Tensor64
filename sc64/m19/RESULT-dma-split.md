# m19 skeleton DMA-busy vs overhead split (console, PWD0, 8 tokens, 2026-12-20 ~5:50 AM PST)
Requested by ds4 review (review-20261220/ds4/RESULT.md, "cheapest measurement"). Same skeleton as run-1 plus accumulators: ticks from `dma_start` of each PI segment until the poll sees PI idle (`dma_busy`), versus load-node time. Log: `run-2-dma-split.log`; source `ladder/skel-dma/{skel.c,cfg.h}`; mac `~/T64-build/i16-sc64-skel19dma/run-1`.

| per token (8 tokens, all within 0.2 ms) | ms |
|---|---:|
| token total | 515.07–515.61 (mean 515.30; run-1 514.79) |
| load node sum (576 loads, 758 segments) | 493.51–493.68 |
| DMA busy (dma_start to observed idle) | 491.34–491.52 |
| load overhead (node − DMA busy) | 2.16–2.20, of which head repair 0.54 |

Result (measured): 24,256,128 raw bytes / 491.44 ms = **49.36 MB/s** effective in-skeleton transfer rate (upper-bound on time: includes poll-detection latency and the 8 B PWD0 lead-in per segment). Non-DMA load overhead is only ~2.2 ms. So the DS4-inferred "~3.1 ms skeleton-specific overhead" is really ~2.2 ms, and the dominant +5.5..8.6 ms vs the plan is the **sustained PI rate (~49.4 MB/s, matching the 49.536 MB/s stream measurement) versus the planner's 51.5·(1−0.0028)**. Planner rate input should be ~49.4–49.5 MB/s, not 51.5.
Caveats: stand-in kernels; SD/RSP hidden costs unchanged; dma_busy measured at poll granularity (CPU nodes spinning keep polling, so quantization small).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
