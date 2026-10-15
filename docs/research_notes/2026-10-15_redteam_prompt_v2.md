# Tensor64 red-team prompt v2 (GLM-5.3 Flash audit specification)

This file defines the prompt for the next independent red-team audit using local GLM-5.3-Flash on Mac Pro (via Colibri Metal).
Saved copy for runner: `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/tensor64-redteam-prompt-v2.txt`.

Evidence pinned to commit `c831d22` (2026-10-15T18:50:00Z).

## Core evidence incorporated:
- **P1**: SOL5 exact GEMV pipeline (460.673 ms/token, 2.171 tok/s at full 128 context, passing all token/logit CRCs).
- **P2**: Fixed-point RSP softmax regression (580.053 ms/token) due to 16 KiB CPU I-cache aliasing; reciprocal norm/softmax developed.
- **P3**: Streamed FFN physical probe: 96.9%–99.7% realized overlap, but adds 56.7–237.5 ms/token latency; 7.60 MiB RDRAM peak.
- **P4**: Engram v2 e2e decoder integration: 433.4 ms/token physical, 6.89 MB RDRAM, 160/160 generated tokens bit-exact.
- **P5**: SC64 64 MiB hardware wrap confirmed (79.7 MB ROM wrapped); active table rows compacted to ~79 KB.
- **T1**: Factual MC at chance (0.26–0.29 vs 0.245); L200 (5B) and L210b (knowledge_v1) queued.
- **T2**: Verified optimizer contract: 0 weight decay and 5x LR multiplier already supported in `train_t64cs.py`.
- **S1**: Simulator blind held-out validation: +2.9% ms/token error.

## Review focal areas:
1. Decision: Winner or no winner?
2. The 64 MiB compaction trap: does ~79 KB active table preserve NLL without degenerating into trivial n-gram memorization?
3. Streamed knowledge FFNs (adding 56–238 ms) vs. scaling resident recurrent core capacity.
4. RSP kernel offloading roadmap to avoid CPU I-cache thrashing while respecting 4 KiB IMEM/DMEM limits.
5. Ranked falsifiable probes across Lanes H, M, and C.
