# CDB console limits · October 2026

This snapshot records October’s memory allocations, timing model, context goals and build assumptions. The 512 MB SD allocation was a project budget. For N1, use [the current shape and measurements](SKILL.md). Current console rule (R0438, 2026-12-27): every on-console model test and deployment uses 128 tokens total, including the formatted prompt and reply; other context sizes are PC experiments only. The October 256-token hot KV target and context notes below remain historical.

Hardware: NEC VR4300 CPU, RSP vector unit (INT4 GEMV kernels), 8 MiB RDRAM (Expansion Pak), SummerCart64 with 64 MiB SDRAM
streamed over the PI bus, SD card (512 MB budget) read through the cart. Decode is one token at a time, context 128, never
batched in the October engine. The chosen model and engine determined the widths, routing and context.
Timing claims come from the console or Tick, never from LLM estimates (owner 2026-10-21).
The October target was **256-token resident hot KV**, plus larger effective history; ctx128 described that month’s
reference implementation (`docs/USER_REQUIREMENTS.md`, October 12/13 overrides).

| Limit | Value | Label / source |
|---|---|---|
| CDB3 + real Engram, October PI timing | 950.99 ms/token (1.052 tok/s) | MEASURED-PHYS, `docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md` |
| Faster PI timing (PWD 4, RLS 0) | x1.314 PI throughput, byte-exact | MEASURED-PHYS, ledger PI sweep (dc2eb8a) |
| CDB3 + real Engram at fast PI | 835.50 ms/token hold, 821.88 p5; SIM-TICK hold 836.201 | MEASURED-PHYS n=3 strict PASS, ledger 15:2x 10-22; held-out PASS |
| PI register writes | only with the PI idle (DMA+IO busy clear), then read back: writes during a DMA are dropped | MEASURED-PHYS + ares n64/pi/io.cpp:89-90, ledger 14:1x 10-22 |
| Every matrix width | multiple of 64 (RSP tile + INT4 QAT tile) | F672 left a 32-column CPU tail: +180-188 ms/token, MEASURED-PHYS `2026-10-21_moe_stream_physical_results_v1.md` |
| Expert routing | October engine needed routes before the associated prefetch; previous-token routing is implemented. Alternative early routing needs a feasible dependency/transfer schedule | ENGINE contract; principal notes 528b3e3 |
| Expert per group | tied across the 2 loops; a second choice = one more expert load (~33 ms PI at F640) | ANALYTIC |
| Router on the CPU | +0.108 ms/token exposed in the tested slow-PI P3p schedule; not universally free after changing PI/overlap | MEASURED-PHYS n=3, A2 P3p (ledger 11:0x 10-22); fast-PI held-out has mixed case verdicts (296d6377) |
| Cart image (weights + experts) | <= 64 MiB - 128 KiB save area; A2 CDB3-MoE = 60,997,632 B | ANALYTIC capacity tool, ledger A2 addendum |
| RDRAM high-water | physical 8,388,608 B; strict budget 7,597,480 B; exploratory stretch to 8,357,228 B. A2 P3p 8,152,736 B | policy versus MEASURED-PHYS A2; exact shape/layout matters |
| Engram | 8 SD row reads/token, INT4; compute 6.67 ms hidden in the tested SOL11 schedule; RDRAM increment is layout-dependent | MEASURED-PHYS SOL11; not a universal hiding guarantee |
| SD vs weight DMA | October SD-to-cart-SDRAM/libcart path serialized; a separately measured async SD-to-BRAM path can overlap card work with PI and needs composed validation | MEASURED-PHYS ledger 17:1x 10-21 and `2026-10-21_sd_pi_overlap_physical_results_v1.md`; no combined real-MoE timing implied |
| Vocabulary | 8K now; ~16K is about the plain-head ceiling; a 152K head ~640 ms + 39 MB | ANALYTIC |

## Consequences for training
- Tick timing PASS is not capacity validation: matching dense fv3 manifest estimates 7,454,880 B, capture reports
  8,126,704 B. Fit flags are estimates pending an exact allocation ledger. Dense packed15/ROWS12 source and host build
  already exist; physical packed-row/timing and trained-image/combined-MoE proofs remain. See
  `docs/research_notes/2026-10-22_panel_source_corrections_v1.md` before planning redundant implementation work.
- Active work is constrained by the time envelope, kernels and schedule; it is not a fixed hardware FLOP allowance.
  More memory capacity, better training, improved numerical representation and better execution are all candidate levers.
- More unique layers beat more loops at equal unique parameters (results.md), and both cost console time.
- Owner stretch rules: a quality win may overshoot memory or time by about 10% if the row lists the overshoot and how it
  would be recovered; never drop a big win like Engram on SD for a small ms overshoot.
- Before an arm is adopted: a streaming ROM of that exact shape, a frozen simulator prediction, and a strict console PASS.

Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11
Updated by tensor64-knowledge · local DS4 High (OpenCode) · session ses_d46fefaf0ffeFgmUxmUWrUdkJL · R0438
