# N64 limits a trained shape must meet

Hardware: NEC VR4300 CPU, RSP vector unit (INT4 GEMV kernels), 8 MiB RDRAM (Expansion Pak), SummerCart64 with 64 MiB SDRAM
streamed over the PI bus, SD card (512 MB budget) read through the cart. Decode is one token at a time, context 128, never
batched. Timing claims come from the console or the simulator, never from LLM estimates (owner 2026-10-21).

| Limit | Value | Label / source |
|---|---|---|
| CDB3 + real Engram, current PI timing | 950.99 ms/token (1.052 tok/s) | MEASURED-PHYS, `docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md` |
| Faster PI timing (PWD 4, RLS 0) | x1.314 PI throughput, byte-exact | MEASURED-PHYS, ledger PI sweep (dc2eb8a) |
| CDB3 + real Engram at fast PI | 835.4 ms/token (1.197 tok/s); SIM had 863.8 (MISS, being refit) | MEASURED-PHYS n=2 strict PASS, ledger 14:1x 10-22 (non-SD case rerun pending after a ROM fix) |
| PI register writes | only with the PI idle (DMA+IO busy clear), then read back: writes during a DMA are dropped | MEASURED-PHYS + ares n64/pi/io.cpp:89-90, ledger 14:1x 10-22 |
| Every matrix width | multiple of 64 (RSP tile + INT4 QAT tile) | F672 left a 32-column CPU tail: +180-188 ms/token, MEASURED-PHYS `2026-10-21_moe_stream_physical_results_v1.md` |
| Expert routing | chosen at least one load ahead (3-slot DMA ring): previous-token or pre-gated, never current-hidden-state | MEASURED-PHYS streaming ROM; principal notes 528b3e3 |
| Expert per group | tied across the 2 loops; a second choice = one more expert load (~33 ms PI at F640) | ANALYTIC |
| Router on the CPU | free when run in DMA fence waits: +0.108 ms/token vs dense | MEASURED-PHYS n=3, A2 P3p (ledger 11:0x 10-22) |
| Cart image (weights + experts) | <= 64 MiB - 128 KiB save area; A2 CDB3-MoE = 60,997,632 B | ANALYTIC capacity tool, ledger A2 addendum |
| RDRAM high-water | safety limit 7,597,480 B; stretch tier to 8,357,228 B allowed; A2 = 7,924,104 B | MEASURED-PHYS |
| Engram | 8 SD row reads/token, INT4; compute 6.67 ms hidden on PI-bound shapes; RDRAM +185 KB | MEASURED-PHYS SOL11 |
| SD vs weight DMA | an SD read during a weight DMA stretches it 93.35 -> 171.2 ms, so SD reads go in PI gaps | MEASURED-PHYS ledger 17:1x 10-21 |
| Vocabulary | 8K now; ~16K is about the plain-head ceiling; a 152K head ~640 ms + 39 MB | ANALYTIC |

## Consequences for training
- Active compute per token is about fixed at CDB3's; extra quality has to come from memory (more experts in SDRAM, bigger
  Engram tables on SD), better training (KD, optimizer, data) or better use of the same FLOPs.
- More unique layers beat more loops at equal unique parameters (results.md), and both cost console time.
- Owner stretch rules: a quality win may overshoot memory or time by about 10% if the row lists the overshoot and how it
  would be recovered; never drop a big win like Engram on SD for a small ms overshoot.
- Before an arm is adopted: a streaming ROM of that exact shape, a frozen simulator prediction, and a strict console PASS.
