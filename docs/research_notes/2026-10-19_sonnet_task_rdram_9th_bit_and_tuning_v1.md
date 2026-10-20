# Sonnet task: RDRAM research lanes - (A) the 9th bit, (B) getting the best performance out of RDRAM (2026-10-19 23:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Research + host-only analysis: no console, cart, USB, serial or SD;
never run `scripts/run_*` / `scripts/sc64_*` (a console session may be running). Owner words (verbatim, 2026-10-19 ~23:5x):
- (A) "there are 9 bits per address in the RDRAM and there does exist a way to extract the extra bit, I believe. It's slow, but how slow exactly? Could it still be useful?"
- (B) "Do we think we know how to get the best performance out of RDRAM? Physical geometry of the memories and access patterns, how the expansion pak behaves, tuning timing (possibly even differently for onboard vs expansion pak!)"
- Context: "Let's allow things that slightly violate memory — we may find other optimizations later or very slightly detune the model at the end. This is important." (RDRAM capacity is the binding limit for our models: safety limit 7,597,480 B of 8 MiB.)

Sources, in this order (primary first; record a locator for every fact: file + section/line, or URL): the local corpus
`/Volumes/NVM/n64-research` (read its `AGENTS.md`, `n64-reference/RESEARCH_MAP.md`, `skills/n64-corpus-navigation/SKILL.md`, then
`skills/n64-rdram-and-ri`, `n64-cache-and-dma-coherency`, `n64-rsp-and-sp-dma`, `n64-physical-measurement`, `tensor64-codesign`);
then the Tensor64 repo's own RDRAM/RI measurements (`grep -ril rdram docs/research_notes benchmarks/n64 | head`, the physical benchmark
ladder `docs/PHYSICAL_N64_BENCHMARK_LADDER.md`); then public primary sources (n64brew wiki RDRAM/RI/RDP pages, Rambus RDRAM datasheets,
libdragon / ares / parallel-rdp / cen64 source). Do not copy private/restricted files into the repo. Label every number
MEASURED-PHYS (with path) / EMULATOR / DATASHEET / ANALYTIC.

## (A) 9th bit
1. Which agents can read and write the 9th ("hidden") bit, and how: RDP (coverage / Z), RI/RDRAM modes, SP DMA, PI DMA, CPU, VI.
   Exactly which path lets software store arbitrary data there and read it back, with the bit layout per 16-bit / 32-bit unit.
2. Throughput: bytes of hidden-bit payload per second for write and for read-back on each viable path (DATASHEET / ANALYTIC from
   RDP fill/copy rates, with locators); what else it costs (RDP time, RDRAM bandwidth, conflicts with our RSP GEMV).
3. Usefulness for Tensor64: 8 MiB x 1/8 = 1 MiB of extra bits (~2M INT4 params or 8M 1-bit values). Rank concrete uses (e.g.
   a 1-bit sign / residual plane, cold Engram rows, KV cache bits, the head's low bits) by ms/token cost at our 667-1000 ms
   budget, and say which, if any, beats streaming the same bytes from SC64 SDRAM over PI at the measured 14.76 MB/s.
4. A probe-ROM plan to measure it on the console (what to time, frozen predictions), not built yet.

## (B) RDRAM performance
1. Physical geometry: devices on the mainboard vs the Expansion Pak (count, size, banks, page/row size), how addresses map to
   devices/banks/pages, page-hit vs page-miss vs device-switch latency, refresh cost (DATASHEET + any MEASURED-PHYS).
2. Timing knobs: RI registers and per-device RDRAM registers (delay, mode, refresh, current control); whether each device can be
   tuned separately (onboard vs Expansion Pak), what libdragon / IPL3 set by default, what is known about safe tighter values and
   the failure modes. What can be read back to verify.
3. Access patterns: what our kernels do today (RSP GEMV weight streaming via SP DMA, KV cache, PI DMA into RDRAM, CPU cache
   lines) and which layout changes (bank interleave, page-aligned weight rows, placing hot buffers on a particular device) should
   help, with ANALYTIC estimates in ms/token on the SOL5 token (~432 ms; RSP GEMV ~215 ms of it).
4. A ranked probe plan (smallest console experiments first) with frozen predictions; what our existing measurements already answer.

## Deliver
One note `docs/research_notes/2026-10-19_rdram_9th_bit_and_tuning_research_v1.md` (sections A and B, each ending in a short
"answer to the owner" paragraph and a ranked next-step list), committed with `git commit -m ... -- <that path>` (shared checkout;
commit only your file). Report back in one message: commit sha, the two owner answers in 3 lines each, the top 3 probes.
