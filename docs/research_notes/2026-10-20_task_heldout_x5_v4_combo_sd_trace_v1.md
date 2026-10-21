# Task: held-out X5 v4 ROMs - G2 combo schedule (P5 ring + 8 SD reads/token, FFN 1024 and 1344) with event traces (2026-10-20 20:4x PDT)

From `t64-codesign`. Build and host tests only: no console, cart, USB, serial or SD access; do not run `scripts/run_*` or
`scripts/sc64_*` (I run the console under the SC64 lock after freezing predictions). Do not touch
`codesign/tools/capacity_candidates_v1.py`.

## Why
The G2 training wave (t64-lead wave40) trains C3' = 3 groups x 2 layers x 2 loops (ring-streamed core) + Engram 12x on SD, at
FFN 1024 (main candidate, SIM v2.3 568.2 ms/token) and FFN 1344 (SIM 672.2 ms). Owner 20:3x: "We have to get the overlap and
buffer schedule flawless." These ROMs measure the real schedule of that decoder, including where the 8 Engram SD reads go
when the PI is near-saturated by ring streaming, and record a full event timeline for a schedule simulator.

## Facts that set the design (MEASURED-PHYS unless marked)
- W7 ROM B v3 (`benchmarks/n64/w7_overlap_v1/w7b_main.c`, fix `1537efd`; results `docs/research_notes/2026-10-20_w7_overlap_results_v1.md`):
  `x5g3_ring_cr` 492.76 ms/token, `p5_ring_irq` (next PI DMA issued from the PI-completion interrupt) 469.97, 24/24 strict PASS.
- One layer = one PI DMA (~1.13 MB at FFN 1024, ~76 ms at 14.76 MB/s).
- SD: 512 B random read 0.889 ms p50 (cart_card_rd_dram); an SD read issued during a PI DMA waits for it (they serialize).
  ROM A (`benchmarks/n64/heldout_rom_a_x6_sd_v1/`, `scripts/build_heldout_rom_a_x6_sd_v1.py`) timed LBA gen + read + bitwise CRC
  together (+0.34 ms/read of CRC): this time, time the read alone; checksum outside the timed window.
- Engram is injected after executed step 0 (`experiments/t64_quality/t64cs_hybrid.py` `engram_after_step`): the 8 rows must be
  in RDRAM before layer-pass 1 of the token. Lookup keys depend only on token ids (known at token start, after argmax).
- `benchmarks/n64/sc64_sd_engram.h` documents an asynchronous SD-to-cart-SDRAM prefetch (`sc64_sd_engram_prefetch`,
  `poll_ready`, `dma_to_rdram`). Whether the SC64 overlaps that SD->SDRAM work with PI DMAs from SDRAM is UNKNOWN (the measured
  serialization was for an SD read issued during a DMA).

## Build
Start from the W7 ROM B v3 path (`scripts/build_w7_overlap_v1.py` CASES_B, `w7b_main.c`, `w7_chain.h`, `w7_ring_sched.h`,
`scripts/run_w7_overlap_v1_physical.py`, `experiments/t64_quality/verify_w7_overlap_v1.py`, tests). Copy to v4 names
(`benchmarks/n64/heldout_x5_v4/`, `scripts/build_heldout_x5_v4.py`, `scripts/run_heldout_x5_v4_physical.py`,
`experiments/t64_quality/verify_heldout_x5_v4.py`, `test_heldout_x5_v4.py`); leave v1-v3 and W7 files unchanged. Make FFN
width a builder parameter (MAT_SHAPE wg/wu (F,512), wd (512,F)); oracle per width. Two ROMs:

ROM F1024 cases: `ring_cr` (polled ring control), `p5`, `p5_sd8_tokstart`, `p5_sd8_deferred`, `p5_sd8_async`, `p5_notrace`.
ROM F1344 cases: `p5`, `p5_sd8_tokstart`, `p5_sd8_deferred`, `p5_sd8_async`.

SD policies (8 reads per decoded token AND per prefill step, LBAs from `sc64_sd_engram_calc_lba(prev, curr)` on the real token
ids, 4 orders/heads as the Engram spec implies; read the same LBAs ROM A could verify, or document how sector contents are known):
1. `sd8_tokstart`: at token start, stop the chain from issuing (flag checked by ISR and poll under the same guard pattern as
   the v3 fix), wait for any in-flight DMA (time it: `sd_pi_wait`), do the 8 reads (`sd_read`), resume and kick the chain.
2. `sd8_deferred`: at token start mark the SD job pending; the ISR does not issue while it is pending; the CPU runs the 8 reads
   at the first poll/fence point with no DMA in flight, then resumes the chain; deadline = start of layer-pass 1 (force-wait
   as in 1 if not done; count deadline hits).
3. `sd8_async`: at token start issue the 8 sector reads SD -> cart SDRAM staging asynchronously (no chain stop); before
   layer-pass 1 wait ready, then move the 4 KiB staged block to RDRAM as one PI job ordered with the ring loads (no two PI DMAs
   in flight). If the async API is actually blocking or unsupported on SC64 v2 firmware, say so with evidence and build the
   case as a documented stub that fails loudly.
Engram stand-in compute after layer-pass 0 in every sd case: CPU dequantize 8 rows (64 INT4 + scale each, layout per Engram
v2) into a 512-element scratch vector, then one 512x512 INT4 GEMV on the RSP into scratch (real cost, output does NOT feed the
model, so logits stay bit-exact). Report a CRC of the scratch result after the timed token; the host oracle computes the same
value from the known sector contents. Bit-exact per decoded token as in v3 (token id + full-logit CRC), all cases.

## Event trace (the main new deliverable)
In the timed decoded token, record events into a preallocated RDRAM buffer (no printing inside the window): tick (CP0 Count),
event type, arg (layer/slot/stage/command id). Types: PI DMA issue (poll or ISR) / complete; ISR enter/exit; SD read start/end
per sector; async SD issue/ready; RSP command submit and CPU wait-for-RSP start/end; SOL5 stage begin/end; fence wait
begin/end; cache-op begin/end; slot state change; layer-pass begin/end. Dump after t1 (SRAM telemetry or USB, whichever the v3
runner saves reliably). The verifier converts it to Chrome Trace Event Format JSON (`traceEvents`, ph X/i, one tid per engine:
CPU, ISR, RSP, PI, SD; opens in Perfetto UI) plus a CSV, and checks invariants: max one PI DMA in flight; no SD read during a
PI DMA; no slot overwritten before its last pass (and no read of a slot before its fence); Engram rows ready before layer-pass
1; per-engine busy time and idle gaps summed. `p5_notrace` measures the tracing overhead (target < 0.5 ms/token; report).

## Guards
RDRAM high-water per case reported; FFN 1024 cases < 7,597,480 B; FFN 1344 cases allowed up to the owner's stretch tier
8,357,228 B (fail above). `scripts/check_icache_alias.py --pair attention:lrintf` passes; `scripts/audit_icache_hotset.py` output in
the manifest. `t64_crash_recovery_install()` first; staged sc64aux/telemetry/crash files are the live versions (check the staged
copies in the build dir). Session wall time estimate per ROM < 900 s (else split the case list and say so).

## Deliverables
Sources + builder + runner + verifier + tests (host ring/chain tests from v3 kept and extended: random ISR interleavings that
include the SD-pending flag, inside single `if` statements as in the v3 regression test). Builds in
`/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/build_r1/{f1024,f1344}`. Receipt
`docs/research_notes/2026-10-20_heldout_x5_v4_build_receipt_v1.md`: commits, ROM sha256 (zhash), layer bytes, slot layout,
RDRAM per case, alias check, test output, trace schema, exact HIL commands
(`--output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures/<session>`), and anything you could not do.
Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
`git commit -m "..." -- <paths>`, never `git add -A`; commit sources before building; push to main.
