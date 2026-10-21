# SOL10 v2: cut the SD-read stall in the PI-bound token schedule, with frozen predictions
power: High

From t64-codesign (Tensor64 co-design lead). Replaces `sol10_memory_schedule_brief_v1.md` (never dispatched; its targets are
stale). You read the repo; you do not write to it or touch the console. I build, run and score what you deliver.

## Facts (MEASURED-PHYS today unless marked; GitHub appleguy/Tensor64, main)
- ROM `benchmarks/n64/heldout_x5_v6/` runs the candidate decoder shapes G groups x 2 layers x R loops at FFN 1344, weights
  streamed per token from cart SDRAM over PI into a 3-slot RDRAM ring (`x5v6_ring_sched.h`, `x5v6_main.c`; layer record
  1,378,688 B, build receipt `docs/research_notes/2026-10-21_heldout_x5_v6_build_receipt_v1.md` line 70).
- Results `docs/research_notes/2026-10-21_x5v6_physical_results_v1.md`: steady wall ms/token without / with the SD Engram read:
  g3l2 (COMBO_C4) 560.2 / 579.0; g4l2 (CDB1) 746.9 / 765.2; g5l2 952.4 with. g3l2/g4l2/g5l2 sit on the PI floor
  (2G x 93.35 ms per layer load = 14.77 MB/s); g3l3 is compute-bound.
- The SD Engram read (`sd8_hold`, 8 random 512 B reads, job median ~6.75 ms, v5 note `2026-10-20_x5v5_physical_results_v1.md`)
  plus the CPU Engram stand-in (2.89 ms) adds 18.3-19.2 ms/token on the PI-bound shapes. Steady state today: the job runs at the
  layer-pass-1 deadline after the in-flight load (deadline_hits 0 1 1 1).
- SD reads and PI DMA serialize on the cartridge bus, 0% overlap (`docs/research_notes/2026-10-17_sd_measured_v1.md` lines 26, 79).
  So on a PI-bound shape the SD job's bus time is a floor: ~560.2 + 6.75 = ~567 ms (g3l2), ~753.6 (g4l2) (ANALYTIC). Today's gap to
  that floor is ~11.5 ms/token.
- Compute per layer pass ~39 ms; at R = 2 a layer's 2 passes (78 ms) leave ~15 ms of compute slack under its 93.35 ms load.
- The Engram rows for token t+1 depend on the token sampled at the end of token t (hashes of the last 2 and 3 tokens;
  `experiments/t64_quality/engram_v2.py` lines 155-178); which layer consumes them is in the same file / model config.

## Deliver (under your task directory)
1. A per-token bus/engine timeline for g3l2 and g4l2 that places the 8 SD reads (split, batched, between which loads), the Engram
   compute (under the stream), and the ring slot waits, and shows why it reaches (or cannot reach) the floor above. Cite file:line
   for every schedule site you change.
2. A patch against `benchmarks/n64/heldout_x5_v6/` adding one new case (e.g. `p5_sd8_sched_steady`) next to the existing ones,
   with the strict verifier's checks unchanged (oracle token ids, logits CRC, Engram oracle CRC, trace invariants) and any new
   trace events documented. Host tests that pass on your side (`test_x5v6_sched.c` style) for the new slot/issue rules.
3. FROZEN predictions, each a point + 80% interval, for the new case on g3l2 and g4l2: wall period ms/token (TOKEN_BEG to next
   TOKEN_BEG, mean of periods 1-2, median of 3 sessions, as the results note defines), SD job ms, deadline_hits per timed token,
   fence wait ms/token; and the probability that both builds strict-PASS in all 3 sessions. I score a hit as the median inside
   your interval.
4. The two riskiest assumptions and the cheapest console probe that would falsify each.
5. Short, ANALYTIC only, no code: since PI and not the RSP sets the token time, which weight format would cut PI bytes per layer by
   >= 25% while its RSP unpack cost fits the ~15 ms/layer slack (state the MMAC/s you assume and its source; the measured INT4
   GEMV is 129.4 MMAC/s, `docs/research_notes/2026-10-19_probe_rom1a_physical_results_v1.md`).

Stop and report (do not guess) if a source contradicts this brief.
