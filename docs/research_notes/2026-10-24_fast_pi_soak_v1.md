# Fast PI (5,4,15,0) soak: 1 GiB byte-exact, two sessions (2026-10-24 ~2:3x AM PDT)

**Evidence class:** MEASURED-PHYS (physical N64 + Expansion Pak + SC64A9NQ69, `sc64_session`, console parked after each run). Owner priority (A44): make 19.46 MB/s a reliable production setting.
Probe: `benchmarks/n64/pi_timing_sweep_probe` set E (new): control, then 16 x (candidate (5,4,15,0), control); each config 512 raw 64 KiB cart->RDRAM DMAs (32 MiB) of the same 4 MiB PRNG payload, IRQs off, word compare. ROM build id `pi-timing-sweep-soak-v1`. Verifier and runner learned set E.
Captures (private): `/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/` `20261024T093158Z_E` (verifier FAIL only for a missing META line: the USB listener attached after the first ROM line; all 33 result lines and DONE pass=1 are intact) and `20261024T093559Z_E` (PASS, warm console).

## Result
| session | candidate bytes | MB/s candidate | MB/s control | bad words | timeouts | ticks_max candidate |
|---|---|---|---|---|---|---|
| 1 (first of the day) | 512 MiB | 19.457 | 14.813 | 0 | 0 | 157942 |
| 2 (warm) | 512 MiB | 19.457 | 14.813 | 0 | 0 | 157943 |

Both sessions: all 33 configs readback_ok, 0 bad words and 0 timeouts at the candidate and at every interleaved control. Together with the 128 MiB of 2026-10-22: 1.125 GiB at (5,4,15,0), 0 errors. Rule of three on the 1 GiB of this note alone: error rate below 1.1e-8 per 32-bit word (95%); the 10-22 bound was 9e-8. DMA time is flat (max-min 140 ticks over 8192 DMAs per session), so no sporadic stalls.

## Not covered (the production claim needs these)
1. One payload offset, one 64 KiB DMA size, console temperature unknown (no sensor; the two sessions differ only by warm-up).
2. No power-cycle (cold start) run; no multi-hour soak.
3. PI DMA alone: no RSP/CPU RDRAM traffic during the stream here. (Production evidence is the x5v6 fast ROM runs of 10-22/10-24, strict-verifier bit-exact, which do stream under load.)
4. PI writes at the new timing untested (x5v6 restores (5,5,15,1) before USB/SD traffic).

Next steps and the headroom question (PGS/LAT variants, other DMA sizes and cart offsets, SC64 firmware/FIFO side) are tracked in cursor row A44.

## Part 2: DMA sizes, cart alignments, 24 MiB cart span, RDRAM load (2026-10-24 ~2:4x AM PDT, MEASURED-PHYS)
New probe `benchmarks/n64/pi_dom1_soak_probe` (ROM set S, build id `pi-dom1-soak-v1`; verifier `experiments/t64_quality/verify_pi_dom1_soak.py`; runner `scripts/run_pi_timing_sweep_physical.py --probe soak`). A 24 MiB PRNG payload in cart SDRAM (cart base 0x1002E680 in S1, 0x1002E8B0 in S2); each config moves 32 MiB walking the whole payload (wraps once), every DMA word-compared (byte-compared when the cart start is not word-aligned); each candidate config is followed by a control at the same size/alignment/load. Captures: `20261024T094233Z_S` (S1, 21 configs; the verifier's first FAIL was my expected-list bug: duplicate first variant; data untouched, re-verified PASS in `verify_summary_reverified.json`) and `20261024T094731Z_S` (S2, 29 configs, PASS). Full 50-row table: `captures/SOAK_TABLE_20261024.md`. The console was held by another lane's reservation for about a minute first; I waited on the lock.

| variable | candidate (5,4,15,0) MB/s | control MB/s | bad words (cand / ctl) |
|---|---|---|---|
| DMA 256 KiB, +0 | 19.466 | 14.820 | 0 / 0 |
| DMA 64 KiB, +0 (5 runs) | 19.459 to 19.462 | 14.814 to 14.815 | 0 / 0 |
| DMA 16 KiB, +0 / +2 | 19.433 to 19.444 | 14.795 to 14.799 | 0 / 0 |
| DMA 4 KiB, +0 / +6 | 19.297 to 19.336 | 14.735 to 14.747 | 0 / 0 |
| 64 KiB, cart start +2 / +4 / +6 | 19.457 to 19.462 | 14.814 to 14.817 | 0 / 0 (byte-compared at +2, +6) |
| 64 KiB + CPU uncached RDRAM RMW during the DMA | 19.012 (-2.3%) | 14.579 (-1.6%) | 0 / 0 |
| 64 KiB + SP DMA RDRAM<->DMEM ping-pong (4 KiB) | 18.587 (-4.5%) | 14.274 (-3.7%) | 0 / 0 |
| 64 KiB + both | 18.656 (-4.1%) | 14.344 (-3.2%) | 0 / 0 |
| 16 KiB, +4, both | 18.596 | 14.308 | 0 / 0 |

Candidate bytes this round: 320 MiB (S1) + 448 MiB (S2) = 768 MiB, 0 bad words, 0 timeouts; with Part 1 (1 GiB) and 10-22 (128 MiB): 1.9 GiB at (5,4,15,0), 0 errors. Readings: (1) the 19.46 MB/s holds for 4 KiB to 256 KiB DMAs (4 KiB loses 0.7%: about 4 us fixed cost per DMA), at halfword-shifted cart starts, and across 24 MiB of cart SDRAM. (2) RDRAM traffic from the CPU or the SP DMA engine slows the PI DMA a few percent at both timings without errors: the extra PI time is about the same at candidate and control (hence a smaller relative hit for the control), a MEASURED-PHYS contention data point, not a Tick input (no contention term is added). (3) Still open: cold start (needs a physical power cycle), multi-hour soak, temperature, PI writes at the new timing.

## Part 3: run after the owner's console restart (2026-10-24 12:46-12:51 PM PDT, MEASURED-PHYS)
Owner message at about 12:4x PM: "I restarted the console earlier." Same ROM and runner as Part 2 (`pi_dom1_soak_probe_S.z64`, set S, build id `pi-dom1-soak-v1`, payload cart base 0x1002E8C0, 29 configs, 32 MiB each, `sc64_session`, console parked after). Capture `/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/20261024T194653Z_S`, verifier PASS, `PI_SWEEP_DONE pass=1 dom1_bad=0`.
Result: 14 candidate configs at (5,4,15,0) = 448 MiB and 15 controls, **0 bad words and 0 timeouts in all 29**. Candidate rates 18.589 (worst, RDRAM-load config) to 19.467 MB/s; 64 KiB, +0, no load = 19.462 MB/s, identical to Part 2 (19.459 to 19.462). So nothing in the rates or error counts differs from the warm sessions. Cumulative at the candidate: 1.9 GiB + 448 MiB = about 2.3 GiB, 0 errors.
**How cold is it? NOT established.** I do not know when the restart happened or how long after boot this run started. The only independent timestamp: the SC64 supervisor lock file was last touched 11:16 AM (the previous console session) when I looked at 12:46 PM, so this is the first console run since 11:16; if the restart came after 11:16 this was the first run after power-on, but an unknown number of minutes or hours after boot, which is also not a thermal cold start. Until the owner confirms the restart time, cold start stays **UNDECIDED-leaning-PASS** (no failure seen), not closed. The multi-hour soak, temperature and PI-write gaps are unchanged.

## Part 4: first run after a power cycle (2026-10-24 13:00-13:04 PDT, MEASURED-PHYS) - cold-start result
Owner answered the selector "When did you restart the N64 console?" with "I just restarted again for you", so the 1:00 PM run is the first console run after that power cycle and nothing else touched the console in between (my own lock check at 12:46 showed no reservation; no other session was launched by me). Same ROM/runner as Parts 2-3, capture `/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/20261024T200031Z_S`, verifier PASS, `PI_SWEEP_DONE pass=1 dom1_bad=0`.
Result: 14 candidate configs at (5,4,15,0) (448 MiB) and 15 controls, **0 bad words, 0 timeouts**; candidate 18.545 (RDRAM-load config) to 19.471 MB/s, 64 KiB +0 no load 19.461-19.462 MB/s: indistinguishable from the warm sessions. Cumulative at the candidate: about 2.7 GiB, 0 errors. **Cold start (first run after power-on, minutes after boot): PASS for this cart and console.** Not covered: the first seconds of boot, a thermal cold soak (no sensor), multi-hour duration, PI writes, other units. Whether other lanes could have run in the gap between the power cycle and my command is not excluded beyond the lock file; the owner's words say the restart was for this run.
