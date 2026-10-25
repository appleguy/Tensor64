# Fast-PI per-pack weight check: physical console result v1 (t64-codesign, 2026-10-24 ~8:45 PM PDT)

Follows `2026-10-24_fast_pi_per_pack_check_design_v1.md` (prices and predictions, commit cf2785ed) and the Ares run (031a27a2). One HIL-locked console session, SC64 console `SC64A9NQ69`, probe ROM `benchmarks/n64/weight_check_probe` (SHA256 04c4658eb6656e6e2783d908e97bb4a3805dc93b8025d22f29b43626ffb2532c, rebuilt in the leased worktree to the identical digest), run 20:41 PDT from a clean leased worktree (guard ok, no lock holder, no reservations before the run, console parked on teardown). Warm session only; no cold-start repeat (owner decision 10-24). Label: PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED. Raw: `/Volumes/NVM/Tensor64-Private/working/weight_check_probe/run_20261024_2041/` (`console.log` sha256 8b637ff9...2f8, `console.analysis.json` sha256 43023cc1...3863; Private, never staged).

## Result in four lines
1. The protocol works on the real PI bus: all 12 (check kind x phase) cells equal the pre-registered predictions, 77 PACK lines, 0 DMA timeouts, DOM1 readback correct at all 55 timing switches (26 to fast, counted per phase; 12 slow at phase end; 17 slow for the re-reads, covered by `dom1_bad=0`), ROM `DONE ok=1 dom1_bad=0`. Every first read ran at (5,4,15,0) and every re-read at (5,5,15,1), read back from the PI registers at DMA issue.
2. A clean fast stream shows no false positive: 60 pack reads at fast timing (78.9 MiB), 0 natural mismatching words (ground truth = regenerated stream); an injected bad word is detected, re-read at slow timing and recovered (R phase: 2 of 2 per kind); the unrecoverable case stops after 5 packs with the failure reported and slow timing restored; the 16-bit lane sum misses the swap of two words 16 B apart (2 residual words) exactly as predicted, crc32 and Fletcher-64 catch it.
3. The CPU prices are now physical: Fletcher-64 40.73 ms/pack (HEUR 43.2, -5.7%), slice-by-4 CRC32 178.4 ms/pack (HEUR 143.4, +24%, ABOVE the stated 37-153 ms range, so the HEUR missed), CPU lane sum 108.3 ms/pack. At 10 packs/token even the cheapest is 407 ms/token (48.8% of the 835.5 ms PHYS wall), the CRC 1,784 ms/token: CPU full-pack checks stay rejected, now on PHYS numbers.
4. The recommendation is unchanged: the RSP lane-sum signature inside the GEMV (+64 clk/tile SIM-PIPE, 27.2 ms/token) plus the CPU Fletcher-64 on the 18,816 B of scales/norms (PHYS-scaled 5.56 ms/token, HEUR 5.9) = 33.3 ms/token (was 33.7). The RSP kernel signature has still not been built or measured.

## PHYS vs the design note (G5L2 unless stated; ms)
| Quantity | Design note | PHYS (median, n) | Spread | Reading |
|---|---|---|---|---|
| Fast DMA per pack in the probe (includes 2 hit-invalidates of 1.38 MB) | 70.85 (PHYS 19.46 MB/s) | 85.524 (n=60) | 85.516-85.525 | +14.68 over the bus-only time |
| Slow DMA per pack in the probe (same) | 93.06 (PHYS 14.815 MB/s) | 107.674 (n=17) | 107.671-107.680 | +14.61 |
| Slow minus fast | 22.21 | 22.150 | | matches within 0.3%: the extra is a timing-independent ~14.6 ms common cost, inferred to be the two full-buffer invalidates (86,168 lines each, about 85 ns per line pair); not measured separately |
| Fletcher-64 on the pack (CPU) | about 43.2 (range 37-153) | 40.735 (n=26) | 40.734-40.755 | -5.7%; memory-bound: only 3.9 ms above the 36.8 ms read floor |
| CRC32 slice-by-4 (CPU) | about 143.4 (range 37-153) | 178.372 (n=26) | 178.29-178.43 | +24%, outside the range (HEUR bubbles and table conflicts underestimated) |
| 8-lane 16-bit sum on the CPU | not priced in this form | 108.330 (n=25) | 108.327-108.340 | for reference only; the production form runs on the RSP |
| CPU Fletcher-64 on scales + norms (18,816 B) | 5.9 ms/token | 0.556 ms/pack = 5.56 ms/token | scaled by bytes from the row above | PHYS-scaled, not measured at that size |
| Slow re-read of one pack, bus only | 93.1 | 107.674 - 14.6 = 93.06 | | inferred, consistent with the soak PHYS rate |
| Recovery event incl. waiting for the in-flight chained next DMA | worst case 164 | not measured | | the probe has no chain; per-event probe cost fl64 148.4, lane sum 216.0, crc32 286.0 (slow DMA with invalidates + check) |

Ares (EMULATOR, not physical) over-stated the CPU rows: verify 202.3 / 47.8 / 136.8 ms and DMA 80 ms against PHYS 178.4 / 40.7 / 108.3 and 85.5 ms; use Ares for counts only.

## What this changes
- Production default for fast PI needs the RSP signature build before the check can ship; CPU-only checks are not an option at any strength above sampling, and sampling is not a check.
- Fast-PI evidence bound: 78.9 MiB more at (5,4,15,0) with 0 natural mismatches moves the 95% bound from 4.06e-9 to 3.95e-9 errors/word (2,894.9 MiB total, same warm session class); the expected re-read cost at the bound barely moves (2.3 ms/token).
- Next measurement that decides the build: the lane-sum `vaddc` variant of the GEMV kernel in the RSP stopwatch harness (SIM-PIPE +64 clk/tile, merged constants v25-v27) on Ares for bit-exactness and then the console for clk/tile.

## What this does not establish
Faults are injected through the uncached alias after a correct DMA: no real PI bit error was produced (0 in 2,894.9 MiB), so detection of real PI corruption patterns is by construction of the check, not observed. The lane sum here is computed on the CPU, not by the RSP. No chained-DMA recovery (in-flight next load), no overlap with RSP work, no cold start, no thermal soak. PHYS numbers are one warm session on one console.

## Update 2026-10-24 ~9:0x PM PDT: RSP lane-sum kernel measured
The lane-sum `vaddc` variant of the GEMV kernel was built, run on Ares (bit-exact, +63.89 clk/tile) and measured on the console: PHYS +64.06 +/- 0.04 clk/tile against the registered +64 (band 56..72), merged constants alone -0.02 clk/tile, output hashes unchanged, signature equals the Python lane sum on all 108 samples; kernel-body price 27.22 ms/token (was 27.20, total 33.3 unchanged). IMEM 3,664 -> 3,744 B of 4,096. Integration into the streaming loop (signature DMA out, reset, SP DMA contention, overlap) is still unmeasured. See `2026-10-24_rsp_lane_sum_kernel_physical_v1.md`.
