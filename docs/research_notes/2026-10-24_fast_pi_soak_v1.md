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
