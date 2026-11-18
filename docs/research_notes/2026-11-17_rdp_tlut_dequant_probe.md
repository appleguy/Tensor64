# RDP TLUT dequant probe (b-5fbif.4) - draft, silicon pending

Status: ROM built (benchmarks/n64/rdp_tlut_dequant_probe). The Ares functional run is inconclusive: every mode read back all-zero output (out0=00000000), with cache writeback/invalidate already in place.
- Either Ares (Metal) does not write RDP output to CPU-visible RDRAM, or the ROM has a bug. The console run decides which.
- Raw logs: /Volumes/NVM/Tensor64-Private/results/rdp_tlut_dequant_probe/ares_20261118T011915Z.log
- Ares RDP timings (copy ci4 191 Mtexel/s, ci8 112; 1-cycle ci4 125, ci8 103; combiner 74) are not physical; do not use them.

## What the ROM measures
- 256x64 CI8 and CI4 codes go through an arbitrary 256-entry RGBA16 TLUT into an RGBA16 surface in RDRAM.
- Modes: copy and 1-cycle (combiner TEX, no dither). Plus a speculative combiner TEX0*PRIM(0x80) row as an 8-bit multiply.
- Timing is a slope over 1 vs 5 blits. Exactness is out == pal[code], or the combiner oracle for the multiply row.

## RDRAM cost against RSP unpack (analytic, independent of the run)
- RDP path, per weight: read the code (CI4 0.5 B, CI8 1 B), write 2 B, then the RSP DMAs the 2 B back in. Total 4.5 B (CI4) or 5 B (CI8).
- RSP LPV/luv unpack reads 0.5 B (W4) or 1 B (W8) once. The RDP path therefore costs 5-9x more RDRAM traffic.
- RSP side (slice 1, Ares): the w16 kernel (1.43 cyc/8 MACs) is only 9% cheaper than w4_xd (1.57). Offloading the unpack to the RDP saves under 10% of RSP time while multiplying RDRAM traffic.
- Falcon is PI-bound (2629 ms PI vs 834 ms RSP per token), so neither saving shows at token level.
- Non-uniform codebooks through the palette are the remaining argument. Slice 1 shows companded 4-bit is already free under PI on the RSP.
- Verdict pending silicon MB/s: not worth it for streamed weights. Possible for RDRAM-resident weights only if the RDP sustains well over 120.7 Mtexel/s (the RSP unpack rate at 0.518 cyc/MAC).

## Left undone
- Silicon MB/s and exactness (console).
- Contention with PI DMA, and TMEM staging.
- SCO-191 pairing ingestion into Tick and the wedge fix: the capture and ROM were not located in this pass.
