# Recombine probes: where the 515 ms actually goes

Date: 2026-12-08 (PST). Author: DS4 (Pebble lane). Evidence class: EMULATOR
(ares, same ROM recipe as production `s3y10-d3-sr`; relative recombine/scan
timings, ids gate exact on the NOSCALE/FASTSCALE builds).

## Why

The production token is 924.6 ms with PI busy 840.7 ms (18.34 MB of stream).
CPU recombine is 515.8 ms of it, and the recomb-skip twin (`010971a2`,
882.4 ms) proved that removing **all** of it only buys 42 ms. So the whole
recombine budget is 42 ms of wall time; these probes ask whether any of it
is reachable.

The NOSCALE probe (scale replaced by 1.0f: drops the per-row FP16 load,
byte swap, conversion and one multiply) cut ares recombine 602.6 → 374.9 ms
(-228 ms). That put a ceiling on the prize, so two cheaper/cleaner versions
of the same idea were measured.

## Results (ares, 160 tokens, same pack and flags)

| build | recomb ms | total ms | ids |
|---|---|---|---|
| production twin (`s3y10-d3-sr-emu`) | 602.6 | 981.9 | 160/160 |
| NOSCALE (timing only, wrong numerics) | 374.9 | 936.7 | – |
| FASTSCALE (`PEBBLE_RECOMB_FASTSCALE=1`) | 592.3 | 980.7 | 160/160 |
| FIXED (`PEBBLE_RECOMB_FIXED=1`) | 722.0 | 1031.5 | **0/160** |

- **FASTSCALE** replaces the branchy `pb_half_from_be` (subnormal loop,
  exp 0/31 branches) with the branchless normal-half form. Every real row
  scale in the current pack is exp 14..25 (checked over all 396,000 scale
  words with the correct `data_off + scale_off` addressing), so it is
  bit-identical; ids confirm 160/160. It buys ~10 ms of ares recombine, i.e.
  nothing once the ring absorbs it. The conversion branches were never the
  cost.
- **FIXED** converts each FP16 scale to exact Q28 with integer shifts,
  accumulates `I_ * q28` in int64 across the tensor's groups and multiplies
  by `c * 2^-28` once per row at the end. On the o64 ABI this compiles to
  `dmult`/`daddu`; measured, it is **119 ms slower** than the float path
  (R4300 64-bit multiply latency), and its numerics diverge from token 0
  (0/160), so it is recorded as a dead end rather than debugged.
- The 228 ms NOSCALE removes is a load+convert+multiply *dependency chain*
  inside a loop the RSP stream already hides. Neither replacing the chain
  with integer shifts nor shortening it helps the wall clock.

## Consequence

Recombine micro-optimisation is closed. The next real lever is fewer stream
bytes per token: 5-bit records would be ~-3.0 MB (-17%, ~-135 ms at
44 us/KB), but the six-bit record layout is hard-coded in the RSP tile
overlay (`pb3_wide_kernel.inc` fuses the dots), in the CPU recombine macros
and in the exact-fit tail, so it is a builder + both-kernels change, not a
flag. The alternative is freeing RDRAM for weight residency: the mamba
state is 3.74 MB (int32 Q15), and moving it to int16 frees 1.87 MB
(~-82 ms) but needs the RSP scan kernel's state layout (planar lo16/hi16,
512 B per row) rebuilt, with the fixture tests as the gate.

Knobs are committed default-off: `PEBBLE_RECOMB_NOSCALE`,
`PEBBLE_RECOMB_FASTSCALE`, `PEBBLE_RECOMB_FIXED`.
