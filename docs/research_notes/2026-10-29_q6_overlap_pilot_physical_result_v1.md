# Q6 integrated overlap pilot: first physical result (SCO-168 ROM, SCO-212 runner, SCO-80)

**PHYS diagnostic captured on the console, verified HOST-side; UNCLEAN; no independent review.** Run by the Tensor64 Lead on 2026-10-29 under the shared SC64 lock. `physical_acceptance=false` in the verifier output by design. No speed, quality, model-fit or clean-data claim.

## Two boots, one rejected, one accepted

| Boot | ROM SHA-256 (readback = ROM) | Guest result | Strict verifier | Status |
|---|---|---|---|---|
| 1, 16:55:25Z | `d82e45743fe1cf49a2ae935be8d7a022847448a8afa09dac8c6ff3200c7d7ec8` | `DONE ok=1 cases=672 saved=1` | **REJECTED** by policy v1: `chip0.ref_row bits=0x38000000` (and the idle-engine gate would also have rejected DP status `0xA8`) | Failed evidence. Analysis of it is exploratory only. Capture SHA `7e884994b49ac0b0cce82771937c07cc561f45e3745c34bd84d1e33e0f18070e`, session `bb0c4b76-51bf-49c1-b092-55a18f6d8793`. |
| 2, 17:07:51Z | `ec43f5beda86e201e427eefbc410ba5bb76d637b3f4e991dc9da13f704034f08` | `DONE ok=1 cases=672 saved=1`, token 2 | **passed** under policy v2 (committed `b73d7d3e` and `4c4321ca` before the boot); re-run offline by hand: output byte-identical (`8c4f2136...`) | HOST-verified PHYS diagnostic. Capture SHA `f71ddf257aaf3db8231183e8c55c84e23600f81791415f3b5885fe17c9b409b9`, session in `run.json`. |

Both boots: shared lock, ROM readback matched, capture equals ROM payload, readback outside the reserved interval equals the original ROM, park ROM `019da4e5` read back after teardown. Both ran in the documented offline preflight mode (the sandbox cannot list origin branches; `main` is the only local branch). A read-only `diagnose` after boot 2 (17:12Z) shows USB and AUX alive. Private folders: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-integrated-SCO-168/<session>/` (boot 1 `1a4305cc-eb4e-4bfb-9dfa-cb6984628ed7`, boot 2 `10f01d4a-fe8d-45f2-ae87-4f2ffc5b0ac2`), analysis copies in the sibling `analysis-<session>` folders.

**The emulator check did not complete.** SCO-212's Ares attempt wrote a completion mailbox but never printed `T64QI,DONE`, so the program had no completed functional check before it ran on the console. The console runs are the first completed runs.

## Why boot 1 was rejected (a Lead error)

Policy v1 masked four bits seen in SCO-164 and compared `REF_ROW`. The SCO-164 decision was to ignore the whole MODE current-control field of every chip, and the accepted masked boundary matrix (commit `2ab63b0d`) also skipped `REF_ROW` ("exclude moving REF_ROW" in `rdram_geometry_probe/main.c`). I narrowed the rule in the SCO-212 brief. Boot 1 then showed `REF_ROW` of all four chips moving and the Expansion Pak chips' current-control bits (value `0x4040`) flipping, plus the DP status gate failing on the normal idle value. Amendment 1 (policy v2) restores the existing whitelist; it was registered after boot 1 and before boot 2, and boot 1 is not re-judged.

State activity in boot 2 (masked or recorded, never silently ignored): RI_REFRESH bit 16 changed; no current-control bit changed; `REF_ROW` boot `0x20000300`, end `0x38080300` on all four chips (boot 1: `0x48000100`/`0x48080100` to `0x70000100`). Why `REF_ROW` ends equal on all chips and differs between boots is unexplained here.

## Result (boot 2, verified; median raw Count ticks of the whole 16-block cell; nominal 46.875 MHz, not calibrated)

`ideal` is the preregistered full-overlap prediction P + R + 15 max(P, R), with P and R the one-block PI-only and SP/RSP-only medians for the same M and command.

| Path | M | serial | PI only | RSP only | concurrent | ideal | concurrent vs ideal | concurrent / max(PI, RSP) |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 1,366,864 | 1,171,506 | 196,232 | 1,194,081 | 1,186,122 | +0.67% | 1.019 |
| A | 2 | 1,505,608 | 1,171,496 | 335,004 | 1,198,335 | 1,194,208 | +0.35% | 1.023 |
| A | 4 | 1,781,404 | 1,171,543 | 610,602 | 1,217,746 | 1,212,088 | +0.47% | 1.039 |
| A | 8 | 2,332,592 | 1,171,529 | 1,161,939 | 1,254,109 | 1,246,454 | +0.61% | 1.070 |
| S | 1 | 1,366,780 | 1,171,544 | 195,962 | 1,192,582 | 1,185,572 | +0.59% | 1.018 |
| S | 2 | 1,530,152 | 1,171,540 | 359,678 | 1,203,216 | 1,195,690 | +0.63% | 1.027 |
| S | 4 | 1,856,254 | 1,171,554 | 685,564 | 1,224,120 | 1,216,920 | +0.59% | 1.045 |
| S | 8 | 2,506,674 | 1,171,560 | 1,336,068 | 1,416,380 | 1,412,350 | +0.29% | 1.060 |

- At q=16, serial equals PI-only plus RSP-only within 0.07% in every cell (within 1.5% at q=1, where fixed setup costs matter), and concurrent is 0.3% to 0.7% above the preregistered ideal. In this schedule 81% to 93% of the RSP time is hidden behind the cartridge transfer.
- One block of PI takes about 73,300 ticks (8 KiB; about 5.2 MB/s if the clock is nominal) at the default cartridge timing, so PI is the larger term up to M=4 (A path) and RSP is the larger term at M=8 on the S path. The fast PI setting was not used; anything about it is an extrapolation.
- Sharing RDRAM costs the RSP a little: the concurrent cell is 1,200 to 5,000 ticks per block above max(PI, RSP), growing with M.
- With one block (q=1) there is nothing to overlap and concurrent equals serial, as it must (A M=1: 0.9993; A M=2: 1.0001; A M=4: 1.0001; A M=8: 0.9843; S M=1: 1.0000; S M=2: 1.0002; S M=4: 1.0000; S M=8: 1.0148).
- Boot 1 (exploratory, gates disabled in a scratch copy) reproduces every median of boot 2 to within 0.137%.
- Correctness: every block output matches the int64 oracle hashes in the verifier (the verifier would reject otherwise); the N control matches the canonical zero digest.

## What this does not show

One console, two boots of one design, eight repetitions per cell, resident scales and a known next block (no expert routing, no metadata streaming), the default PI timing only, no CPU stress panel, no separate PI/SP interference fit, uncalibrated Count clock, no tokens per second, no trained model. The preregistration states a confirmatory design (at least 20 new outer blocks) that has not been run. This is a pilot: it supports using the two-buffer prefetch schedule as the working assumption and testing it at the fast PI setting and under the real routing pattern. It does not support a speed or fit claim.
