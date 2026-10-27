# RSP INT4 multi-position probe: owner TV readout (10-27, 11:1x AM PDT)

Label: **PHYS screen summary, not analyzer-grade** (owner photo of the TV; no raw samples). Derived lines below are ANALYTIC arithmetic on the screen numbers, nothing else.

## What ran
ROM `rsp_multipos_i4_probe.z64` sha256 `0e7cae96bc1c4c0dc325c9ace02c4ac857f4cfe8fce50eac3ee919b9bf63ea3a` (build and procedure: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/screen-readout/BUILD.md`). One 32x64 INT4 tile (2,048 MACs per position), M = 1, 2, 4, 8 positions sharing one weight load, reuse=1, repeat 1024, N=8 (two ABBA samples in each of four fixtures). Timed interval = launch to wait (`rsp_run_async` to `rsp_wait`), so it includes launch and wait wall time; excludes microcode load, input DMA and output.
Photo (kept, private): `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/screen-readout/run/owner-photo/tv-readout-20261027.jpg`, sha256 `d76347317c157c20ed35eaaee00c9418488f488ad95d7f028eae820f7f1487fd`.

## Screen, transcribed (CP0 Count ticks per tile body)
| M | med | lo | hi | eq |
|---:|---:|---:|---:|:--:|
| 1 | 1157.57 | 1157.57 | 1157.57 | Y |
| 2 | 1820.57 | 1820.56 | 1820.62 | Y |
| 4 | 3146.59 | 3146.59 | 3146.62 | Y |
| 8 | 5798.64 | 5798.58 | 5798.65 | Y |

"CPU oracle + all serial comparisons: PASS". USB IF rst=0 ps=0 in=0 (SC64 USB not in reset, not power-save, no inbound data; says nothing about guest-to-host debug delivery).

## Derived (ANALYTIC)
- Exactly linear: cost(M) = 494.56 + 663.01 x M ticks. Marginal cost per added position is 663.00, 663.01, 663.01 for the steps 1 to 2, 2 to 4, 4 to 8. Run-to-run spread at M=8 is 0.07 ticks (0.001 percent).
- Fixed part 494.56 ticks per tile body (launch and wait, 42.7 percent of the single-position cost) is shared by all positions.
- Ticks per position: 1157.57, 910.28, 786.65, 724.83 for M = 1, 2, 4, 8, which is 21.4, 32.0 and 37.4 percent below one at a time. Ceiling 42.7 percent (663.01 ticks per position).
- Marginal rate 2,048 MACs x 46.875 MHz / 663.01 = 144.8 MMAC/s; effective at M=8 132.4; at M=1 82.9.

## Scoring and limits
- Not a registered-prediction run: no Tick forecast for this 32x64 tile was committed before it ran, so nothing is scored. The preregistration `docs/research_notes/tick_multi_position_preregister_v1.md` (commit b6e4367d) is for a 512x512 GEMV and its falsifier needs a production-shaped, null-command-controlled run; this probe is neither, so it neither confirms nor falsifies it. For orientation only: the marginal 144.8 MMAC/s sits at the bottom edge of that note's observed marginal band [144, 173], and that note's forecast for a full 512x512 layer at M=8 is about 17 percent less per position, far below the 37 percent seen here.
- Reason the tile saves more: its fixed launch and wait cost is large next to 2,048 MACs. In a big layer the same fixed cost is about 1 percent of the work (promoted 512x512 GEMV: 94,929 ticks with about 0.9 to 1.0k ticks of submit and drain), so expect the saving to shrink toward the preregistered figure, not to stay near 37 percent.
- Next time this probe family runs, a Tick prediction for it goes in a commit first (slice n64-runtime 02 rule).
