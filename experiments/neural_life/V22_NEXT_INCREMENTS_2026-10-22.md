# Neural Life V22: two small increments and first execution

**2026-10-22, isolated branch** `feature/neural-life-v19-controls-resolution-vu`. Canonical Tensor64 and other agents' work untouched.

## Planned increments

1. **Integrated dual-issue gate (implemented).** Build the unchanged V20 eight-lane kernel and conservatively SU/VU-rescheduled V22 kernel into identical 512×480i Neural Life renderers. Independently check both 512×240 simulation generations, inspect CACHE/guest errors, and compare stage cost. Keep the alternative opt-in unless a credible full-visualizer win exists.
2. **Bounded physical 480i gate (next).** Once SC64 ownership is released, run the baseline V22 512×480i ROM with SHA verification and a bounded raw USB capture; obtain owner TV confirmation of interlaced mode, control response, cursor/version label, and stable video, then auto-park. Only subsequently compare the dual scheduler physically if its full integrated parity remains established.

## First increment, completed

Opt-in `LIFE_RSP_DUAL=1` now selects `rsp_fine_vec2_dual.S` through the integrated Makefile. `LIFE_RSP_DUAL=0` retains the original numerical/visual baseline. The aggressive earlier dual scheduler is not part of either build: it failed the exact numerical oracle.

Both ROMs use **512×480 interlaced RGB5551**, with 512×240 *independently simulated* cells, 10 bands per complete biological generation, cached KSEG0 CPU rendering, one framebuffer, interactive living brush, `LIFE_RSP_VALIDATE=1`, and no RDP palette arm. Separate build directories avoid stale object reuse.

| 13-second Ares capture | Original RSP | Conservative dual-issue RSP |
| --- | ---: | ---: |
| Full generations oracle | **2 exact** | **2 exact** |
| Checked cells per capture | 245,760 | 245,760 |
| Guest numerical mismatches / crashes | 0 / 0 | 0 / 0 |
| KSEG1 CACHE warnings | 0 | 0 |
| Median fine-stage guest Count ticks / display iteration | 648,897 | **648,052.5** |
| Median fine-stage improvement | baseline | **0.1301% lower** |
| Last display iteration at fixed 13s host window | 336 | 192 |

The last Ares wall-time difference is **not an accepted comparative performance result**: it conflicts with nearly equal guest fine-stage Count costs and may reflect variable host/emulator pacing, starting state, graphics frontend, or contention. Repeat randomized-order runs or use original N64 CP0 Count under the same source ROM and background load before attributing a slowdown or speedup. A **1.47% gain in the isolated 16-case Ares tile microbenchmark** is not evidence of a corresponding full-renderer benefit.

Raw Ares logs/JSON: `/Volumes/NVM/Tensor64-Private/working/neural-life-v22-480i-dual-art-compare-20261022/{normal,dual}/`. Independent ROM hashes:

- Original `neural_life_v22_480i_normal_checked.z64`: SHA-256 `029b4742348597dfb17253174a75fae65941c5d70aa1b1cb2c23857d5c8b0588`.
- Dual `neural_life_v22_480i_dual_checked.z64`: SHA-256 `d617a80881d0ca955a990d87258c2fdfa1eca7e3ae5da80f776c247da52258d5`.

**Decision:** Leave `LIFE_RSP_DUAL=0` as the default. The dual scheduling work is safe and byte-exact in Ares, but its integrated improvement is too small and hardware timing is absent. The second increment is physical testing only after an uncontested SC64 release. No physical console access was used for this first increment.

The portable Desktop Commander `tools/dcx.py` host transport remains independent and unchanged for this increment; its status is recorded in `V22_480I_DUAL_ISSUE_AND_CACHE_2026-10-22.md`.
