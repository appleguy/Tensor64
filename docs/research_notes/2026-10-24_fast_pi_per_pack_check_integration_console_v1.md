# Fast-PI per-pack weight check in the streaming ROM: console result v1 (t64-codesign, 2026-10-24, 10:4x PM PDT)

Labels: PHYS = physical console; EMU = Ares; HEUR = assumption. Registered prediction and placement: `2026-10-24_fast_pi_per_pack_check_integration_design_v1.md` (129884ad, committed before any ROM or builder edit; not edited). Ares cells: `2026-10-24_fast_pi_per_pack_check_integration_ares_v1.md`. Owner decision (selector 2026-10-24): "Per-pack CRC + re-read" for fast PI DOM1 (5,4,15,0).

## Verdict
**Registered whole-token cost: HIT.** Check ROM minus plain fast control, paired ABBA, strict verifier PASS on all five sessions:

| case | control ms/token (ctrl1 / ctrl2) | check ROM (chk1 / chk2) | paired delta (chk1-ctrl1 / chk2-ctrl2) | mean | vs registered +33.4 |
|---|---|---|---|---|---|
| **p5_sd8_hold_steady (primary, registered baseline)** | 839.319 / 839.298 | 876.073 / 875.922 | +36.754 / +36.624 | **+36.689 (4.37%)** | +3.29 ms (+9.8%), inside HIT +28.4..+38.4 |
| p5_steady | 825.533 / 825.501 | 861.467 / 861.611 | +35.934 / +36.110 | +36.022 | HIT |
| p5_sd8_sched_steady | 839.238 / 839.288 | 876.206 / 876.099 | +36.968 / +36.811 | +36.889 | HIT |

Control drift across the ABBA (ctrl2 - ctrl1): -0.021 ms (hold); check repeat (chk2 - chk1): -0.152 ms. So the two check sessions agree to 0.15 ms and the controls to 0.03 ms; the +3.3 ms above the registered point is a stable offset, not noise. Primary case was fixed in the design note (the 835.5 hold baseline); the other two cases are reported, not selected.

## What ran
- Controls: plain fast ROM ac6fbcdd (g5l2, F=1344, real Engram, SD hold, text pad 8192). Check ROMs: worktree commit f07aa819, `--pi-fast --text-pad 16384 --wcheck`, ROM e7b46f3c (16,580,608 B). Injected-fault ROM: same plus `--wcheck-inject code:125:3:3:5` (one bit of a code word of matrix 3 of layer 3 flipped through the uncached alias after pack finalize), ROM 0e937195. Kernel: ucode text 3,776 B (limit 4,096), data 4,032 B (EMU/build sizes).
- One HIL console session sequence on 2026-10-24 22:06..22:43 PDT from the leased worktree `Tensor64-t64-codesign-wcheck-integration-20261024` under reservation `t64-codesign` (lock free before, released after, console parked): ctrl1, chk1, chk2, ctrl2, inj. No cold start, no power cycle. The first two driver attempts (22:04-22:05) failed within a second with rc=1 before any upload (output files already gone when I looked; cause not recorded) and ran nothing on the console; the five sessions above are a clean restart of the same sequence.
- Evidence: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_wcheck/runs/{ctrl1,chk1,chk2,ctrl2,inj}` (captures, strict.json, telemetry, traces, pins) plus the drivers; scorer `benchmarks/n64/wcheck_v1/score_console_v1.py`, result `benchmarks/n64/wcheck_v1/console_score_v1.json`.

## Functional results (PHYS)
- **Tokens bit-exact:** all 12 per-token records (id + logits CRC; 4 timed tokens in each of the 3 cases) are identical in chk1, chk2, ctrl2 and inj to ctrl1. The per-token state hashes (x_before, k_q6, v_q6) of the replay rows are identical as well.
- **Clean check ROM, real PI bus, fast timing:** `packs=1280 cmds=15360` (128 tokens x 10 packs x 120 commands) per case, `cpu_mismatch=0 sig_mismatch=0 rereads=0 fail=0 fast_sets=0` in both clean sessions: no natural mismatch in 3 cases x 2 sessions (every pack and every streamed matrix checked on every token).
- **Injected fault detected and recovered:** all three cases show `sig_mismatch=1 cpu_mismatch=0 rereads=1 recovered=1 fail=0 inject=1 fast_sets=2` (timing dropped to slow for the re-read and restored: two timing changes), matching the registered `code` cell. The USB evidence line shows the signature of matrix index 24 differing in one halfword (`...afb9...` against the directory's `...aeb9...`). Tokens stay equal to production (above) and the strict verifier passes.
- **Recovery cost (not predicted, for planning):** the injected token costs 1020.5 ms against 873.1 ms in chk1 (hold; p5 1005.7 vs 858.5, sched 1020.6 vs 873.3), i.e. **+147.2..+147.4 ms for one recovery** (one pack re-read at slow timing plus quiesce, CPU Fletcher and command resubmit). The mean wall shift of the inj session (+73.9 ms) is half of that because the wall metric averages two token periods. At the registered 4.06e-9 per-word bound this stays a rare-event cost.

## Reading against the registered rules
Prediction components (design note): RSP signature 26.53 + DMA out 0.48 + compare 0.18 + CPU Fletcher 6.18 + saved state 0.1 = 33.37. Measured +36.69 is HIT with +3.3 ms (+9.8%) unexplained. The priced PHYS parts (kernel 64.06 clk/tile, Fletcher 29.54 ns/B) are the bulk; the HEUR parts total only 0.76 ms, so even doubling them does not reach 3.3 ms. Candidates the design note listed for a result above the point (SP-DMA contention with the activation/scale DMAs, saved-state growth, the extra scale invalidate, compare stalls) were NOT isolated; I ran no extra probe. One more untested contributor: the check ROM uses text pad 16384 while the control uses 8192 (a pad-matched control without the check fails the I-cache alias audit at 16384, `ctrlpad.log`), so a layout shift is confounded with the check cost. Nothing was fixed after reading the number.

## Cost summary
Fast PI DOM1 with the per-pack check costs **+36.7 ms/token (4.4%)** in the g5l2 streaming ROM, against a registered +33.4. The fast-PI gain was measured on other ROMs (A2 pair, -51 ms/token) and is not netted against this number here. Not covered (as registered): resident embedding/head/Engram tables, SD-streamed data, MoE two-DMA packs, overlap-chunk path, the lane-sum blind spot (two words 16 B apart swapped), cold start, long-duration soak.

## Next
Land the branch on main (cherry-pick -x), retire the worktree. The overlap-chunk ROM variant and the MoE path are the follow-ups for the check; production default for fast PI is the owner's call to flip with this cost on the table.
