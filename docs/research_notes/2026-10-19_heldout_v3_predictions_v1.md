# Held-out v3 frozen predictions (2026-10-19 PDT, t64-codesign)

Frozen BEFORE any console run of these ROMs. Scoring: `experiments/t64_quality/score_heldout_sessions_v1.py` (session value = mean
ms per decoded token over the session's reps; scored value = median over 3 sessions; residual = (measured - predicted) / measured;
W2 pass = |residual| <= 0.10). Labels: SIM = capacity simulator v2.3; ANALYTIC = my prior, not fitted.

SIM: commit `494c7c1` (`codesign/tools/capacity_candidates_v1.py` schema v2.3), fit `codesign/results/sim-v23-fit/terms.json` sha256
`9b61342b78cf89febdfbc34e301d769f3e7897e6b8d7f584531577b0fda8ffd9` (fitted only on tonight's X5 b24 + MoE v2.3 captures),
predictions `codesign/results/sim-v23-heldout-v3-pred/predictions.json` sha256
`e5340d02e65ef7ea3296bfbb19b93cb07b40a1be7c42c4508d72310e0743e4af` (private tree).

## X5 v3 (ROM sha256 `9609f3595bbece4fd0cba250a001b69670a37dac2032c17547913d0af5ad8d47`, build `t64rom1:x57a404179f11f0a21d567`)

Plan check (SIM plan == built ROM, from the build receipt `2026-10-19_heldout_x5_v3_build_receipt_v1.md`): 6 physical layers as 3
groups x 2 layers x 2 loops; layer record 1,131,008 B; 6 transfers per token; depth-1 = 2 slots, ring = 3 slots; `cpu_read_ranges`
invalidates only the 8 KiB CPU-read tail per layer; 127 prefill steps + 1 decoded token. New geometry vs the fit data (b24 was 2
groups x 3 layers x 2 loops, group-local depth-1 only).

| case | SIM v2.3 ms/token [lo80, hi80] | SIM key terms | ANALYTIC prior (mine) |
|---|---|---|---|
| ctrl_resident | 439.5 [411, 535] | | 439 |
| x5g3 (group_depth1, b24 hit-op maintenance) | 884.9 [781, 1055] | exposed wait 355.8, maintenance 78.7, PI busy 459.7 | 877 |
| x5g3_cr (cpu_read_ranges) | 806.4 [707, 1051] | exposed wait 355.8, maintenance 0.13 | 800 |
| x5g3_ring_cr (3-slot ring, cross-group prefetch) | 542.0 [499, 731] | exposed wait 91.5, PI idle 81.8 | 530 (490-555) |

Mechanism predictions (checked with the v3 sub-timers, not scored): in `x5g3`, pre-DMA + post-fence cache ticks carry most of the
~79 ms (my prior >= 70 ms; ~848k hit ops per token at ~9 CPU cycles each) and `map_ticks` is small (<= 3 ms/token); `x5g3_cr`
post-fence cache time < 1 ms/token. Ring: the next DMA issues only at pass starts, after fences and at token end, so PI idles part of
one pass per transfer (SIM 81.8 ms idle); the PI-bound floor is ~460 ms.

## MoE v3

Added in a later commit, after the MoE v3 ROM is built and its plan is checked against the SIM plan, before its console run.
