# Hardware-lane ticket: INT4 RSP GEMV signed32 prefix overflow (Lane H; written by t64-codesign 2026-10-24 PDT)

Source: ChatGPT Web night slot 03 (zd `20261024-030614-4879`, result dir `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-030614-4879/`, read-only; my review row 03 in `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/chatgpt-night-20261024/findings.md`). Priority: LOW. No console slot requested.

## Claim (HOST/MODEL-HOST evidence only, not run on RSP or EMU)
`benchmarks/n64/kernels/rsp_scaled_i4.S` saturates the high word of the running prefix. The compiled C oracle uses a signed32 prefix that can exceed 2^31 transiently when K=1024 and the sum of Q15 group scales is large (9 groups x max negative magnitude = 2,415,550,473 > 2^31). `host_tests.log` there: oracle accepted 32/32 final results; the source-derived old saturating model disagrees 32/32 (positive and negative first); the draft modular-carry candidate agrees 32/32 and on 1,600 random rows. The "old" side is a model derived from the assembly, not the assembly executed.

## Turn 3 revised recommendation (`TURN3_REVIEW.md`)
Do not spend a console slot to A/B the carry patch: `turn3_asset_gate.log` reports ASSET GATE PASS, 627/627 matrix-instances safe (max prefix 112,593,486) across the five SHA-pinned on-disk ROM images (dense g5l2 fast and rows12, A2 MoE), so this failure mode is excluded for them under the contract (signed nibble code-8, |activation| <= 8191). Safe for K<=512 with scales <= 32767; for K=1024 any tile with sum of Q15 scales <= 262,176 is safe. The patch adds VU instructions and is unassembled; no speed measurement exists. These are the reviewer's conclusions; I read the logs, I did not re-run them.

## Do (hardware lane, when convenient; none is a console task)
1. Add the scale-sum certificate (tile sum of Q15 scales <= 262,176, or the K<=512 bound) as a gate in the weight packer for any NEW trained deployable model, especially K=1024 tiles.
2. EMU parity of the draft patch (Ares or the repo's RSP harness) against the C oracle on the 32 counterexample rows, before anyone considers console timing.
3. Console A/B only if (1) fails for a real trained model; then use the existing strict verifier and SC64 lock, and keep the 120.662 MMAC/s MEAS-PHYS baseline and Tick calibration unchanged.

## Not in scope
Applying the patch to the repo, any ROM change, new freezes, Tick changes.
