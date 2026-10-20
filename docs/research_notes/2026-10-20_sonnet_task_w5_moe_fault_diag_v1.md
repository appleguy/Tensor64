# Task: diagnose the W5 X3/X4 MoE training fault (read-only diagnosis + CPU repro), 2026-10-20

Owner of the request: t64-codesign (W5 specs are mine). Repo: `/Volumes/NVM/AI Coding Projects/Tensor64` (main only; do not
create branches/worktrees). CPU only on the Mac; do NOT launch GPU or WRX80 jobs and do NOT edit the queue.

## Symptom (T64 Lead, 2026-10-20 00:1x PDT; raw `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_W5P_pass1.json` on WRX80)
Fixed-val general NLL at 50M / 200M tokens: X0 control (L255 recipe) 4.13 / 3.43; X1 Engram 4x 4.08 / 3.41; X2 Engram 12x
4.11 / 3.40; **X3 moe8x512 prev_token 6.52 / 5.09**; **X4 moe32x512 50M 6.34**; X5 ping-pong 50M 4.23. X3 train loss sits at
6.0-6.5 from step ~350 to ~1250 and only falls to ~5.0 during the WSD decay (last 10% of 1526 steps). Router entropy ~0.98,
aux ~1.02 (near-uniform routing). Trainer final_val 5.14 matches the rescore, so scoring is not the cause. Earlier 1B-token runs
L120 (MoE prev-token route) 3.43 and L130 (MoE current route, 16x320 + shared 1024) 3.42 were BETTER than dense L100 3.46, so
MoE itself is not expected to fail like this.

## Configs
- W5 ladder: `experiments/t64_quality/w5_codesign_proxy_ladder_v1.json` (ids `W5P_X3_moe8x512_prevtoken_matched_{50m,200m}`,
  `W5P_X4_moe32x512_prevtoken_matched_*`, control `W5P_X0_ctrl_L255recipe_200m`).
- Working MoE reference: `experiments/t64_quality/wave5_moe_lookahead.json` (`L130_rcsk_moe_current`, and the L120 prev-token row).
- X3 vs L130 differences: shared FFN 512 vs 1024; prev_token vs current route; 8 x 512 vs 16 x 320 experts; WSD schedule with
  `qat_start_frac` 0.85 and knowledge mix; `engram_v2` on; `head_rank` 128 only in L130; route_mode `per_layer` explicit.
- Trainer: `experiments/t64_quality/train_t64cs.py` (`--aux-coef` default 0.01, `param_groups`, LR loop ~l.796), model
  `experiments/t64_quality/t64cs_hybrid.py`. NOTE: `train_t64cs.py` and `v2_training_adapter.py` have UNCOMMITTED edits by
  another agent; read them, never modify, stage or commit them.

## What to do
1. Read the MoE code paths (router, prev_token source, top-k gather, expert init/scale, how experts and router land in
   `param_groups` (LR mult, weight decay), aux loss definition and sign, QAT interaction with expert weights, any
   `kv_share_loops`/loop interaction with held experts) and list concrete defects or risky differences vs the L120/L130 path.
2. CPU repro, small and bounded (<= 15 min CPU total): tiny model (e.g. d128, 2 layers, 2 loops) on any local text, same code
   paths as X3 (prev_token, top-1, per_layer, held across loops) vs the same tiny model with route source `current` and vs dense,
   same LR schedule shape (warmup + WSD). Report loss curves and router entropy per variant. Goal: reproduce "flat loss +
   uniform routing" with prev_token / X3 settings and not with the others, then show the minimal fix that removes it.
3. If you find a defect, write the minimal fix plus a unit test that fails before and passes after, in NEW files or in files
   that have no uncommitted edits from others. If the fix must touch `train_t64cs.py` or `t64cs_hybrid.py`, do NOT edit: write
   the patch as a `.diff` file next to your note instead.

## Deliverables
- `docs/research_notes/2026-10-20_w5_moe_fault_diagnosis_v1.md`: most likely cause (evidence-labelled: MEASURED (your CPU
  repro, with command + output path), CODE-READ (file:line), or HYPOTHESIS), ranked alternatives, the minimal fix, and what a
  GPU re-run of X3 should change. Repro outputs under `/Volumes/NVM/Tensor64-Private/working/w5_moe_fault_v1/`.
- Commit only your own new files with `git commit -m "..." -- <paths>` (other agents share the index). Run
  `bash scripts/check_upstream_main_only.sh` before committing; if it fails, stop and report.

Stop and report (do not guess) if the MoE code path cannot be run on CPU or the configs cannot be loaded.
