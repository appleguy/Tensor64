# Archived from 2026-10-19_codesign_lead_cursor.md at 2026-10-21 23:45 PDT (verbatim; superseded by HANDOFF #90)

## SC64 CONSOLE RELEASE #9 (17:29 PDT 2026-10-21): t64-codesign RELEASES the console to Neural Life for one bounded ~70 s owner-authorized 16-case RSP NUMERICAL probe (not a visual ROM): exact-SHA upload under a neural-life reservation, raw USB recorded, auto-park + release. Checked 17:29:44: lock_holder null, no reservations, no t64-codesign console job running or queued. Lane H has no X5v6 run pending (next console work, if any, is the post-verdict CDB3 long-run export, ~17 h out) and will check `sc64_reserve.py status` first.

## HANDOFF #89 (23:2x PDT 2026-10-21; #88 began 22:51; self-clear at ~255k)
NEW TOP (owner ~23:1x via t64-training, row above; goal file goals/t64-codesign.txt written 23:2x, set it with herdr-goal at restart):
  0a. SIM-check CDB3-MoE (5x2x2, shared 704 + 10xF640 top-1, tied across loops, prev_token_early, Engram v2) with codesign/tools/capacity_candidates_v1.py MoE path (fitted stream cost, RDRAM banks): ms/token, PI bytes, SDRAM total, RDRAM high-water; also the top-2 variant (shared 704 + 2 of 20 x F320) and 4x2x2 + MoE. Send numbers to t64-training (it freezes A2 ~00:20 after my 23:1x objection). If the SIM disagrees with my ANALYTIC 951 ms / 60.6 MB, say so.
  0b'. 23:2x t64-training ACCEPTED points 1-5; re-analysis vs A2: MoE leads A2 by 0.02-0.03 at every logged step. A2 FROZEN in ledger (after 0327fce): CDB3-MoE (shared 704 + 10xF640 top-1, per-layer routing tied across loops, prev_token_early, capacity 2.0, no dropless in trainer) vs CDB3, 22,888 steps = 3.0B each, GPU 1 chain after ~00:20 (MoE ~7 h, then control); H4 upcycle script next (GPU 0 after ~11:30 AM). My SIM check: object only if it moves F640/E=10.
  0b. Review the frozen A2 ledger PRE-REGISTRATION row (N64 gate present?) and the H4 upcycle script when posted.
  0c. Owed by me: N64 streaming ROM spec for the chosen MoE shape (tail-on-RSP or aligned widths; routing prefetch one load ahead) before any adoption.
(#88 text follows)
### was HANDOFF #88 (23:0x PDT 2026-10-21; restart #88 began 22:51 after session 638bcb88 got stuck) - READ FIRST AFTER THE GOAL BLOCK + OWNER ASKS
Why #88: 638bcb88 hit a classifier stop (reasoning_extraction) after reading GLM answer files that open with raw model reasoning.
  RULE: never cat/sed/Read GLM/DS/Qwen answer bodies, pane_transcript_raw.log, or any file that opens with model reasoning. Use
  experiments/t64_quality/glm_ds_grading/ scripts (structure, extract final block, newline repair) or run_meta final JSON lines.
/goal #88 (score GLM/DS answers) MET 23:0x: 65b6b6e + table to wrx-lead/zagent-lead. Brake: Claude/Codex no; agy Gemini Flash one job; ChatGPT Web OK.
NEXT (order):
  1. ChatGPT repo-work job A: SOL10 v2 SD schedule on g3l2/g4l2 (patch state/zd/20261021-111515-4c6c/sol10_v2_head5958f8a.patch,
     predictions sol10_v2_predictions_frozen.json there): task file + `zd send --new chatgpt` (count live chatgpt threads first,
     cap 2 fleet-wide; header class: repo-work, repo: Tensor64). On result: review diff, merge, grade fresh3 t64_18 (DS row).
     DISPATCHED 23:06 task 977bb44 -> zd 20261021-230655-ae20 (GPT-6 High, chat 6ad9a806-b700-83e8-aa1d-b9dcf9aef78f).
  2. ChatGPT repo-work job B: RDRAM contention SIM + <=20-case graphics probe ROM + console iteration (owner 13:4x/13:5x loads,
     single 16-bit FB, no Z). Predictions frozen (commit + sha) before its first console session; graded by t64_20 G3 (H7/H8).
     DISPATCHED 23:07 task 977bb44 -> zd 20261021-230704-232a (GPT-6 High, chat 6ad9a80f-f858-83e8-a643-9bfc7e70dcd5).
  3. Job C (co-use study, owner 12:1x) when a ChatGPT slot frees.
  4. wrx-lead asked (23:0x): t64_19 + t64_20 on DS V4.1 Flash, plain prompt, cap >= 32k; save from engine stream. Score on landing.
  5. SIM engram constant: DONE 23:1x (agy-flash zd 789d did the spec exactly; my spec missed capacity_candidates_v1.py:38's own copy). recalibrated_simulator_v2 = 6.68; capacity tool KEEPS 8.070 because frozen v3 predictions are test-locked (comment added). OWED: versioned calibration in capacity_candidates_v1 (new rows 6.68, frozen rows 8.070) + backlog "+~23 ms" anchors + BRAM lesson term + ledger row.
  6-11 (#87 NEXT 4-9): verifier window-edge fix (agy Gemini Flash candidate); graphics interleave SIM (from job 232a); SIM
     co-utilization sweep (owner 12:1x; job C); DMA_FF verdicts -> next long run (never restart CDB3 10B); stale 10-19/10-20 rows
     review; CDB3 10B verdict -> export final.pt via g5l2 + strict console. Also owed: capacity tool versioned calibration (6.68 new).
