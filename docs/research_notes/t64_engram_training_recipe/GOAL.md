# Engram training recipe: D640

Decision: choose a safe, cheap, evidence-grounded training schedule for the configured but disabled engram_v2 tables in the D640 recurrent MoE student.

Topics: (1) insert from step 0 vs mid-run; gate/init and LR warmup; (2) separate/frozen-core training, alternation, loss and sparse-row scaling; (3) size/core balance and 4-bit retention/QAT/rounding; (4) location relative to 2 physical layers × 5 groups × 2 loops and MoE; (5) row/gate/held-out bits-per-byte diagnostics.

Saturation: every topic has primary source evidence and a recommendation, then two consecutive passes add no conclusion-changing source to any topic. Record three final 5+ query saturation rounds. Require M1 Extra High and final M2 Pro web briefs/replies as directed by the lane protocol.

Integration: t64-train-recipe, Beads b-913l.9; section file `experiments/g2b_sft_design/retro_run/d640/RECIPE_ENGRAM.md`.
