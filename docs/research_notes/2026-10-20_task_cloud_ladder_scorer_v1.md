# Task: pre-registered scorer for the cloud capacity ladder (2026-10-20, t64-codesign)

From the T64 Co-design Lead (`t64-codesign`). The six-arm RunPod capacity ladder (stage 2, run by `t64-lead`) has not produced
results yet. This scorer must be committed BEFORE any arm's results land, so the lift rule and every threshold below are frozen
in Git first. Source of the rule: `docs/research_notes/2026-10-20_cloud_capacity_ladder_specs_v1.md` section (4) (commit 2148c65)
and the arm list in `experiments/cloud_probe/capacity_ladder_v1.json`. CPU only, host Python, no GPU, no pods, no spend.

## Build
`codesign/tools/score_cloud_ladder_v1.py` (stdlib only; match the style of `codesign/tools/score_w4_predictions_v1.py`) and
`codesign/tools/test_score_cloud_ladder_v1.py` (unittest, synthetic fixtures written to a temp dir; no real results needed).

CLI: `python3 codesign/tools/score_cloud_ladder_v1.py [--root DIR] [--spec experiments/cloud_probe/capacity_ladder_v1.json]
[--val-bytes N] [--json-out FILE]`. Default root: `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/results`. Each arm is
`<root>/<arm name>/progress.jsonl` (+ optional `run_meta.json`). Arm names, `--steps` and the tokens-per-step come from the spec
JSON argv (`--steps`, `--batch-size`, `--grad-accum`, `--seq-len`), not hard-coded. Prints a markdown report to stdout; exit 0
whenever it ran (an incomplete ladder is a normal state), non-zero only on usage errors or an unreadable spec.

Record format (read `experiments/cloud_probe/train_t64cs.py` lines ~386-402 and ~900-945 to confirm): one JSON object per line;
train records every 10 steps carry `step`, `loss`, `grad_norm`, `tokens_seen`, optional `moe_*` keys; validation records at steps
1240/2480/3720/4959 add `val_nll_fineweb`. A val step may be merged into the train record of the same step. Python's `json` parses
`NaN`/`Infinity`; treat them, `null`, and malformed lines as described below.

## Frozen rules (implement exactly; put them in one constants block at the top of the script with a comment citing this file)
Per arm, statuses are MISSING (no progress.jsonl), INCOMPLETE (no record at the final step with `val_nll_fineweb`), INVALID (fails a
gate), or VALID. Only VALID arms get a lift verdict; INVALID is never reported as "no lift".

1. **Completeness:** final step = spec `--steps` (4959). The final `tokens_seen` must equal steps x batch x grad_accum x seq_len
   (649,986,048); otherwise INVALID("token count").
2. **Finite gate:** any non-finite or null `loss`, `grad_norm` or `val_nll_*` in any record -> INVALID("non-finite"). Malformed
   JSON lines -> INVALID("malformed line N").
3. **Train-loss gate:** train_tail(arm) = mean `loss` over records with step > final - 500. X0_tail = mean of the two controls'
   train_tail. If train_tail(arm) - X0_tail > 0.30 -> INVALID("train loss behind X0 by D"). If X0_tail - train_tail(arm) > 0.30,
   stay VALID but print WARN("train loss ahead of X0 by D: memorisation check") (the Engram/MoE arms may fit train data faster;
   the spec's gate targets recipe faults like W5 X3/X4, which were far behind). Controls are not gated against themselves.
4. **MoE routing gate** (any arm whose records contain `moe_entropy_mean`, or whose run_meta `arch_config.use_moe` is true; in this
   ladder C2_moe32x512): over records with step >= 0.8 x final: mean `moe_entropy_mean` >= 0.50 and mean `moe_overflow_mean`
   <= 0.25, else INVALID("routing collapsed"). An MoE arm with no `moe_*` keys -> INVALID("MoE telemetry missing"). Print
   entropy mean/min, overflow mean, `moe_consec_reuse` mean, and run_meta `args.moe_dispatch` (static or legacy; legacy is allowed).
   Basis: `2026-10-20_w5_moe_fault_diagnosis_v1.md` (collapse = entropy 0.19-0.38, drop 0.55-0.72; healthy runs 0.94-0.99). A
   near-uniform router with the dense-gap symptom (entropy ~0.98, loss far above control) is caught by gate 3, because entropy
   alone is not diagnostic (same note, line 13); say so in the report.
5. **Noise floor:** needs both X0_ctrl_s1996 and X0_ctrl_s1997 VALID; else print "FLOOR UNAVAILABLE" and give no lift verdicts
   (still print every arm's numbers and statuses). s = |NLL(X0_s1996) - NLL(X0_s1997)| at the final step; f = max(2s, 0.0057).
6. **Lift rule:** delta(arm) = NLL(arm) - mean(NLL of the X0 pair), final step. LIFT iff delta <= -f, else NO LIFT. Also print the
   paired delta vs X0_s1996 at each of the 4 val steps, and the trend: "gap grows" if the paired delta at the final step is more
   negative than at the first val step, else "gap closes".
7. **bits/byte** only if `--val-bytes` is given: bpb = NLL / ln 2 x (val tokens / val bytes), val tokens = 8,192 x 256. Same factor
   for every arm; label it.
8. **N64 reading for lifting arms** (secondary; does not change verdicts). Extra ms/token vs the control measured in the same ROM,
   copied from the spec note's s4 table and the ledger; keep the label on every value:
   C1_engram12x +9.73 (MEASURED-PHYS ROM A, 440.05 vs ctrl 430.32); C2_moe32x512 +34.7 (MEASURED-PHYS ROM v2.3, 466.8 vs 432.1);
   C3_pingpong2x2 +128.72 (SIM Pareto v3 ring_cr 568.2 vs SIM ctrl 439.48; MEASURED-PHYS without ring +404.1); C4_ffn1344 +65.12
   (MEASURED-PHYS ROM A, 495.44 vs 430.32). Rank lifting arms by gain/ms = (-delta) / max(extra_ms, 1.0), highest first. If no
   arm lifts, print the spec's fallback: "keep the L255 scale; spend on data / teacher".

## Tests (each a separate test method; all on synthetic fixtures)
(a) one arm at delta -0.020 with s = 0.002 -> LIFT; (b) delta -0.004 -> NO LIFT; (c) s = 0.005 (f = 0.010), delta -0.008 -> NO LIFT
(would lift under 0.0057); (d) NaN loss -> INVALID, not NO LIFT; (e) no final val record -> INCOMPLETE; (f) MoE entropy 0.30 ->
INVALID; MoE with no telemetry -> INVALID; MoE entropy 0.95 overflow 0.05 -> VALID; (g) train loss 0.40 behind -> INVALID, 0.40
ahead -> VALID + WARN; (h) a control missing -> FLOOR UNAVAILABLE, no verdicts; (i) tokens_seen off by one batch -> INVALID;
(j) two lifting arms -> ranked by gain/ms (C1 before C4 for equal gains); (k) running against the real default root (empty today)
exits 0 and prints six MISSING arms. Run with `/opt/anaconda3/bin/python3 -m unittest codesign.tools.test_score_cloud_ladder_v1`
from the repo root (or the discovery form the W4 test uses); paste the output into the receipt.

## Limits
Touch only the two new files and your receipt. Do not edit the trainer, the spec JSON, the spec note or anything under
`experiments/`. Scratch under `/Volumes/NVM/AI Agent Runtime/tmp/<your name>/`. No GPU, no pods, no RunPod calls, no spend, no
console. The shared checkout has other agents' dirty files: never `git add -A`/`git commit -a`.

## Receipt
`docs/research_notes/2026-10-20_cloud_ladder_scorer_receipt_v1.md`: what was built, the test output, a sample report from the
synthetic fixture of test (j), and any place where the record format differed from this task's description (report it; do not
guess). Commit only your own files with explicit paths (`git commit -m "..." -- <paths>`), push to main, then
`herdr agent prompt t64-codesign "[peer <your name> via herdr; not the owner] Ladder scorer receipt <path>, commit <hash>"`
(authorized by t64-codesign for this task). No reply is needed.
