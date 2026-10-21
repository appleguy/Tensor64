# Task: `--accum-ramp A0:R` flag in train_t64cs.py (L24, CPU only, default OFF)

Ask: add an opt-in early-phase gradient-accumulation ramp to `experiments/t64_quality/train_t64cs.py`. Nothing else changes; with the flag absent the run must be bit-identical to today.

Spec (survey candidate 5, docs/research_notes/2026-10-20_training_efficiency_survey_v1.md):
- `--accum-ramp A0:R` (string, default None): for `step < R` use `eff_accum = A0` micro-batches per optimizer step, else `args.grad_accum`. Validate `1 <= A0 < grad_accum`, `0 < R < steps`, in `main()` next to the other arg checks (error via `ap.error`).
- In the step loop (~lines 920-972): replace the loop-local uses of `args.grad_accum` (micro-batch range, `no_sync` test `micro < ... - 1`, `loss / ...`, `active_microbatches < ...`, `factor`) with `eff_accum`; `tok_per_step` becomes per-step (`batch_size * seq_len * eff_accum * world_size`) so `tokens_seen` and `eta_h` stay exact. LR schedule, warmup, QAT step, WSD stay step-indexed and unchanged (the caller sets `--steps` so total tokens match: steps = baseline + R * (1 - A0/grad_accum)).
- Compile: grad-accum is an outer Python loop, so no shape change; do not touch the compiled model.
- Record the flag in the run meta / contract dicts like the other args, and in progress.jsonl rows add `"accum": eff_accum`. Resume is step-indexed (`start_step`), so it needs no extra state; add a one-line assert that a resumed checkpoint's saved flag equals the current one if the checkpoint stores args.
- Leave the `--max-exposure` / family exposure arithmetic (lines ~591, ~684) as is, but print one warning line when the flag is set that exposures are computed for the un-ramped budget.

Check (CPU, smallest arch the existing tests use; reuse an existing trainer smoke test if one exists in tests/): (1) flag absent: two runs of 6 steps with the same seed produce identical loss sequences before and after your patch (compare against `git stash`ed trainer or a saved baseline log); (2) `--accum-ramp 1:3 --grad-accum 4 --steps 6`: `tokens_seen` after step 3 is 3 * batch * seq and after step 6 is 3 * batch * seq + 3 * 4 * batch * seq, progress rows carry `accum` 1,1,1,4,4,4; (3) `python3 -m pytest` on the trainer's existing tests still passes (anaconda python3, repo root, no -I).

Constraints: default OFF; no GPU, no WRX80, no network; do not touch other files except a new test file if needed; commit with explicit paths only (`git commit -- <paths>`), message ends with the Co-Authored-By line from your harness. Receipt: one short message to the t64-lead herdr agent (`herdr --session claude agent prompt t64-lead ...`, authorized) with the commit hash and the three check results; no other output.
