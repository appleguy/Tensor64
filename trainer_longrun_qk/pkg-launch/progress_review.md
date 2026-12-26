# Long training reviews

Use the same stage limit and controller on every resumption. A review changes the next allocation. It leaves the optimizer schedule alone. Keep the trainer's recovery interval at 2048. Use one controller per run directory.

For fresh runs beyond 8192 updates, include a `review` object in the production recipe. Keep 8192, multiples of 32768, data changes and the final step in `looks`. Use the retained `updates` horizon and an optional earlier `stop`. The legacy launcher reads the same object in a separate `review-plan.json` if the recipe lacks it.

| Field | Meaning |
|---|---|
| hypothesis, question | What the intervention should improve and the bounded follow-up if evidence is unclear |
| primary, panel_id, scorer_id | Exact metric, held panel and evaluator identities issued before the comparison |
| control_export_sha256 | Full digest of the first comparison export |
| max_steps, max_gpu_hours | Absolute step ceiling and single-card allocation budget, including earlier stages of this run |

The workflow runs the review on the coordinator after a stage. Its durable JSON decision is separate from the disposable workflow marker. For a standalone launcher run these commands from the package, using the actual root, completed step and proposed next step.

```sh
python3 -I -B training/progress_review.py decide "$ROOT" "$STEP"
python3 -I -B training/progress_review.py check "$ROOT" "$STEP" "$NEXT_STEP"
```

The first health review checks the saved cursor, loss, gradient norm, export and remaining budget. Other looks consume `run/reviews/inputs/<step>.json`. Require matching run_id (logical arm), step, export_sha256, baseline_export_sha256, primary, panel_id and scorer_id. The first quality comparison uses the declared control. Subsequent ones use the preceding reviewed export. Include effect and everyday as paired [lower, estimate, upper] arrays with positive values favoring the candidate, the MLflow run link in evidence, and any regression reason. The trainer counts overlay positions strictly below the committed cursor. For older receipts supply cumulative overlay_rows in the linked evidence after a splice starts. Flag unexpected_replay if detected. The row position count cannot identify duplicate text within the base or the overlay.

Use the shared score logger on the exact export with `--set progress`, the point estimate via `--metric effect=...` and `--tag tensor64.score.progress.evidence_sha256=...` using zhash of the input JSON. Point MLFLOW_TRACKING_URI at the same HTTP tracking service. The controller checks the completed score against that service, disregarding the hostname supplied in the evidence link. Keep the original score input in place.

A clear gain with no supported everyday decline continues unless linked secondary evidence shows a regression. When present, `secondary.facts` and `secondary.everyday` may each include `clean` (clean endings) and `joint` (correct answers with clean endings) as paired intervals. An upper bound strictly below zero on any of these four measures holds the run. Evidence with only the primary and everyday intervals still works. One inconclusive interval can investigate the declared question. A repeat, regression, exhausted budget, unexpected replay or missing evidence holds. On exit 10 release the allocation. Resolve the specific issue and rerun decide against the same saved stage. Use check before reallocation. A final complete result never permits a further stage. Reuse the existing stage and score identities after interruption.

## Bounded decay probe

Use the original arm as base, `parent_stage` as the absolute path to its completed stage, `parent_step` as the step, and `looks` containing only the parent and end of the diagnostic. Set `decay_updates` to their difference and `stop` to the end. Use an empty env. Omit updates and finish overrides. Select the parent's export as control. The data, seed and original total horizon are inherited. A separate child lineage specifies a linear WSD tail. The trainer reads the original checkpoint via --pinned-parent and binds the trace in place. A parent lacking a verified receipt needs a separate decision. Keep it held.

Author · tensor64-lead (GPT-6 Astra High) · thread 01a2ae42-1118-7330-b05d-5223a6fe2e96
