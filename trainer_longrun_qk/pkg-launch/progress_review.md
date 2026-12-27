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

Use the original arm as `base` and its verified stage directory as the absolute `parent_stage`. For a 2,048-update decay from step 32,768 set `parent_step=32768`, `looks=[32768,34816]`, `decay_updates=2048`, `stop=34816`, `checkpoint_every=2048` and `env={}`. Omit `updates` and `micro_rows`. If the original model source is frozen elsewhere, set `l1` to that absolute package directory for both children. Source identity checks still apply.

Use a fresh directory for each child. Set the review's `control_export_sha256` to the parent's actual export, `max_steps` to the end of the diagnostic and use the same panel and scorer for both children. Give the pair a common `comparison` and distinct roles. The existing production workflow verifies the parent receipt, binds the trace and passes the pinned checkpoint to Lightning. Both children retain the parent's data order, seed, optimizer state and total horizon. A declared linear WSD tail ends at the requested stop.

### Optional one-pass reply supervision

Omit `finish` on the control. For the treatment use an eligible Question/Answer source with `chat.bin`, `chat.idx` and the one-pass manifest. Each indexed sequence must be a whole document ending in EOS and fit within 512 pieces. Confirm source eligibility and held-set exclusions separately. With the existing Megatron-Core and binpacking dependencies, build the overlay once into a new directory.

```sh
python -B -m n1data.overlay --arm "$BASE_ARM/resolved.json" \
  --updates 34816 --tail 2048 --qa "$QA_DIR" --output "$FINISH"
```

Only the placement command uses `--updates 34816`. Set the treatment recipe's `finish` to the absolute overlay directory. Each document contributes once. The existing turn parser weights the first reply piece through the inter-turn LF or terminal EOS and masks prompts and EOS inputs. Placement leaves the parent's committed next batch and the final zero-rate batch intact. Unselected rows keep their absolute base coordinates. The overlay and positions enter the child identity. MLflow records both the base and the reply manifest. Compare both children directly as well as against their common parent. A short decay alone cannot establish the effect of reply supervision.

### Alternative English source for the same control

For a separately screened [OpenThink default-schema JSONL](https://huggingface.co/datasets/slmconsortium/OpenThink#contents), use one new treatment directory and the original S1 tokenizer. Keep the same unspliced control, checkpoint at 32,768 and 2,048-update decay. The input needs prior held-set and license review. The command has no download or decontamination step.

```sh
python -B -m n1data.overlay --arm "$BASE_ARM/resolved.json" \
  --updates 34816 --tail 2048 --openthink "$SCREENED_JSONL" \
  --tokenizer "$TOKENIZER_JSON" --output "$FINISH"
```

The selector keeps the first fitting agreed answer per case- and whitespace-normalized question in everyday logic, deduction, cause and effect, or reading inference. It formats each example as `Question: …\nAnswer: …` followed by EOS. A complete concise example must fit 512 tokens including EOS. A full trace also needs reasoning before its final answer and must fit intact. The data seed selects the nearest whole number to 2% of retained examples from eligible traces. If too few fit, the balance stays concise. There is no truncation or repetition. This borrows the [Haidass example mix](https://huggingface.co/DALabCommunity/Haidass-2.0-146M-Instruct) for one pass. Haidass trained for three.

Read `overlay.json` at `sources.qa.whole.openthink` or the MLflow tag `tensor64.openthink.mix` for exclusions, unavailable traces, requested and realized counts, example share and supervised target share including EOS. The overlay manifest also records the source JSONL and tokenizer digests. Measure native answer quality against the shared control. A multiline training trace can contain a newline before the final answer, and the fixed scorer stops at that newline.

### Screen in the producer without intermediate payloads

Call `n1data.overlay.build(base, dict(resolved, updates=34816), {}, 2048, output, None, screening=metadata, **source)` with absolute `Path` objects for the original base and a new output. For indexed replies pass `source=dict(qa=folder, qa_indices=ids)` with increasing zero-based original sequence IDs. The original manifest and index stay intact. The selection digest covers one ASCII decimal ID and LF per retained document.

For OpenThink pass `source=dict(openthink=screened_lines, tokenizer=tokenizer_path)`. Yield one complete JSONL record as bytes per iteration. The producer verifies the complete upstream digest before returning and raises on failure, including at EOF. The adapter hashes the exact screened stream as it consumes it. A producer exception prevents output creation. Use the direct iterator for streams because a shell pipe can hide upstream failure.

Supply a JSON-safe `metadata` dictionary with `source_sha256` (original index manifest or original publisher file), source revision and exclusion counts. The generator can finalize these fields at EOF. The adapter records them under `sources.qa.screening` separately from the selected ID or screened JSONL digest in `sources.qa.whole`.

Author · tensor64-lead (GPT-6 Astra High) · thread 01a2ae42-1118-7330-b05d-5223a6fe2e96

Reply decay and OpenThink · tensor64-training-lead (Codex GPT-6) · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.14 and trial-dlq.12.21
