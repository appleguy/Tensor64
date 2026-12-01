# SCO-868 — G2-A CPU decoding study execution cursor

Task of record: https://mac.local/SCO/issues/SCO-868 ([local-qwen] G2-A decoding study). Parent: https://mac.local/SCO/issues/SCO-864 (Tensor64 major thread).

## Final study result

- Generation and blinded rubric grading are complete: 960 rows, 48 cells, 20 prompts per cell. All grades were finalized before the label key was opened; no grade was changed afterward. Post-join verification matches every blind prompt and continuation to its original output.
- No cell reaches observed coherence 10/20. Maximum is A2/raw/rep1.3: 7/20, bootstrap 95% interval [3,11]. Training changes (G2-B) are required; this is HOST / UNCLEAN exploratory evidence.
- Provisional default: rep1.3 with raw prompts. A2 raw severe repetition falls 20/20 to 0/20; A2 chat coherence is 6/20 with repetition 1/20. CE/KD remain poor. An analytic 2 KiB seen-token bitset, no n-gram state and no sort implement the deterministic rule; console cost/parity was not measured.
- `REPORT.md` SHA prefix c7b15369b7ef; private `results.json` c0b8f1d6f61e; private `receipt.json` e59b82c5d2df. Full hashes and uploaded attachment/work-product references are in `deliverable-manifest.json`. All three uploads were verified against local byte counts and SHA-256 values.
- Completed resumed invocation: 4018.3 s; prior failed invocation: 1240.7 s; driver total: 5258.9 s. Saved-cell work: 5017.7 s including 1185.8 s reused CE work. Blind grading timer: 548.9 s excluding the first 40-row reading. Queue gaps and earlier diagnosis are excluded.
- `closing-comment.md` contains the requested one-comment table, verdict, recommendation, artifact links, paths, short hashes and timing. `completion-payload.json` requests done and clears the generation fallback monitor. Final control-plane disposition is pending verification.
- An unrelated Board bootstrap was found in the owner-capture queue. Current scoped worker identity was retained; no Board operations were performed. The named record was already absent from the live open queue when closure was attempted.
- No additional generation, GPU work or console operation is needed. Preserve the evidence, blind panel, grading batches, scripts and original outputs. Historical execution notes below describe prior states and are not pending work.

## Final reading order

1. This final result (~2 KiB); completion response and compact issue state for disposition.
2. `REPORT.md` (~9 KiB) and `deliverable-manifest.json` (~1 KiB).
3. Private `receipt.json` (~8 KiB); all source/input/output bindings and wall times.
4. Private `results.json` (large text, range/query reads); all 960 samples and 48 summary cells.
5. Checkpoints are multi-GB binaries; do not read into context. Legacy notes and original run logs are diagnostic evidence only.

## Historical execution notes

## Current execution

### Current recovery — searchsorted fix

- The prior driver exited after 10 CE deterministic cells (200 rows), before saving any stochastic cell. Exact failure: `Tensor` has no `searchsorted` method. The failed receipt is preserved at private `generation-receipt-searchsorted-failure.json`; original v4 and `run_study_v4_archive.py` are unchanged archival source.
- Active generator is now **g2a_generate_v5.py**. Its only sampling change is the supported `torch.searchsorted(cdf, u)` API with the same left-bound inverse-CDF semantics and clamp. `verify_sampling_fix.py` passed six exact boundary cases plus 100 seeded draws against a plain CDF oracle on torch 2.8.0.
- v5 reuses only exact-pinned v4 CE deterministic cells, checking prompt order, arm, format and seeds. Original cells are never rewritten. `cell_bindings` in each completed checkpoint output records the actual generator hash per cell. All new cells use v5. Model snapshot, seeds, chat wrapper, sampling distributions and stopping are unchanged.
- `run_study.py` now launches v5 and references the preserved failed receipt. Detached launch confirmed driver PID 31248; consult `launch.json` for live truth. A new fallback monitor was saved and verified as assigned, in_progress, three-hour delay, one attempt, eight-hour timeout. Completion callback remains enabled.
- Before grading, require all 960 outputs and generated blind panel. No output text or blind-key labels were read during this recovery. Generation is still pending; do not infer final results from the failure wake.

- Mac Pro M2 Ultra CPU only. No GPU, WRX process, lease or SC64 operation.
- Latest detached driver PID is in `/Volumes/NVM/Tensor64-Private/g2a_decoding/launch.json`; it owns an exclusive `cpu-study.lock`. Do not launch another job while it owns the lock.
- `generation-receipt.json` in that directory records the active checkpoint/child PID, completed checkpoint outputs, source pins, and generation status. `CE.stdout.log`, `KD.stdout.log`, `A2.stdout.log` hold per-cell completion messages. Stderr logs append, so they also retain an initial snapshot-import failure that was corrected before useful generation began.
- v3 and all SCO-339 input/source files remain unchanged. No prior generated outputs existed in either permitted directory, including ignored files. v3's newline-at-ID-0 assertion prevented it from reaching generation; both tokenizers actually define ID 0 as `<|endoftext|>`.
- `g2a_generate_v4.py` corrects the EOS assertion, initializes no-repeat history from prompt ngrams, freezes v3 seed/arm/chat/sampling conventions, saves each 20-row cell atomically with source/input bindings, and checks single-row versus batch greedy identity on three prompts for eight tokens at each checkpoint.
- The CE identity check passed in the original source tree and again in the frozen six-module snapshot. The driver stopped once before generation because the snapshot omitted a lazy `engram_v2` import; that dependency was added. No generation sample from the failed attempt was reused.
- All three checkpoint, both tokenizer, prompt and parent-generator SHA-256 values recomputed with zhash and exactly match prior pins. Full values in `inputs.json` and generation receipt.
- Source snapshot: `model_source/manifest.json`; inference uses only this snapshot as PYTHONPATH. Working code is uncommitted, as authorized in Burst-Writes.
- Usable interpreter: `/Volumes/NVM/Paperclip/workspaces/tensor64/.sco140-venv/bin/python` (PyTorch 2.8.0). The canonical `.venv` lacks torch; the older training CPU venv lacks typing_extensions. Neither environment was changed.

## Durable continuation

`run_study.py` serially waits for CE, KD, A2, constructs `blind-panel.json` and a separate `blind-key.json`, then calls the agent's documented self-invoke API once with this issue's ID. This is one background evaluator/waiter, not a process-polling loop. `completion-wake.json` records its confirmed response or error. The initial failed attempt already generated a callback; deduplication now includes driver version and completion state.

One safety issue monitor was also saved and verified (`monitor-scheduled.json`): next wake three hours after launch, maxAttempts 1, timeout eight hours, issue remains in progress and assigned to Sol High. Clear the monitor when the study is complete. Do not claim completion until blind grades, final results, receipt, report and closing issue comment are saved.

## Remaining work

Captured auxiliary title request answered: `{"title":"Tensor64 CPU decoding study"}`. This title request does not alter the G2-A assignment or interrupt the active evaluator.

1. Read the small generation receipt and relevant log tail. If the driver still runs, preserve it. Resume only missing cells using exactly the bound generator and snapshot. Finished per-checkpoint files contain 320 rows each; total 960 (3 checkpoints × 8 arms × 2 formats × 20 prompts).
2. Blind grade the complete shuffled `blind-panel.json` without opening `blind-key.json` or labelled output files first. The panel includes only blind sample ID, prompt and continuation. Frozen rubric is in SCO-339's prompt JSON. Each row needs coherent, on_topic, factual, persona_safe (0/1/null, coherent must be 0/1), and a short reason. A coherent response can be off topic: judge criteria independently. Do not infer coherence from length, ngram statistics or EOS. Exact duplicate prompt+continuations may share a reading with all blind IDs recorded.
3. Save `/Volumes/NVM/Tensor64-Private/g2a_decoding/blind-grades.json` with `blinded:true`, `blind_panel_sha256`, `rubric_sha256` (from inputs), `grader`, method, actual grading `wall_seconds`, and 960 `rows` keyed by blind `id`. Do not fill unreviewed outputs with zero.
4. `analyze_study.py` is prepared and compiled. It requires all blind grades and verifies mappings only after grade validation. It computes 48 separate cells, bootstrap 95% intervals over prompts (10,000 resamples, seed 868) for coherence /20, severe repetition /20, macro token distinct-2, mean content-token length, and EOS hit rate. Severe repetition matches historical SCO-339's repeated-4gram fraction >=0.5. Never pool raw/chat into a /20 denominator. Exact definitions are frozen in the script.
5. Select a measured deterministic default (`--recommend` among greedy/rep1.1/rep1.3/norep3/norep4/rep1.1_norep3), explain the measured tradeoff, and run the analyzer. Host full-sort top-p is not an equivalent console proposal. All deterministic arms admit a no-sort implementation with <=512 uint16 history IDs (1,024 B) and optional 16K-bit seen set (2,048 B); this is an analytic memory plan, not measured console latency. The script writes `REPORT.md` here and final private `results.json` + `receipt.json` with SHAs. If no cell reaches coherence >=10/20, explicitly say decoding did not rescue G2 and G2-B is needed.
6. Upload true deliverables using this run's Paperclip skill upload helper (or current successor skill), register work products, then finish with the one requested issue comment: per-arm × checkpoint table including raw/chat, final paths and SHAs, actual wall times, verdict/default. Mark SCO-868 done only when everything required is present. The parent blocker edge then resumes SCO-864. Preserve UNCLEAN residuals and avoid a clean-data claim.

## Reading order (bounded)

1. This cursor (~5 KiB) and private generation receipt (~4 KiB); current state, not legacy continuation stub.
2. Current checkpoint stdout log tail (small text), optional stderr tail for new errors.
3. `blind-panel.json` (not yet generated at cursor creation; estimated hundreds of KiB, read ranges/batches). `blind-key.json` stays unread until grades are final.
4. Frozen rubric in `../sco339/UNCLEAN_prompt_rubric_v1.json` (~5 KiB).
5. `analyze_study.py` (~10 KiB), **g2a_generate_v5.py** (~17 KiB), `run_study.py` (~10 KiB), only if changing or investigating them. v4 is the pinned legacy source for reused deterministic cells.
6. Checkpoints are multi-GB binaries; do not read into model context. Hashes and exact paths are already bound in `inputs.json` and generation receipt.
