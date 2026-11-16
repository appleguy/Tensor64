# D640 advanced training research cursor

## Pass 1
- Topics advanced: schedule/data (S01,S04,S06,S09); MoE/router (S03,S08); checkpoint averaging (S02,S07); posttraining KD (S05); coherence/local readiness (local artifacts reviewed).
- Six query groups logged in SEARCHES.tsv; 9 pages opened and saved (S01–S09); one curriculum result returned 403 and is not evidence.
- Current source count: 9 opened source pages; prior D640 recipe corpus also contains 312 source/access rows, with earlier lane stopping gates explicitly incomplete.
- Conclusions so far: do not alter live D640 schedule or mix based on transfer literature; check exposure and heldout metrics before data annealing. Averaging evidence is for model soups / high-LR trajectories, not this recurrent-QAT checkpoint path. Existing top-32 token-KD SFT path is the strongest ready posttrain choice, pending coherent base and separate review scores; seq512 cooldown resume is documented, but use lead's latest memory-safe coalesce setting.
- Leads: direct D640 router-z / Engram-LR evidence, checkpoint averaging with MoE/QAT alignment, data-exposure receipt, M1 Web review, and complete coherence-curve scoring.
- Saturation: unmet for all topics; two consecutive no-conclusion-changing passes absent. Three final search rounds absent.
- Milestones: M1/M2 not fired; no external queue writes permitted under Tensor64-only write instruction.
- Native goal: current thread goal is active; `/Volumes/NVM/AI/Ops/bin/goal set --seat t64-recipe-next ...` returned missing `seat.t64-recipe-next` key; retry after CLI/Beads state is corrected.
- Next: fresh primary-source searches on router regularization/parameter-group LR, D640-relevant posttrain quality evaluation and model-trajectory averaging; check any new coherence-curve rows; implement selected candidate only after confirm no already-landed equivalent.

## Pass 1 verification update
- Current CPU test `test_sft_open_execution.py`: 6 passed when run from NVM tmp with repo on PYTHONPATH; repo-root invocation failed due imported relative `_classes.py` identity path, and the dedicated t64 CPU venv currently has no pytest. No dependency installed.
- This verifies execution-record/SFT training behavior, not the D640 teacher-KD end-to-end recipe. Prior `D640_POSTTRAIN.md` records its CPU KD smoke metrics and pinned artifacts; verify those paths and/or rerun only if the smoke fixture is available without private data assumptions.

## Provisional ranking added
- Top readiness is the existing seq-512-at-cooldown resume capability, directly supported by D640 position-wise heldout CE and prior CPU continuation smoke. Current memory note favors `--perf-coalesce 1 --grad-accum 32`; repo script does not expose the patched coalesce flag, so it is explicitly conditional on live trainer confirmation. No live process changed.
- Existing D640 teacher-KD SFT is ranked as post-coherence readiness, not an immediate alternative.
- Full exact launch command/live patch acceptance and conclusion-changing source saturation remain open.

## Pass 2
- Re-read D640 recipe/research cursor and advanced-training GOAL; all six tracks remain first-pass and saturation unmet.
- Three primary papers and one official Engram repo opened/saved: S18-S21; total advanced-training source corpus now 21 pages (S01-S21). Web pass found a directly relevant recurrent-MoE recipe, LOOM: bounded recurrent residual updates/input embedding reinjection address state drift, and per-loop routers/loop residual address expert repetition. Its gains are architectural/training-run results, not a safe checkpoint-only adjustment; rank as post-coherence experiment. Source: arXiv:2610.01153.
- New post-coherence Engram low-bit lead (S20): four-bit tables reportedly preserve >99% of table-added validation-loss gain in tested model families and trade memory for small PPL degradation in reported large models. It warrants an exact D640 table-format/QAT/export canary, not a live model change. Official repo S21 is Apache-2.0 but README describes demo as illustrative/mocked and repository page shows only four commits at access; not a plug-in trainer.
- Muon scaling paper (S19) reinforces that optimizer substitutions depend on decay and update scaling; optimizer state compatibility makes mid-run change unsafe. No new safe a-option; maintain seq512 cooldown resume as provisional candidate.
- Searches: new 5-query round logged; 4 pages opened from it (arXiv LOOM, Muon, low-bit Engram; official Engram repo). One query-group row's S-id annotation is clarified by the separate S21 source row. Prior cumulative searches: pass1 six groups plus this pass's multi-query batch; final rounds absent.
- Conclusions changed: (c) now includes low-bit Engram as a concrete memory/perplexity tradeoff and LOOM as an architecture-level recurrent-MoE candidate; neither overturns (a) resume recommendation. No result validates changing a currently training checkpoint's recurrence/router implementation.
- Implementation audit: trainer has `--seq-len` and `--grad-accum`; no `--perf-coalesce` argument. Exact coalesce 1 remains conditional on lead's live patch accepting it. No code edit because this research lane ranks and documents existing supported seq512 capability; D640's live run remains untouched. Existing recorded CPU continuation smoke supports the config, while current SFT test only validates execution recorder (6 passed), not full KD.
- Milestones still not fired: M1/M2 unavailable under explicit Tensor64-only write scope; no external lane, Web queue, Agent Mail or Beads writes made. Native thread goal remains active.
- Open: numeric D640 ceiling/heldout prompt completion; full D640 top1 KD smoke path; exact live patch flag acceptance; duplicate/exposure audit; source saturation on router/Engram LR, curriculum, averaging and teacher-scored data.

## Pass 3
- New search round: six distinct queries covering recurrent-MoE divergence, recurrence capabilities, stabilized loop feedback, iso-depth recurrence scaling/truncated BPTT, sequence-length curriculum, and teacher response completeness. Six primary arXiv sources opened/saved S22-S27; total sources S01-S27 (27). Query rows saved in SEARCHES.tsv.
- New recurrent findings materially deepen (c): looped MoE scaling appears connected to per-loop expert routing divergence; recurrence gains may help reasoning while hurting knowledge; recurrence assessment must test variable inference depth and knowledge+reasoning separately; matched-FLOP scaling shows raw loss can overstate recurrence value and truncated BPTT worsens recurrence-equivalence. RLT is a newly published, no-extra-parameter feedback-stability candidate. None is a live resume patch.
- Curriculum result is implementation-level: variable sequence length and document-bucket sampling alter cost/effective attention; this is not a reason to refactor or remix D640's active data pipeline. Seq512 remains the simpler in-run response to late-position CE degradation.
- Teacher-scored VLM distillation warns that teacher completeness/reliability can matter and OPD can inherit failures; only an analogy for the existing D640 text KD filter design. Direct D640 score comparisons remain necessary.
- Topic checklist appended to GOAL.md: recurrence, curriculum, KD and launch readiness at deep; all remain unsaturated. No two consecutive passes with unchanged conclusions and no three final ≥5-query rounds.
- This pass increases source count and adds conclusion-changing recurrence candidates, so no stopping rule met. M1/M2 remain unfired; external writes prohibited by user's Tensor64-only boundary. Thread native goal stays active.
