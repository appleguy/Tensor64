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
