# CDB3 10B fixed-set review

Reviewed 2026-10-23 03:00 PDT by t64-codesign. Evidence category: MEASURED-HOST-GPU; no physical N64 timing claim.

The registered G2 component passes. The completed 10B checkpoint scores general NLL **2.8097**, versus the seed1996 650M baseline **3.0990**: delta **−0.2893**, meeting the frozen **−0.0158** threshold. This is the long-run comparison, not the A2 matched3B architecture control. Adoption remains pending paired MC600 and verification of the completed training run's zero-nonfinite condition.

Raw evidence inspected in `/Volumes/NVM/Tensor64-Private/working/training_panel/evidence_20261022/cdb3long10b_fixedset/`: `check.json`, `g2val.json`, `receipt.json`, `admission.json`, `progress.json`, and `RECONSTRUCTION.md`. The host reports matching WRX/Mac digests for all18 exported files. No checkpoint is included in this export.

| Evaluation | Seed / sequences | General | Simplewiki | Facts | Outcome |
|---|---|---:|---:|---:|---|
| Reproduce final training validation | 1996 /64 | 2.8523 | 2.5946 | 0.6435 | PASS, max_abs_diff0 |
| Registered fixed set | 1996 /1024 | 2.8097 | 2.5754 | 0.6401 | Finite; G2 threshold met |

Both JSON rows identify QAT enabled and checkpoint SHA256 `7371e157c5fea87b2ad101a4dc4116ceec805e2913affed36996666a856179d9`. Checkpoint step76294 represents10,000,007,168 tokens. The check phase took166.2s and fixed-set phase101.3s; both command RCs0. Watched wall time274s, peak sampled GPU1 memory7502MiB. These are evaluator measurements, not training throughput.

Provenance limits: the original training directory lacked `receipt.json`. WRX made an explicitly reconstructed shadow using copies of original metadata/progress/contract and a hard link to the original checkpoint; check64 exactly reproduces the final logged values, but does not retroactively create an original receipt. Evaluator repo was at546df75 with dirty changes preserved; receipt pins evaluator, trainer, interpreter, tokenizer and data hashes rather than claiming a clean current checkout. The supervisor's RC1 occurred only during final metadata processing after both successful evaluations; metadata was repaired without rerunning scores. The original run/checkpoint stayed untouched.

The frozen general prediction was2.86 with band[2.81,2.93]. The reported2.8097 lies just below the lower bound by0.0003: record a prediction-band miss at reported precision, without widening the band. The measured training mix follows the preregistered exposure plan; do not interpret the result as an isolated architecture or pure token-count causal effect.

At initial review MC600 was pending. The update below supersedes that missing-gate status. Finite evaluation rows alone do not establish zero nonfinite over the entire training run. No adoption or hardware export is authorized by this note.

## Paired MC600 update, 2026-10-23

Raw evidence inspected in Private `working/training_panel/evidence_20261023/cdb3_long10b_mc600_20261023/`: paired JSON, baseline/candidate result JSON, admission records and item JSONs. The current manifest verifies20/20 files (host message described19). Both models have identical architecture and837,255,680 parameters; baseline step4960 SHA256 `ab3ad82af55843e4e9b6befbc2a08eda3bbfedf132da3732ec3c3bc9cc597437`, candidate step76294 with the10B hash above. Matching evaluator/tokenizer/items/freeform hashes and token normalization were checked in both admissions. Both chat and plain have600 unique IDs in identical order with identical category/choice-count/answer identity fields. WRX reports stale T: fixtures were excluded. The existing paired script ran4,000 bootstrap reps, seed0, in a visible Mac pane, RC0.

| Metric | Baseline | Candidate | Delta | Paired95% CI |
|---|---:|---:|---:|---|
| Primary chat normalized | .288333 | .328333 | +.040000 | [.008333,.071667] |
| Chat sum | .378333 | .410000 | +.031667 | [.000000,.061667] |
| Plain normalized | .280000 | .326667 | +.046667 | [.015000,.078333] |
| Plain sum | .361667 | .411667 | +.050000 | [.015000,.083333] |

The frozen MC600 gate passes: primary chat normalized accuracy improves, with its paired CI above zero. This supports the candidate on the registered fixture; it does not establish broad generalization. G2 and MC600 are both satisfied.

## Full-run evidence update

The expanded export now verifies46/46 files. `training/TRAINING_EVIDENCE.md`, recovered trainer and raw CUDA receipt/log were inspected. The original run completedRC0;1,529 progress records have strictly increasing steps and finite recorded values,1,525 include finite loss/gradient norm, and no logged nonfinite/tripwire marker was found. However, recovered trainer lines981–991 do not assert per-step loss/gradient finiteness and do not pass `error_if_nonfinite` to clipping. Sampled finite logs cannot establish zero nonfinite values at all optimizer steps. Resume/source lineage is reconstructed, with no launch-attested source/initial-state manifest.

Consequently, the registered zero-nonfinite condition remains unproven and **final adoption is not signed off under the frozen rule**. This is an evidence limitation, not an observed model-quality failure. Another scoring run or instrumentation added now cannot recover missing historical step evidence; no retrain is requested by this review. See Private `working/training_panel/evidence_20261023/CDB3_LONG10B_ADOPTION_REVIEW.md` for the audit receipt.

The same expanded bundle contains raw CUDA regression output: restore-optimizer2.435s and reset-optimizer2.036s, bothPASS, wrapperRC0/10.0436s, pinned test source atfa4d37e0. This supports the tiny CUDA resume-memory regression. It does not measure production VRAM savings or authorize restarting protected GPU0.
