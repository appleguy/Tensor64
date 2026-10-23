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

Next gate: the existing private `a2_seed1997_20261022/MC600_TASK.md` packet specifies candidate evaluation and paired comparison to the original650M seed1996 checkpoint. Verify exact baseline checkpoint/fixtures and item alignment before using it; never substitute the3B dense arm. No MC600 result was available at this review. Finite evaluation rows alone do not establish zero nonfinite over the entire training run. No adoption or hardware export is authorized by this note.
