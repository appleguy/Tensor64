# Subset-vocabulary healing result

## Delivered

- Added a byte-window alignment classifier with aligned/unaligned NLL contributions and the shared T0/T1/T2 evaluator.
- Added a streaming FP16 final-state cache writer. P1 stores the full-softmax first-piece pushforward only for aligned rows; shards retain mapped-mass values and row/window metadata.
- Added train/eval split-pinned cache provenance with source-file hashes and per-document text hashes. Training rejects official Stage A/B/panel64 IDs; resume compares source IDs and hashes against the active cache.
- Added deterministic, resumable T1 head training and paired A/B head-only continuation. B adds healed-head KD on unaligned rows; the harness rejects held-out document-ID or content-hash overlap with T1/A/B training provenance.
- Cache manifests, initial tables, healed targets, checkpoints, evaluation/alignment reports, and paired outputs use exclusive creation and refuse existing paths.
- Added a deferred T2 input-embedding trainer through frozen-backbone input gradients, with checkpoint/pause support and a qualification-report check in its CLI.
- Added a tiny Nemotron-H Mamba-2/MoE/attention input-gradient qualification. The optional CUDA path exposes routed NF4 expert projections as bitsandbytes `Linear4bit` modules.
- Added a 30B memory plan and Windows/WRX instructions.

## Verified

- CPU unit tests: `3 passed` using the shared NVM Python environment after the reviewer fixes. They cover tokenizer alignment, cache sharding, row-class NLL accounting, split rejection, provenance-bound resume, no-overwrite behavior, Dory adapter input-gradient equivalence on a tiny fake model, T1 checkpoint/resume, T2 input gradients, paired A/B setup, and held-out evaluation output.
- CPU block qualification passed on Transformers 5.20.2 and PyTorch 2.16.0.dev20261022. Mamba-2 used the pure-PyTorch fallback because `causal_conv1d` and `mamba_ssm` were absent. All three blocks returned finite outputs and finite nonzero input gradients.
- Stage A alignment-only run: 391 windows, 372,587 bytes, 99,879 student rows, 85,693 teacher rows, 85,418 aligned rows, and 14,461 unaligned rows. Student-row alignment is 85.52%; teacher-boundary retention is 99.68%.
- Historical Dory 1.0 4B HOST smoke used Stage A evaluation documents for both T1 training and evaluation. Its split is **invalid for held-out evaluation**. The original three-thread, nice-10, no-backbone-backward mechanics and measurements remain in [the smoke report](dory_cpu_smoke.json), now marked `invalid_for_held_out_evaluation`; its T1/A/B metrics are not quality evidence.

The corrected panel count is 85,418 aligned and 14,461 unaligned out of 99,879 student rows: **85.52% aligned and 14.48% unaligned**. The independent whole-document compatibility check reports 85.15% student-end boundary coverage and 99.68% teacher-end retention. The classifier's context-byte boundary mask is the one the cache writer uses; keep its denominator and rule pinned in downstream comparisons. A 0.010 bits/byte global gain at 3.73 bytes/student-token and the corrected 14.48% unaligned share requires about 0.2577 bits per unaligned row.

## Not established in this run

- The saved CPU qualification artifact is [qualification_cpu.json](qualification_cpu.json) from this macOS seat. It qualifies only the local CPU implementation; it is not a Windows report and the T2 CLI rejects it by default.
- The historical Dory T1 smoke is split-contaminated and cannot be used for the Stage A 0.030 bits/byte screen; a valid full-panel T1 screen remains outstanding.
- No 30B model, GPU, or WRX machine was run as part of the reviewer fix. CUDA NF4 qualification, Windows behavior, 30B peak memory, throughput, and full-model input-gradient behavior remain unverified.
- The CPU tests and historical smoke establish mechanics only; they do not establish quality improvement.

The Dory smoke ran after the codesign lane confirmed a CPU-only exception. The WRX request file asks for the isolated tiny-block checks only; it excludes a 30B load or training job.
