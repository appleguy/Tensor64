# Subset-vocabulary healing result

## Delivered

- Added a byte-window alignment classifier with aligned/unaligned NLL contributions, plus the shared T0/T1/T2 evaluator.
- Added a streaming FP16 final-state cache writer. P1 stores the full-softmax first-piece pushforward only for aligned rows; cache shards retain mapped-mass values and row/window metadata.
- Added deterministic, resumable T1 head training; paired A/B head-only continuation starts both arms from the same T1 checkpoint; B adds healed-head KD only on unaligned rows. The harness reports paired per-document BPB, aligned/unaligned contributions, and a document-bootstrap interval, and rejects held-out document overlap with T1/A-B training provenance.
- Added a deferred T2 input-embedding trainer through frozen-backbone input gradients, with checkpoint/pause support and a qualification-report check in its CLI.
- Added a tiny Nemotron-H Mamba-2/MoE/attention input-gradient qualification. The optional CUDA path exposes the routed NF4 expert projections as bitsandbytes `Linear4bit` modules.
- Added a 30B memory plan and the Windows/WRX instructions and request.

## Verified

- CPU unit tests: `3 passed` using the shared NVM Python environment. They cover tokenizer alignment, cache sharding, row-class NLL accounting, Dory adapter input-gradient equivalence on a tiny fake model, T1 checkpoint/resume, one T2 optimizer step through an input-gradient adapter, paired A/B setup, and native/T0/T1/T2 evaluation output.
- CPU block qualification passed on Transformers 5.20.2 and PyTorch 2.16.0.dev20261022. Mamba-2 used the pure-PyTorch fallback because `causal_conv1d` and `mamba_ssm` were absent. All three blocks returned finite outputs and finite nonzero input gradients.
- Stage A alignment-only run: 391 windows, 372,587 bytes, 99,879 student rows, 85,693 teacher rows, 85,418 aligned student rows, and 14,461 unaligned rows. Student-row alignment is 85.52%; teacher-boundary retention is 99.68%.

The lane's earlier 14.31% unaligned-row figure differs from this byte-window implementation by 0.17 percentage points (about 170 rows). The independent whole-document compatibility check reports 85.15% student-end boundary coverage and 99.68% teacher-end retention. The classifier's context-byte boundary mask is the one the cache writer uses; keep its denominator and rule pinned in downstream comparisons. A 0.010 bits/byte global gain at 3.73 bytes/student-token and the measured 14.48% unaligned share requires about 0.258 bits per unaligned row.

## Not established in this run

- No Dory 4B model was loaded, so the requested three-step Dory smoke and any real-model T1 gap are outstanding.
- The saved CPU qualification artifact is [qualification_cpu.json](qualification_cpu.json) from this macOS seat. It qualifies only the local CPU implementation; it is not a Windows report and the T2 CLI rejects it by default.
- No 30B model, GPU, or WRX machine was run. The CUDA NF4 qualification, Windows behavior, 30B peak memory, throughput, and full-model input-gradient path remain unverified.
- The CPU tests establish mechanics on tiny random models; they do not establish quality improvement or pass the 0.030 bits/byte T1 screen.

The lane check-in records the Dory smoke as needing owner direction because the common-lane constraint prohibits a second heavy model load. The WRX request file asks for the isolated tiny-block checks only; it explicitly excludes a 30B load or training job.
