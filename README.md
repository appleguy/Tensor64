# Tensor64

Research and engineering project for a genuinely useful, extremely small modern language model that performs inference on Nintendo 64 hardware.

## Current phase

**Physical telemetry + hardware/model co-design phase.** The active program is to characterize the real N64 + Expansion Pak + SummerCart64, calibrate and validate a reusable co-design simulator, define prospective N64-native model architectures, test their execution shapes even before checkpoints exist, and begin training/evaluating candidate models so quality and hardware cost can be optimized together.

Falcon-H1-90M and the earlier pretrained-checkpoint work are preserved as reference workloads and historical evidence, not the current optimization target. Falcon-specific latency work is paused. Its exact-output and exact-pack regression checks are deprecated as repository-wide gates and remain available only for explicitly requested Falcon regression work. Emulator timing remains separate from physical-console performance.

See [current program status](docs/CURRENT_PROGRAM_STATUS.md) for the authoritative priority order.

## Repository workflow

The single local checkout is /Volumes/NVM/AI Coding Projects/Tensor64. All ordinary work happens on main; upstream and local repositories must contain no other branches. Start each repository operation with scripts/check_upstream_main_only.sh. See docs/REPOSITORY_WORKFLOW.md for the checkout, branch, preflight, and subagent exception rules.

## Project record

- [Project brief](docs/PROJECT_BRIEF.md) — the initial mission, requirements, and decision gate.
- [Research log](docs/RESEARCH_LOG.md) — dated hypotheses, findings, and outstanding evidence.
- [z-archive data integration](docs/research_notes/2026-10-21_zarchive_integration_v1.md) — archive identities, OCR enrichment, FTS, and provenance mapping.
- [Phase 0 first report](docs/PHASE0_FIRST_REPORT.md) — current evidence, cost estimates, and next experiments.
- [Phase 0 decision memo](docs/PHASE0_DECISION_MEMO.md) — current shortlist decision and the next measurement gate.
- [Pretrained-checkpoint benchmark report](docs/PRETRAINED_MODEL_BENCHMARKS_2026-10-01.md) — native-Mac results and N64 evidence for the official SmolLM2 checkpoint.
- [SmolLM2 layer-0 block report](benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.md) — direct Ares-to-host-oracle comparison for a real checkpoint block.
- [Historical cloud-agent handoff packet](docs/CLOUD_HANDOFF_2026-10-02.md) — archived transition notes; current repository policy is in docs/REPOSITORY_WORKFLOW.md.
- `docs/research/model_configs/` — pinned Hugging Face revisions and downloaded configs.
- `docs/research/` — source-backed research notes and experiment records.

## Status

The GitHub repository is private. No architecture or inference runtime has been selected. Native macOS/arm64 libdragon integration is complete. The benchmark ROM has matched INT8 and packed INT4 GEMV paths across six shapes; the latest packed run has 30 shape/pattern checks with zero mismatches against an independent int64 oracle. In Ares v148, packed INT4 RSP invocation is 2.08×–3.04× slower than same-run widened-INT8 RSP despite transferring half as many weight bytes. The corrected 8K head comparison uses 32 commands of 256 rows for both formats, with a 2.97× INT4/INT8 ratio. These are guest-counter emulator measurements, not physical N64 calibration.

The per-row-scale reference is captured on two FFN shapes, with a follow-up separating scale/bias epilogue loops, output checksum scans, and timed RSP cache-alias invalidations. All 10 CPU INT4, RSP INT4, and RSP INT8 dot cases match independent int64 oracles; CPU/RSP INT4 scaled outputs match, and eight ties-to-even cases pass. RSP INT4 complete-path time is 2.32×/2.54× the widened-INT8 control on expansion/contraction. The FP32 epilogue loop is about 5.3%/0.94% of those INT4 paths; it includes operand loads and output stores, and the invalidations are not established as necessary because these buffers are uncached. See the [component-separated report](benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-scaled-row-components-8m-2026-09-30.md).

The width-128 SwiGLU reference now runs on both 4 MiB and 8 MiB Ares configurations. Both have zero dot mismatches and pass all eight explicit RNE checks. Complete INT4 path time is 2.18× widened INT8 in both configurations; the three FP32 epilogue loops are 4.31% of INT4 and 9.65% of widened INT8 in the 8 MiB run. The reports call out the favorable synthetic INT8 fixture, unobserved activation edge cases, and the distinction between per-format payload and benchmark's simultaneous allocations. See the [8 MiB report](benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.md) and [4 MiB report](benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.md). These are emulator counters, not physical N64 performance or model-quality results.

The matched miniature favors short-convolution + periodic GQA across three paired seeds on validation and held-out test. Fixed per-row weight-only INT8/INT4 checks preserve that ordering; INT8 is near-lossless in the FP32-compute retention check, while INT4 adds about 0.04 nats/token. The scalar-CPU hybrid decoder generates 100 tokens for fixed, pretokenized 3-, 8-, and 16-word fixtures under Ares at 4 MiB; all 300 output IDs exactly match the same-pack host reference. The 3-word case also matches at 8 MiB. New captures compare all 8,192 logits at output ordinals 0, 49, and 99 for every prompt length; all four runs match top-two IDs, with observed maximum absolute error from 9.85e-7 to 3.82e-6 (no predeclared numeric tolerance). A separate same-runtime A→B→A capture matches every output and selected vector after reset, accepts requests exactly filling 128 tokens, and rejects over-limit input without changing checked buffers. These are emulator results, not physical performance or arbitrary prompt support. The diagnostic lifecycle ROM has additional static storage; full-vector logging also affects heap snapshots. Next is measured full-decoder RSP projection against a dense-GQA control. No final architecture or inference runtime has been selected; physical N64+SummerCart64 calibration remains open.

Latest numerical-boundary captures: [4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-4m-2026-10-01.md), [8 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-8m-2026-10-01.md).

Latest one-format pack residency captures: [4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-4m-2026-10-01.md), [8 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-8m-2026-10-01.md).

Latest fixed-prompt decoder captures: [3 words, 4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-4m-2026-10-01.md), [3 words, 8 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8m-2026-10-01.md), [8 words, 4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8word-4m-2026-10-01.md), and [16 words, 4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-16word-4m-2026-10-01.md).

Selected full-logit captures: [3 words, 4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-3word-4m-2026-10-01.md), [3 words, 8 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-3word-8m-2026-10-01.md), [8 words, 4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-8word-4m-2026-10-01.md), and [16 words, 4 MiB](benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-16word-4m-2026-10-01.md).

Latest reset/replay and context-boundary capture: [A→B→A lifecycle report](benchmarks/n64/results/ares-v148-native-macos-arm64-model-lifecycle-hybrid-seed42-3word-boundary-2026-10-01.md).

The [4 MiB trace report](benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-traces-4m-post-fix-2026-10-01.md) and [8 MiB trace report](benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-traces-8m-post-fix-2026-10-01.md) preserve the raw logs, exact ROM, and trace payload.
