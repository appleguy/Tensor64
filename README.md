# Tensor64

Research and engineering project for a genuinely useful, extremely small modern language model that performs inference on Nintendo 64 hardware.

## Current phase

**Phase 0: architecture selection.** The project begins by studying modern tiny-model families and the N64's compute, memory, and storage hierarchy. A production inference runtime is intentionally out of scope until the architecture study produces a defensible target.

## Project record

- [Project brief](docs/PROJECT_BRIEF.md) — the initial mission, requirements, and decision gate.
- [Research log](docs/RESEARCH_LOG.md) — dated hypotheses, findings, and outstanding evidence.
- [Phase 0 first report](docs/PHASE0_FIRST_REPORT.md) — current evidence, cost estimates, and next experiments.
- `docs/research/model_configs/` — pinned Hugging Face revisions and downloaded configs.
- `docs/research/` — source-backed research notes and experiment records.

## Status

The GitHub repository is private. No architecture or inference runtime has been selected. Ares is installed natively on the M2 Ultra Mac Pro. The official libdragon MIPS toolchain is built natively for macOS/arm64; libdragon SDK integration and the first ROM-level microbenchmarks are next. No x86 container is used for benchmark results.
