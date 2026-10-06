# Agent instructions: Tensor64 N64 hardware/software/model co-design

## Current project priority

**Active goal:** characterize the physical Nintendo 64 + Expansion Pak + SummerCart64 deeply enough to co-design a language-model architecture, tensor layout, kernels, and execution schedule around the actual machine.

The current program is **not** primarily a Falcon-H1-90M optimization effort. Falcon remains a valuable calibrated workload, correctness oracle, and source of reusable runtime/kernels, but additional Falcon-specific latency optimization is **paused unless the user explicitly reactivates it**.

The highest-priority work is now:

1. collect high-quality physical telemetry for CPU, RSP, PI, SP DMA, RDRAM/RI, caches, synchronization, contention, alignment, queueing, and overlap;
2. turn those measurements into a calibrated hardware/software co-design simulator with explicit uncertainty and held-out validation;
3. define and simulate N64-native candidate model architectures, including prospective architectures for which no trained checkpoint exists yet;
4. implement performance probes / synthetic execution plans for promising candidates before training when that isolates hardware viability efficiently;
5. train small candidate models and run common evaluations to measure quality, scaling behavior, and architecture tradeoffs;
6. use the combined physical-performance and training-quality evidence to choose what Tensor64 should become.

See `docs/CURRENT_PROGRAM_STATUS.md` for the authoritative current phase, evidence priorities, and near-term decision loop. See `docs/PHYSICAL_N64_BENCHMARK_LADDER.md` for the physical measurement program.

## Pick a portfolio lane before starting

Before taking an unassigned task, read [`docs/PORTFOLIO_LANES.md`](docs/PORTFOLIO_LANES.md) and choose one primary lane for the working session:

- **H — Hardware & Execution**
- **C — Co-design & Validation**
- **M — Models & Quality**
- **X — Agent & Project Systems**

The portfolio lane is a coarse ownership/routing choice; the Uxx work units in `docs/CODESIGN_EXECUTION_CURSOR.md` remain the dependency and serialization authority. Report the chosen lane in the first user-visible work update and avoid opportunistic lane-hopping unless a small cross-lane edit is required to finish the current increment.

Falcon-H1-90M historical work and optimization ideas are retained as reference evidence. Do not interpret old Falcon handoffs or the former ~1.0 s/token Falcon target as the current project objective.

## Authoritative repository state and operating rules
- The only Tensor64 checkout on this Mac is /Volumes/NVM/AI Coding Projects/Tensor64 (macOS arm64). Do not create another clone or worktree.
- The only allowed branch is main, both upstream and locally. Do all ordinary work and commits directly on main, then push to origin/main.
- Before every repository operation (including inspection, builds, edits, tests, fetches, and Git mutations), run scripts/check_upstream_main_only.sh from this checkout. It must confirm that origin advertises exactly refs/heads/main, and that the current local branch and local branch refs are also only main. If the check cannot contact origin or finds any other branch, stop repository work until the state is resolved.
- Do not switch branches, create branches, or create worktrees. A subagent may use a temporary branch only when the user explicitly prioritizes that branch-based subtask; the assignment must require merging its work into main and deleting the temporary branch before the subagent wraps up. The single-checkout rule still applies.
- Historical handoffs and environment maps may describe older branches, priorities, or multiple checkouts. Treat them as historical only; `docs/REPOSITORY_WORKFLOW.md`, this file, and `docs/CURRENT_PROGRAM_STATUS.md` are authoritative.
- During long research, implementation, simulation, training, or physical-validation sessions, make frequent small commits and user-visible checkpoints. A useful commit may document a known limitation or incomplete experiment as long as that state is explicit and build/test expectations are clear.

## Verification before commits

Use verification appropriate to the files and subsystem changed. Run the narrowest relevant deterministic tests plus any repository-prescribed broader test before commit. Preserve raw measurements and provenance; never collapse physical, emulator, host, or simulated results into one category.

The historical Falcon exact-output / exact-pack checks are **deprecated as repository-wide gates**. They remain available under `scripts/ci/` only for explicitly requested Falcon regression work. New model architectures, quantization contracts, layouts, kernels, and training experiments are allowed to differ intentionally from Falcon and must be judged by their own numerical contract, model-quality evaluations, and physical-performance evidence.

Do not require byte-identical or token-identical Falcon output before committing unrelated telemetry, simulator, architecture, training, or shared-kernel work. If a task explicitly intends to preserve Falcon behavior, run the Falcon regression utility as an additional task-local check and report that scope clearly.

## Physical and simulator evidence discipline
- Physical-console measurements are the authority for physical timing and hardware behavior.
- Ares is useful for functional control-flow and emulator-counter studies but is not a calibrated substitute for physical N64 timing.
- Host measurements are not physical N64 measurements.
- Simulator predictions must identify the calibration source, measured feature domain, uncertainty / extrapolation status, and held-out validation where available.
- Preserve failed runs and surprising hardware behavior when they are informative.
- Do not tune the simulator merely to reproduce one workload. The objective is a reusable N64 model that can evaluate architectures that do not yet have runtime implementations or checkpoints.

## Historical Falcon status

Falcon-H1-90M is retained as a reference workload and optional historical bit-exact regression oracle. Notable historical gates include: fixed-point epilogue `c488897` default OFF because it diverges at token 15; vocab shortlist `60a76e6` default OFF because exactness was only established at K=25. New Falcon-specific optimization work is paused unless explicitly requested.
