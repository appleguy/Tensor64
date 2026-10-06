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

Falcon-H1-90M historical work and optimization ideas are retained as reference evidence. Do not interpret old Falcon handoffs or the former ~1.0 s/token Falcon target as the current project objective.

## Authoritative repository state and operating rules
- The only Tensor64 checkout on this Mac is /Volumes/NVM/AI Coding Projects/Tensor64 (macOS arm64). Do not create another clone or worktree.
- The only allowed branch is main, both upstream and locally. Do all ordinary work and commits directly on main, then push to origin/main.
- Before every repository operation (including inspection, builds, edits, tests, fetches, and Git mutations), run scripts/check_upstream_main_only.sh from this checkout. It must confirm that origin advertises exactly refs/heads/main, and that the current local branch and local branch refs are also only main. If the check cannot contact origin or finds any other branch, stop repository work until the state is resolved.
- Do not switch branches, create branches, or create worktrees. A subagent may use a temporary branch only when the user explicitly prioritizes that branch-based subtask; the assignment must require merging its work into main and deleting the temporary branch before the subagent wraps up. The single-checkout rule still applies.
- Historical handoffs and environment maps may describe older branches, priorities, or multiple checkouts. Treat them as historical only; `docs/REPOSITORY_WORKFLOW.md`, this file, and `docs/CURRENT_PROGRAM_STATUS.md` are authoritative.
- During long research, implementation, simulation, training, or physical-validation sessions, make frequent small commits and user-visible checkpoints. A useful commit may document a known limitation or incomplete experiment as long as that state is explicit and build/test expectations are clear.

## Verification before commits

Use verification appropriate to the files and subsystem changed. Documentation-only commits do not require running the legacy Falcon golden harness.

For changes that can affect the Falcon decoder, Falcon pack semantics, shared N64 kernels used by Falcon, or Falcon correctness, run this native golden command before committing:

```
cd benchmarks/n64 && cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_MAX_NEW=24 -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1 -I. falcon_decoder.c host_smol/main_falcon.c -lm -o native_falcon && T64_PACK=../../data/falcon-h1-tiny-90m-g64.t64f ./native_falcon
```

Expected text exactly: `Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17`

(In zsh, put flags in an array; do not quote them as one string.) Falcon experiments that drift from the baseline must remain default-OFF unless a new explicit contract replaces bit-exactness.

For co-design, telemetry, simulator, candidate-architecture, or training changes, run the narrowest relevant deterministic tests plus any repository-prescribed broader test before commit. Preserve raw measurements and provenance; never collapse physical, emulator, host, or simulated results into one category.

## Physical and simulator evidence discipline
- Physical-console measurements are the authority for physical timing and hardware behavior.
- Ares is useful for functional control-flow and emulator-counter studies but is not a calibrated substitute for physical N64 timing.
- Host measurements are not physical N64 measurements.
- Simulator predictions must identify the calibration source, measured feature domain, uncertainty / extrapolation status, and held-out validation where available.
- Preserve failed runs and surprising hardware behavior when they are informative.
- Do not tune the simulator merely to reproduce one workload. The objective is a reusable N64 model that can evaluate architectures that do not yet have runtime implementations or checkpoints.

## Historical Falcon status

Falcon-H1-90M is retained as a reference workload and bit-exact regression target. Notable historical gates include: fixed-point epilogue `c488897` default OFF because it diverges at token 15; vocab shortlist `60a76e6` default OFF because exactness was only established at K=25. New Falcon-specific optimization work is paused unless explicitly requested.
