# Agent instructions: Tensor64 N64 hardware/software/model co-design

## Current project priority

**Active goal:** characterize the physical Nintendo 64 + Expansion Pak + SummerCart64 deeply enough to co-design a language-model architecture, tensor layout, kernels, and execution schedule around the actual machine.

The current program is **not** primarily a Falcon-H1-90M optimization effort. Falcon remains a valuable calibrated workload, correctness oracle, and source of reusable runtime/kernels, but additional Falcon-specific latency optimization is **paused unless the user explicitly reactivates it**.

## Mandatory N64 research skills for hardware and architecture audits

When auditing PI/RDRAM/RSP/SummerCart64 performance, model co-design, memory systems or physical measurements, explicitly **load and follow** `.agents/skills/n64-reference-research/SKILL.md`, `.agents/skills/codesign-provenance/SKILL.md`, and `.agents/skills/physical-evidence/SKILL.md`. The local expanded source-of-truth research corpus is `/Volumes/NVM/n64-research` (not the smaller historical Tensor64 index). Read its `AGENTS.md`, `n64-reference/RESEARCH_MAP.md`, `skills/README.md`, and `skills/n64-corpus-navigation/SKILL.md` before trusting secondary summaries. Select and read only the pertinent specialized skills in `/Volumes/NVM/n64-research/skills/`, especially `n64-pi-dma-analysis`, `n64-rdram-and-ri`, `n64-cache-and-dma-coherency`, `n64-rsp-and-sp-dma`, `n64-summercart64`, `n64-physical-measurement`, `n64-cartridge-streaming-engram`, and `tensor64-codesign` for this red-team work. Record primary-source locators and distinguish physical-console measurements, simulations, emulator behavior, and projected performance. Do not upload, publish or copy private/restricted source files into this repository. These instructions apply immediately to any in-progress audit that reads AGENTS.md, without restarting inference or the agent.

The highest-priority work is now:

1. collect high-quality physical telemetry for CPU, RSP, PI, SP DMA, RDRAM/RI, caches, synchronization, contention, alignment, queueing, and overlap;
2. turn those measurements into a calibrated hardware/software co-design simulator with explicit uncertainty and held-out validation;
3. define and simulate N64-native candidate model architectures, including prospective architectures for which no trained checkpoint exists yet;
4. implement performance probes / synthetic execution plans for promising candidates before training when that isolates hardware viability efficiently;
5. train small candidate models and run common evaluations to measure quality, scaling behavior, and architecture tradeoffs;
6. use the combined physical-performance and training-quality evidence to choose what Tensor64 should become.

See `docs/USER_REQUIREMENTS.md` for authoritative User and Owner Requirements (1-2 tok/s high-quality target, maximizing SummerCart64 cartridge capacity up to 64MB-512MB, exploring multiple architectures, and Colibri systems inspiration). See `docs/CURRENT_PROGRAM_STATUS.md` for the authoritative current phase, evidence priorities, and near-term decision loop. See `docs/PHYSICAL_N64_BENCHMARK_LADDER.md` for the physical measurement program.

## Pick a portfolio lane before starting

Before taking an unassigned task, read [`docs/PORTFOLIO_LANES.md`](docs/PORTFOLIO_LANES.md) and choose one primary lane for the working session:

- **H — Hardware & Execution** (Physical N64 console, SummerCart64, RSP microcode, kernels)
- **C — Co-design & Validation** (Simulator fidelity, telemetry binding, held-out validation)
- **M — Models & Quality** (Model geometry, tokenizer, WRX80 training, evaluations)
- **X — Agent & Project Systems** (Routing, handoffs, contract tests, CI, documentation)

The portfolio lane is a coarse ownership/routing choice. For active steering, active owners, live GPU queues, and recent hardware progress, consult the authoritative live cursor in [`docs/research_notes/2026-10-13_principal_architect_cursor.md`](docs/research_notes/2026-10-13_principal_architect_cursor.md) and [`docs/research_notes/ULTRA_DECISION_LEDGER.md`](docs/research_notes/ULTRA_DECISION_LEDGER.md) alongside the foundational dependency graph in `docs/CODESIGN_EXECUTION_CURSOR.md`. Always check active ownership boundaries before touching shared resources: physical console access requires the SC64 lock, and WRX80 training requires queue admission and respecting the 20 GiB E: reserve floor.

Falcon-H1-90M historical work and optimization ideas are retained as reference evidence. Do not interpret old Falcon handoffs or the former ~1.0 s/token Falcon target as the current project objective.

## Authoritative repository state and operating rules
- The canonical Tensor64 checkout on this Mac is /Volumes/NVM/AI Coding Projects/Tensor64 (macOS arm64); ordinary work and pushes target main. Do not create extra clones. Create a worktree only for an assigned task, as a leased agent worktree (next item).
- Default guard policy remains **main-only** locally and remotely. Extra branches exist only as **leased agent worktrees** (owner approved 2026-10-22 ~9:3x PDT; process: z-agent `docs/specs/MULTI_WORKTREE_PROCESS_20261022.md`): branch `agent/<lane>-<task>` in a linked worktree at `/Volumes/NVM/AI Agent Runtime/worktrees/Tensor64-<lane>-<task>-<YYYYMMDD>` (git-flow), locked with one lease line, `git worktree lock --reason "lease owner=<lane> task=<id> by=<agent|thread> lead=<lane> base=<sha> created=<ISO8601+offset> expires=<ISO8601+offset> state=<active|blocked>"` (`wt new` writes it; `wt touch` renews it). A local or origin branch without a lease fails the guard for every lane. The daily Tensor64 consolidation pass (adopt, finish, integrate or rescue leftover worktrees) belongs to t64-training (owner 2026-10-22: "maybe this should be the responsibility of the cheaper training lead agent"); each lease's own Lead adopts its items first.
- Before each repository unit, run `scripts/check_upstream_main_only.sh` in the checkout you work in. On main (canonical checkout only) it confirms every other branch is leased (an expired lease only warns there). In a leased worktree it checks only that checkout: its lease is live, the lease `base` is an ancestor of HEAD, and tracked files are clean; pushes to main, unpushed canonical commits and other checkouts' edits do not block it. It is a *unit-start* gate because source edits temporarily make the tree dirty. If it cannot contact origin, or the check fails, stop. Console sessions run it once at session start and pin helpers (203ef3d); never hold the SC64 lock for git work.
- The canonical main checkout may have unpushed, linear integration commits. An agent branch reaches main only by rebase onto origin/main, the repository checks, review by the lease's Lead, and a fast-forward (`wt integrate`); then its branch and worktree are removed.
- A temporary agent branch must be reconciled back into main and retired after its outstanding work (including any stash) is reviewed. Do not merge or delete unrelated worktrees, captured physical evidence, or generated artifacts.
- Historical handoffs and environment maps may describe older branches, priorities, or multiple checkouts. Treat them as historical only; `docs/REPOSITORY_WORKFLOW.md`, this file, and `docs/CURRENT_PROGRAM_STATUS.md` are authoritative.
- During long research, implementation, simulation, training, or physical-validation sessions, make frequent small commits and user-visible checkpoints. A useful commit may document a known limitation or incomplete experiment as long as that state is explicit and build/test expectations are clear.

## Verification before commits

Use verification appropriate to the files and subsystem changed. Run the narrowest relevant deterministic tests plus any repository-prescribed broader test before commit. Preserve raw measurements and provenance; never collapse physical, emulator, host, or simulated results into one category.

The historical Falcon exact-output / exact-pack checks are **deprecated as repository-wide gates**. They remain available under `scripts/ci/` only for explicitly requested Falcon regression work. New model architectures, quantization contracts, layouts, kernels, and training experiments are allowed to differ intentionally from Falcon and must be judged by their own numerical contract, model-quality evaluations, and physical-performance evidence.

Do not require byte-identical or token-identical Falcon output before committing unrelated telemetry, simulator, architecture, training, or shared-kernel work. If a task explicitly intends to preserve Falcon behavior, run the Falcon regression utility as an additional task-local check and report that scope clearly.

## SC64 hardware locking & reliable software reset protocol

Shared physical N64 hardware operations (SummerCart64 over USB/FTDI) MUST adhere to [`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`](docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md):
1. **Unified Session Manager (`scripts/sc64_lock.py`):** Wrap all console operations in `with sc64_session(...):`. This acquires the shared lock with bounded queueing (`wait_timeout`), verifies serial port accessibility and cart responsiveness, enforces a watchdog `hold_timeout`, and on exit, exception, or signal uploads the digest-pinned idle ROM when available (otherwise it issues the legacy AUX reboot). The park ROM disables VI scanout; AUX reboot alone restarts the ROM still staged in Cartridge SDRAM.
2. **Guest Crash Resiliency (`benchmarks/n64/crash_recovery.c`):** Every benchmark ROM entrypoint (`main()`) must invoke `t64_crash_recovery_install();` as its very first executable line and link `crash_recovery.o` + `sc64aux.o`. If an unhandled CPU exception occurs, the handler logs diagnostic output over USB, enters a bounded 8-second AUX polling window, and automatically executes `sc64aux_reboot()`, preventing the console from ever deadlocking on an unserviced crash loop.
3. **Console Reset Utility (`scripts/sc64_console_reset.py`):** When recovering a console or verifying responsiveness, use `python3 scripts/sc64_console_reset.py` to acquire the lock, issue an AUX reboot, verify cart recovery, and upload the pinned park ROM unless `--no-park` or `T64_SC64_TEARDOWN_PARK=0` is set.

## Private asset storage after Git history rewrite

Historical and new physical SC64 measurements and codesign results live
outside Git at `/Volumes/NVM/Tensor64-Private`. The legacy
`benchmarks/n64/results/physical-sc64` and `codesign/results` paths are
ignored symlinks to Mac-owned private working trees. Never stage them or
reintroduce old pre-rewrite commits. Read
`docs/PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md` before changing asset paths,
archiving, Git history, or cross-host access. WRX80 inference is Windows-native;
Mac Pro owns repository and physical-console tools.

## Physical and simulator evidence discipline
- Physical-console measurements are the authority for physical timing and hardware behavior.
- Ares is useful for functional control-flow and emulator-counter studies but is not a calibrated substitute for physical N64 timing.
- Host measurements are not physical N64 measurements.
- Simulator predictions must identify the calibration source, measured feature domain, uncertainty / extrapolation status, and held-out validation where available.
- Preserve failed runs and surprising hardware behavior when they are informative.
- Do not tune the simulator merely to reproduce one workload. The objective is a reusable N64 model that can evaluate architectures that do not yet have runtime implementations or checkpoints.

## Historical Falcon status

Falcon-H1-90M is retained as a reference workload and optional historical bit-exact regression oracle. Notable historical gates include: fixed-point epilogue `c488897` default OFF because it diverges at token 15; vocab shortlist `60a76e6` default OFF because exactness was only established at K=25. New Falcon-specific optimization work is paused unless explicitly requested.

## Dirty or busy canonical checkout (shared z-agent rule)
- Canonical checkout is for single-agent work on `main`. If `git status` shows files you did not touch, or `main` is ahead of origin with commits that are not yours, do not clean, reset, rebase or stash them: make a leased worktree with `python3 /Volumes/NVM/AI_Coding_Projects/zagent/ops/fleet/wt.py --repo <this repo> new ...` (NOT the Homebrew `wt`, which is a different tool), and land with `wt.py integrate`. Process: z-agent `docs/specs/MULTI_WORKTREE_PROCESS_20261022.md`; git-flow paths.
- In canonical, commit only your own paths (`git add <paths>`, never `commit -a`); re-check `git status` and `git log @{u}..` right before committing and pushing.
- Renew leases with `wt.py touch`, finish with `wt.py integrate`, and remove the worktree; the daily checkout audit reports strays and the dirty/ahead trend.

vault-write-scope: Keep large training data, including `working/t64-corpus`, and artifacts directly needed to process it on Vault; store all other Tensor64 assets under the physical `/Volumes/NVM/Tensor64-Private` root.
