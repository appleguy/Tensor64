# Agent instructions: Tensor64 N64 hardware/software/model co-design

## Current project priority

**Focus since 2026-11-14 (owner):** model coherence and accuracy; plan `docs/research_notes/2026-11-14_model_quality_focus_plan.md`, Beads epic b-913l. Speed work continues in parallel.

**Active goal:** characterize the physical Nintendo 64 + Expansion Pak + SummerCart64 deeply enough to co-design a language-model architecture, tensor layout, kernels, and execution schedule around the actual machine.

The current program is **not** primarily a Falcon-H1-90M optimization effort. Falcon remains a valuable calibrated workload, correctness oracle, and source of reusable runtime/kernels, but additional Falcon-specific latency optimization is **paused unless the user explicitly reactivates it**.

## Tensor64 lead and independent reviews

**Run experiments only for open decisions.** Lead and ML must follow [Decisions before experiments](docs/TENSOR64_APM.md#decisions-before-experiments). Before committing resources and at every handoff, ask which plausible result would change the action. If none would, stop the plan and release the resources. Make any relevant uncertainty and reason to reopen discoverable.

**Required for substantive decisions.** Follow [Public state of the art first](docs/TENSOR64_APM.md#public-state-of-the-art-first). Start with current public research and authoritative implementations, cite the evidence, and use local tests to verify applicability. Explain departures.

Use the [Tensor64 APM project guide](docs/TENSOR64_APM.md) alongside the assigned role and the explicit task. It applies to all Tensor64 seats and project workers, including names beginning with `t64` or `tensor64`.

**Pick the class that fits your task.** Your brief's `CLASS:` line sets your base. If the task is a review or red team, load the `class-audit` skill as well; one decision answered from sources and our own evidence, `class-research`; a bounded operation with a clear check, `class-mechanical`. Otherwise `class-lane` (lasting lead or expert seats: `class-seat`). A class changes how you work, never what you are allowed to do.

At startup and handoff follow the [lead operating procedure](docs/TENSOR64_LEAD.md). Before relying on a consequential change, run complementary local or free-model reviews against a pinned snapshot. Use the [versioned prompts and review record](docs/lead-review/README.md). Ask separately for reproducible faults and architectural simplifications, verify each finding and carry open risks into the Reviews section of the briefing. Record any coverage gap. Preserve the current objective, pauses and single-writer ownership.

## Training task names

Use [the training name policy](docs/TRAINING_NAMES.md) for new runs, queue displays and handoffs. Lead with the plain-language title. Use `design.study.variant`, for example `r1-moe29.context.512-to-128`. Keep the design stable across recipe changes. Preserve existing machine identities. See `tools/training_names.py` for display aliases.

## Mandatory N64 research skills for hardware and architecture audits

For PI/RDRAM/RSP/SummerCart64 performance, co-design, memory or physical-measurement audits, load and follow `.agents/skills/{n64-reference-research,codesign-provenance,physical-evidence}/SKILL.md`, and use the corpus `~/NVM/workspaces/Tensor64/research/n64-research` (start at its `AGENTS.md` and `n64-reference/RESEARCH_MAP.md`). For RSP kernels, microcode larger than IMEM, or overlay and code-swap planning, load `.agents/skills/n64-rsp-imem-paging/SKILL.md` first: paging code and a calibrated cost model already exist. Skill search: the `skillret` `search_skills` tool. Record primary-source locators, keep physical, simulated, emulator and projected results distinct, and never copy private/restricted sources into this repo. Full skill list: `docs/AGENT_REFERENCE_DETAIL.md`.
## Pick a portfolio lane before starting

Before taking an unassigned task, read [`docs/PORTFOLIO_LANES.md`](docs/PORTFOLIO_LANES.md) and choose one primary lane for the working session:

- **H — Hardware & Execution** (Physical N64 console, SummerCart64, RSP microcode, kernels)
- **C — Co-design & Validation** (Simulator fidelity, telemetry binding, held-out validation)
- **M — Models & Quality** (Model geometry, tokenizer, WRX80 training, evaluations)
- **X — Agent & Project Systems** (Routing, handoffs, contract tests, CI, documentation)

The portfolio lane is a coarse ownership/routing choice. For current steering and recent hardware/model progress, read the lead cursors in the workspace (`/Users/tech/NVM/workspaces/Tensor64/lead/OPUS-CURSOR.md` and `lead/CURSOR.md`, outside this repo) and the newest dated notes in `docs/research_notes/` (as of 2026-12-01: `2026-12-01_pebble25_*`, `2026-12-01_console_boot_diagnosis.md`, `2026-12-02_onsite_console_run_sheet.md`). [`docs/research_notes/ULTRA_DECISION_LEDGER.md`](docs/research_notes/ULTRA_DECISION_LEDGER.md) records past decisions, and `docs/CODESIGN_EXECUTION_CURSOR.md` is the foundational dependency graph. `docs/research_notes/2026-10-13_principal_architect_cursor.md` is a historical t64-training cursor (last updated 2026-10-27), not the live one. Always check active ownership boundaries before touching shared resources: physical console access requires the SC64 lock, and WRX80 training requires queue admission and respecting the 20 GiB E: reserve floor.

Falcon-H1-90M historical work and optimization ideas are retained as reference evidence. Do not interpret old Falcon handoffs or the former ~1.0 s/token Falcon target as the current project objective.

## Authoritative repository state and operating rules
- **Workspace:** the Tensor64 workspace on this Mac Studio is `/Users/tech/NVM/workspaces/Tensor64`; the git repository is `/Users/tech/NVM/workspaces/Tensor64/repo` (workspace root `/Volumes/sNVM/workspaces/Tensor64` is the same tree via `~/NVM` -> `/Volumes/sNVM`).
- **One trunk:** work directly on `main`. No branches, worktrees, clones or stashes. Commit only your own paths with `lead/t64-commit -m "msg" -- <paths>`; team lanes land deliverables with `lead/t64-publish <lane>` (which commits into `repo/docs/research_notes/team/<lane>/`). Never push from a working session.
- **Host rule (owner 2026-12-01, amended):** the repository lives on the Mac Studio. The owner opened the Mac Pro (`mac.local`) for anything N64: SC64 console runs, the N64 toolchain at `/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain`, and heavy Tensor64 git. Heavy git (gc/repack/fsck --full/clone/bundle/filter-repo) never runs on the Studio, to protect its memory. On the Mac Pro never touch Gas City, LocalAI configs/services, launchd, or the signal-mac inference lane (port 18983). Other hosts still need an explicit owner OK.
- Main is the only long-lived branch locally and remotely.
- `scripts/check_upstream_main_only.sh` is an optional status check (it contacts origin and reports any branch other than main), not a gate: run it when you want to see the state; a failure or an unreachable origin never stops work. Console sessions pin helpers (203ef3d); never hold the SC64 lock for git work.
- The canonical main checkout may have unpushed, linear commits from several agents; commit only your own paths (`git commit -o -- <paths>`, never `commit -a`) and never clean, reset, rebase or stash another agent's files.
- A leftover agent branch is reconciled into main and retired after its outstanding work (including any stash) is reviewed. Do not merge or delete unrelated worktrees, captured physical evidence, or generated artifacts.
- Historical handoffs and environment maps may describe older branches, priorities, or multiple checkouts. Treat them as historical only; the root `SPEC.md` (product, tokenizer and acceptance contract), `docs/REPOSITORY_WORKFLOW.md` and this file are authoritative. `docs/CURRENT_PROGRAM_STATUS.md` is a historical snapshot by its own header.
- During long research, implementation, simulation, training, or physical-validation sessions, make frequent small commits and user-visible checkpoints. A useful commit may document a known limitation or incomplete experiment as long as that state is explicit and build/test expectations are clear.

## Verification before commits

Use verification appropriate to the files and subsystem changed. Run the narrowest relevant deterministic tests plus any repository-prescribed broader test before commit. Preserve raw measurements and provenance; never collapse physical, emulator, host, or simulated results into one category.

The historical Falcon exact-output / exact-pack checks are **deprecated as repository-wide gates**. They remain available under `scripts/ci/` only for explicitly requested Falcon regression work. New model architectures, quantization contracts, layouts, kernels, and training experiments are allowed to differ intentionally from Falcon and must be judged by their own numerical contract, model-quality evaluations, and physical-performance evidence.

Do not require byte-identical or token-identical Falcon output before committing unrelated telemetry, simulator, architecture, training, or shared-kernel work. If a task explicitly intends to preserve Falcon behavior, run the Falcon regression utility as an additional task-local check and report that scope clearly.

## SC64 hardware locking & reliable software reset protocol

All console work follows [`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`](docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md): wrap it in `scripts/sc64_lock.py` `with sc64_session(...)`; every benchmark ROM's `main()` calls `t64_crash_recovery_install();` first and links `crash_recovery.o` + `sc64aux.o`; next it calls `t64_status_init(...)` (`benchmarks/n64/common/t64_status.h`) so the TV always shows a status screen, updated only outside timed windows (owner 2026-11-17; a ROM without it leaves the TV on No Signal); recover with `python3 scripts/sc64_console_reset.py`. Details: `docs/AGENT_REFERENCE_DETAIL.md`.
## Private asset storage after Git history rewrite

Historical and new physical SC64 measurements and codesign results live
outside Git in the owner-managed private store (previously
`/Volumes/NVM/Tensor64-Private` on the Mac Pro). The legacy
`benchmarks/n64/results/physical-sc64` and `codesign/results` paths are
ignored symlinks to Mac-owned private working trees. Never stage them or
reintroduce old pre-rewrite commits. Read
`docs/PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md` before changing asset paths,
archiving, Git history, or cross-host access. WRX80 inference runs Linux (LocalAI
worker plus dockerised vLLM/ninfer); the Studio owns the repository,
physical-console work runs where the N64/SC64 is attached (owner-gated).

## Physical and simulator evidence discipline
- Physical-console measurements are the authority for physical timing and hardware behavior.
- Ares is useful for functional control-flow and emulator-counter studies but is not a calibrated substitute for physical N64 timing.
- Host measurements are not physical N64 measurements.
- Simulator predictions must identify the calibration source, measured feature domain, uncertainty / extrapolation status, and held-out validation where available.
- Preserve failed runs and surprising hardware behavior when they are informative.
- Do not tune the simulator merely to reproduce one workload. The objective is a reusable N64 model that can evaluate architectures that do not yet have runtime implementations or checkpoints.

## Historical Falcon status

Falcon-H1-90M is a reference workload and optional regression oracle only; its gates (`c488897`, `60a76e6`) are in `docs/AGENT_REFERENCE_DETAIL.md`.
## Storage
Bulk Tensor64 data goes on wNVM (`/srv/wNVM` on WRX80; owner 2026-11-17). Physical SC64 results and other small private assets stay in the owner-managed private store (not in this repo). What to keep, where, for how long, and what cleans up automatically: `docs/STORAGE_POLICY.md`.
