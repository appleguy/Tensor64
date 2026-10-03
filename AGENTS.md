# Agent instructions: Falcon-H1-90M on N64 (Antigravity / `agy`)

Goal: drive Falcon-H1-90M decode latency toward 1.0 s/token on N64 + SummerCart64, bit-exact.
Design basis: `docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md` (Section 9 = candidate optimizations, Table 8a = viability model).

## Environments (see `docs/ENVIRONMENT_MAP_MAC_2026-10-03.md`, `docs/ENVIRONMENT_MAP_2026-10-03.md`)
- macOS arm64 (primary): `export N64_INST=$HOME/.local/share/n64-toolchain PATH=$N64_INST/bin:$PATH`; Ares at `/Applications/ares.app`.
- Cloud Linux VM: reachable only via git; do not depend on it.
- Worktree `/Volumes/NVM/AI Coding Projects/Tensor64-work`, branch `claude/exciting-goodall-pnep0d`. Commit Falcon work there and push to that branch.
- Pack: `data/falcon-h1-tiny-90m-g64.t64f`. Never reset/clean `/Volumes/NVM/AI Coding Projects/Tensor64` (uncommitted work).

## Golden check (must pass with default flags before every commit)
```
cd benchmarks/n64 && cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_MAX_NEW=24 -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1 -I. falcon_decoder.c host_smol/main_falcon.c -lm -o native_falcon && T64_PACK=../../data/falcon-h1-tiny-90m-g64.t64f ./native_falcon
```
Expected text exactly: `Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17`
(In zsh, put flags in an array; do not quote them as one string.) Optimizations that drift go behind a default-OFF flag.

## ROM build and Ares
- `cd benchmarks/n64 && make -j4 BUILD_DIR=$HOME/n64build_x MODEL_FALCON_DECODER=1 MODEL_WEIGHTS_FILE=../../data/falcon-h1-tiny-90m-g64.t64f [FALCON_EXTRA=-D...]` (no `-` in BUILD_DIR). RSP immediates are 16-bit: build wider masks with `lui`/`ori`.
- Ares: patch ROM header bytes 0x3b-0x3d to `NZL` (32 KB SRAM), `open -a /Applications/ares.app "<rom>.z64"`, read results (`SMOL_RUN_DONE`, `SMOL_STEP`) from the `.ram` save with `strings`. Use the 2-token fast mode (`SMOL_MAX_NEW=2 SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=1`) first.
- Ares guest ticks and native harness numbers are different things; label which one a figure is.

## Orchestration loop (2-by-2)
Each cycle: (1) quantify bottleneck (PI DMA floor vs VR4300/RSP compute); (2) pick 1 memory/bus + 1 compute optimization from Section 9; (3) delegate; (4) verify golden check yourself; (5) commit, push, update Section 9 and Table 8a with measured numbers, including negative results.

## Subagent policy (Cost-Aware & Maximally Delegated)
`invoke_subagent` selects model only (no reasoning-level setting).
- **Mandatory Default: Use `flash_lite` subagents as often as appropriate.**
  Whenever a task is subdivisible, well-specified, mechanical, or exploratory, ALWAYS launch a `flash_lite` subagent rather than performing it inline:
  - All ROM builds and compilations (`make`, `gcc`, `rsp-as`).
  - Executing test harnesses, test sweeps, and golden checks (`native_falcon`, Ares emulator runners).
  - Collecting, parsing, and summarizing guest/host tick numbers, cycle budgets, and JSON telemetry files.
  - Generating lookup tables (LUTs), unit test programs, and verification scripts.
  - Searching, grepping, file inspection, and register usage tracing across codebases.
  - Updating Markdown documentation, tables, benchmark logs, and change summaries.
- Reserve higher tier models (`flash` / orchestrator) strictly for complex vector assembly synthesis, mathematical precision proofs, and high-level architectural co-design.
- Never accept a subagent's "verified" claim without re-running the command yourself; require it to state what is unverified (e.g. RSP code not run on hardware/Ares).
- Give each subagent disjoint files; none commits. The orchestrator commits.

## Status log
- Epilogue `c488897`: default OFF, diverges at token 15 (not exact). Vocab shortlist `60a76e6`: default OFF, exact only at K=25.
