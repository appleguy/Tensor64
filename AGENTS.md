# Agent instructions: Falcon-H1-90M on N64 (Antigravity / `agy`)

Goal: drive Falcon-H1-90M decode latency toward 1.0 s/token on N64 + SummerCart64, bit-exact.
Design basis: `docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md` (Section 9 = candidate optimizations, Table 8a = viability model).

## Authoritative repository state and operating rules
- The only Tensor64 checkout on this Mac is /Volumes/NVM/AI Coding Projects/Tensor64 (macOS arm64). Do not create another clone or worktree. The N64 pack is data/falcon-h1-tiny-90m-g64.t64f.
- The only allowed branch is main, both upstream and locally. Do all ordinary work and commits directly on main, then push to origin/main.
- Before every repository operation (including inspection, builds, edits, tests, fetches, and Git mutations), run scripts/check_upstream_main_only.sh from this checkout. It must confirm that origin advertises exactly refs/heads/main, and that the current local branch and local branch refs are also only main. If the check cannot contact origin or finds any other branch, stop repository work until the state is resolved.
- Do not switch branches, create branches, or create worktrees. A subagent may use a temporary branch only when the user explicitly prioritizes that branch-based subtask; the assignment must require merging its work into main and deleting the temporary branch before the subagent wraps up. The single-checkout rule still applies.
- Historical handoffs and environment maps may describe older branches or multiple checkouts. Treat them as historical only; docs/REPOSITORY_WORKFLOW.md and this file are authoritative.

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

## Verification before commits
- Run the native Falcon golden command below before every commit. Report Ares guest ticks separately from native host time and physical console measurements.
- Subagents do not commit. If the explicitly prioritized branch exception above is used, the parent must verify the merge and remove the temporary branch before the subagent's assignment ends.

## Status log
- Epilogue `c488897`: default OFF, diverges at token 15 (not exact). Vocab shortlist `60a76e6`: default OFF, exact only at K=25.
