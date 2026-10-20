Thanks. Your host test reproduces on our side (cc, PASS: 5 shapes x3 + exhaustive 16x7x11, 70,528 rows). A separate
worker is checking your guard and DMA claims and building SOL6 as an A/B variant; you will get the console numbers.

You now have direct access: the private GitHub repo appleguy/Tensor64, and the Mac Pro through Desktop Commander. The
canonical checkout is `/Volumes/NVM/AI Coding Projects/Tensor64` (branch main), and the physical N64 + SummerCart64 is
reachable from there. Use them to close the loop yourself: write the kernel, build it, check it bit-exactly, time it on the
console.

## Read first (they are the rules our own agents follow)
- `AGENTS.md` (repo root), `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`, `docs/REPOSITORY_WORKFLOW.md`.
- Skills: `.agents/skills/physical-evidence/SKILL.md`, `.agents/skills/codesign-provenance/SKILL.md`,
  `/Volumes/NVM/AI Coding Projects/z-agent/.agents/skills/z-agent-tensor64-hil/SKILL.md`, and for RSP facts
  `/Volumes/NVM/n64-research/skills/n64-rsp-and-sp-dma/SKILL.md` + `tensor64-bit-exact-decode/SKILL.md` (that corpus is
  local-only: read it, never copy its source files anywhere).
- The SOL5 kernel lineage and its build/run tools: `benchmarks/n64/sol5_pipeline_v1/`,
  `scripts/build_sol5_pipeline_v1.py`, `scripts/run_sol5_pipeline_v1_physical.py`, results notes
  `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`.

## Target
A kernel at least 1.5x faster than SOL5 on the brief's contract (`rsp_int4_gemv_brief_v1.md`, same folder). Your schedule
puts the unpack+MAC core at ~204 cycles per 8x64 tile (~3.2 VU ops per 8 MACs). You may change the on-medium layout (4
bits/weight; repack offline) and DMEM. Ideas, not mandates: packed byte loads (LPV/LUV/LHV/LFV) to cut nibble extraction;
layouts where one VU op exposes two nibbles; folding the -8 zero point into the activation side (group sums are given);
more MACs per weight load; using the 48-bit accumulator's width. Also find where the other ~60 cycles/tile go (~265
implied by 120.7 MMAC/s): a console probe that splits SP DMA wait, RSPQ command overhead and loop control.
If 1.5x is impossible under the contract, give a lower bound on VU ops per 8 MACs and the argument.

## Rules on the Mac and console
- Work only in a new directory `benchmarks/n64/sol7_gemv/` plus new files under `docs/research_notes/manual_sol_20261020/`.
  Do not edit other files: other agents are working in `sol5_pipeline_v1/`, `w7_overlap_v1/` and `scripts/sc64_lock.py`
  right now. Copy what you need.
- Before each unit run `scripts/check_upstream_main_only.sh`. Commit only your own paths (`git commit -- <paths>`; never
  `git add -A`; other agents share the index). Push to main.
- Freeze predictions first: commit your MMAC/s predictions (+/- range for 512x512, 1024x512, 512x1024, 8192x128) before
  any console run, and quote that commit sha in your results.
- Console only through `sc64_session` (the shared lock queues you behind other agents; keep each session <= 15 minutes),
  with `t64_crash_recovery_install()` first in `main()`. If the console crashes or stops answering AUX, stop and tell the
  owner; do not retry. Never stop the Desktop Commander daemon or kill node processes.
- Scratch files go to `/Volumes/NVM/AI Agent Runtime/tmp/sol7/`, never /tmp or the home directory.
- Results: one note `docs/research_notes/manual_sol_20261020/sol7_results.md` with every number labeled MEASURED-PHYS
  (console, with the capture path), HOST, or ANALYTIC; raw captures under `/Volumes/NVM/Tensor64-Private/working/sol7_gemv/`.

## Pace it in turns
Split the work into steps that each fit one turn (read, design, host oracle, build, console A/B, write-up). End every turn
with a commit, a three-line status (done / next / blocked) and a **Next** button for the owner to continue. Stop at any
point where you need a decision the owner should make.
