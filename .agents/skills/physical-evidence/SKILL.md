---
name: physical-evidence
description: Use to choose, submit, capture or analyze a physical N64 or SummerCart64 measurement, including hardware checks of Tick predictions and solver choices.
---
# Tensor64 physical evidence

Use the current assignment, operator handoff and holds. The old execution
cursor and [benchmark ladder](../../../docs/PHYSICAL_N64_BENCHMARK_LADDER.md)
explain historical tests. Check the deployed helper before relying on it.

## Use the console when it can help

Look for an unresolved choice that a bench result could change. Bring the
smallest useful case to the physical operator as soon as it is runnable.
Prepare the next case while the current one runs. Group compatible cases
within the same authorized setup. If one case is blocked, check whether
another useful case fits the current scope. Surface the specific blocker.
An idle lock snapshot says nothing about permission or long-run utilization.

Console owns integration. Sim supplies a prediction before results, and the
kernel writer supplies the exact linked workload and numerical oracle.
Only the designated hardware operator handles the reservation, device,
capture and agreed restoration. Use the existing queue and session lock.
Keep holds on cards, saves, power, boot selection, releases and other work.
An emulator pass, an empty queue and a submitted ROM confer no permission.

Give the operator the source revision, exact ROM and hash, frozen input,
mode, instructions for the interval being timed, expected output and stop
marker, and the agreed end state. For an interrupted or failed run, preserve
the partial trace and observed state. Record who owns recovery.

## Check the actual entry point

- Inspect upload, save handling, timeout, retry and cleanup together. The
  N1 launcher's power fallback and a default session's park on teardown
  can change the board even when the requested test uses only RAM.
  An AUX boot also depends on the currently running guest. Account for
  autonomous guest crash recovery separately from host cleanup.
- For a USB-only fixture check the actual success line and all preceding
  records with its own parser. The [Q8 reducer](../../../benchmarks/n64/tinybrain/verify_q8_band.py)
  ends with `Q8,END,pass=1,errors=0`. Other benchmarks have different
  markers. Retain raw bytes on errors. Never infer a physical result from
  replaying a saved log or running Ares.
- Send the capture and configuration back to Sim. Compare matching intervals
  using [the calibration workflow](../codesign-provenance/SKILL.md).
  Update the relevant skill when a measurement or failure changes how to run
  the next test.

Preserve any authorized raw save captures, ROM/ELF hashes, toolchain versions, hardware revision,
UTC capture timestamp, extractor, parameters, console state and uncertainties.
Never infer physical timing from simulated or host results. Future private
capture payloads must not be committed to GitHub; historical tracked evidence
is a legacy exception, not permission to add more.

## Console session hygiene (MEASURED-PHYS, 2026-10-22)
- Since 203ef3d, `scripts/sc64_live.py` checks the main-only guard once at session start and pins helpers under
  `capture/pinned/` with `pin.json`. Mid-session repository changes no longer invalidate the SRAM read through that
  old per-helper guard. Before each new session, pin the exact ROM and every source or helper actually executed by
  that session to a committed revision or a captured byte digest. Stop on a dirty, unpinned run input. Dirty tracked
  files elsewhere in the shared main checkout do not block a pinned session; do not clean, stash, or commit another
  agent's edits to make the checkout globally clean. Never hold the console lock for Git work.
  The older per-helper policy lost A2 captures `20261022T134209Z_r2_D` and `20261022T140022Z_r1_P2`; retain them as
  infrastructure failures, not evidence of current helper behavior.
- Keep such sessions as infrastructure FAILs in the results note; never re-score them from the USB log alone.
- A strict replay mismatch can be an oracle-input defect: overlap WG/WU weights use 192-row RSP chunks, while the CPU
  replay needs original full-matrix tiling (296d6377). Preserve the original failure and raw SRAM; re-verify into a
  separate derived directory with the exact corrected input recorded. A derived PASS does not create a new capture
  or additional replication. See `docs/research_notes/2026-10-22_codesign_cutover_triage_v1.md`.
