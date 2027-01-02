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

Current console model rule (R0438, 2026-12-27): every on-console model test
and deployment uses **128 tokens total**, counting the formatted prompt,
special tokens, reasoning, reply and stop; other context sizes are PC-only.
See [SPEC](../../../SPEC.md).

Console owns integration. Sim supplies a prediction before results, and the
kernel writer supplies the exact linked workload and numerical oracle.

Runs go through the console queue: one JSON request per run in
`/Volumes/sNVM/Runtime/t64-console-queue/new/`, oldest name first; `soak/` is used when `new/`
is empty. The queue runner takes the session lock itself. Request formats, flashing, fast mode
and recovery are in the Current section of
`/Volumes/sNVM/workspaces/Tensor64/research/n64-research/skills/n64-summercart64/references/console_and_flash_ops.md`.

Only the designated hardware operator handles the reservation, device,
capture and agreed restoration. Use the existing queue and session lock.
Check the actual scope for cards, saves, power, boot selection and releases.
An old handoff pause does not establish a current restriction.
An emulator pass, an empty queue and a submitted ROM confer no permission.

Give the operator the source revision, exact ROM and hash, frozen input,
mode, instructions for the interval being timed, expected output and stop
marker, and the agreed end state. For an interrupted or failed run, preserve
the partial trace and observed state. Record who owns recovery.

For a question about console use, run
[`q8_capture_usage.py`](../../../scripts/q8_capture_usage.py) on the original
receipts. Report the time span, captures, restores, failures and union of
runner intervals. Staging and recovery occupy the runner too. Gaps have
unknown activity unless other owners can account for them.

## Match the clocks and the workload

- On the tested VR4300, immediate use of a CP0 Count result disagreed with
  a later copy in 256/256 pairs. Two delay slots gave 0/256. Use the
  [delayed copy](../../../benchmarks/n64/rsp_weight_format_bench/q8_block_test.c),
  check the linked instructions and share each timestamp across adjacent
  intervals. Keep nonclosing splits out of calibration even when Ares passes.
- For PI, log VI_CURRENT on both sides and the actual V_VIDEO window.
  The same 104,448 bytes cost about 6.8% more in active scanout than in
  blanking on one status screen. Compare like phases before inferring
  profiler overhead. Check [recorder completeness](../../../codesign/event_sim/sc64_trace.py)
  against printed events as well as overflow flags.
  For a mixed transfer, sample before launch, between requests and after
  completion. Compare both directions against the programmed edge. The
  [370/112 trial](https://studio.scottgoodson.com:15201/#/experiments/9/runs/b2d7fc00310c4ec4903a68fa3b976ed1)
  showed a later change in read pauses than the programmed timing implied.
  Check the VI edge independently before assigning that residual to PI.
- For SD, distinguish publication, observed head, PI delivery and consumer
  readiness. A batch shares the observation time. [Fixed replay](../../../scripts/q8_sd_replay.py)
  can reproduce final wall time yet miss a burst at first release. Use
  [feedback](../../../codesign/event_sim/image_c_sd_feedback.py) when moving polls.
  Hold competing bytes and addresses fixed across burst sizes. Record empty
  polls too. In the [16/32/64 KiB trial](https://studio.scottgoodson.com:15201/#/experiments/9/runs/fd057058dc89426cac14cd6e6882a12d)
  first data arrived earlier at 32 KiB while wall time barely moved.
- For image C, pair recorder-off and recorder-on reads at the same LBA.
  Bracket guest submission and every status poll. Align the opening and
  closing tags before comparing clocks. [Type 5](../../../scripts/q8_sd_engine.py)
  sees raw DMA, DAT, clock stops and errors. A missing edge stays unknown.
  Use observed HEAD to release the consumer. The stock read retained a
  [95–114 µs tail](https://studio.scottgoodson.com:15201/#/experiments/9/runs/e0fb9a94178c40218348187943a08dfa)
  after the last visible engine edge. This includes several possible causes.
  [Queueing](https://studio.scottgoodson.com:15201/#/experiments/9/runs/e7fca740fae1455a8b723bcfb3232d4d)
  lengthened individual DAT spans while improving complete batch time.
- To distinguish delayed observation from delayed controller completion,
  retain the last read of the old HEAD and the first read of the new one.
  Bound each against the entire raw edge interval. A read that begins after
  its latest possible close and still sees the old value sets a positive
  lower bound. [All 1,107 reads](https://studio.scottgoodson.com:15201/#/experiments/9/runs/04e6924e6dd64b1bbed3f16ca6bb64ea)
  in one scan left that lower bound at zero. A deliberately quiet window
  can narrow it. Keep the pause out of latency and throughput calibration.
- For an SD descriptor change, keep the byte range, PI cuts and consumer
  fixed. Before timing, prefill cart scratch with different data at each
  corresponding sector. Check the result against a separate read and verify
  guards after disarming. Test another file offset. The
  [second window](https://studio.scottgoodson.com:15201/#/experiments/9/runs/90f3d83eb9164c9e91767726eeb8611d)
  gave one schedule a 43,146 Count lead at first delivery, a 59,133 Count
  deficit at final observed HEAD and just 795 Count lead at completion.
  Report all three and the remaining PI tail.
- Record the actual PI timing and active FPGA mode on both sides of a
  transfer. A fallback can verify arithmetic without exercising that mode.
  In a pipelined guest, distinguish the initial fill, later launch/compute/
  join sequence and final drain. Record busy on entry to each join. An
  idle join bounds completion without timestamping the end of PI service.
- For a dense stream, cover `page_bytes / gcd(page_bytes, stride)` distinct
  starting residues. The [64-band run](https://studio.scottgoodson.com:15201/#/experiments/9/runs/08a1fa7ab6ed45cd9b20e5885dbcba8a)
  split 50 bands in each pass. Record each probe at its actual compute tile,
  whether it was busy and the bytes left behind. Keep the busy fallback.
  An ACK and second launch inside compute are already in its Count span.

## Check the actual entry point

- Inspect upload, save handling, timeout, retry and cleanup together. The
  N1 launcher's power fallback and a default session's park on teardown
  can change the board even when the requested test uses only RAM.
  An AUX boot also depends on the currently running guest. Account for
  autonomous guest crash recovery separately from host cleanup.
- The [Q8 operator entry point](../../../scripts/run_q8_mac.py) streams
  code to the Mac and keeps the reservation identity. Set the same
  `T64_Q8_REVISION` to the reviewed commit for replay, capture and restore.
  This isolates the operator from subsequent edits to fixture readers.
  The launcher itself must still match that commit. With the
  tested serial path, 496 data bytes plus the reply header fit one packet.
  After a timeout between upload and boot, the operator can verify staged
  bytes against the original receipt before resuming. No blind restaging.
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

Updated by tensor64-knowledge · local DS4 High (OpenCode) · session ses_d46fefaf0ffeFgmUxmUWrUdkJL · R0438
