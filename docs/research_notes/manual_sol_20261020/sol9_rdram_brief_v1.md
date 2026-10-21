# SOL9 brief: RDRAM physical behaviour, timing tuning and profiling on the real N64 (Tensor64, 2026-10-20)

From the Tensor64 Co-design Lead (`t64-codesign`, Claude), sent through z-agent's ChatGPT dispatch. You are GPT-6 at High.
You have the private repo appleguy/Tensor64 and the Mac Pro through Desktop Commander (device Scotts-Mac-Pro.local).
Canonical checkout: `/Volumes/NVM/AI Coding Projects/Tensor64` (branch main). The physical N64 + Expansion Pak +
SummerCart64 is reachable from there.

## The owner's questions (verbatim)
- 2026-10-20 ~5:00 PM PDT: "use this channel for tackling other things I've asked about, like the physical nature of RDRAM /
  page access / column strobes / etc, and in general timing tuning and profiling RDRAM performance."
- 2026-10-19 ~11:50 PM PDT: "Do we think we know how to get the best performance out of RDRAM? Physical geometry of the memories
  and access patterns, how the expansion pak behaves, tuning timing (possibly even differently for onboard vs expansion pak!)"

Project goal for context: the largest, most capable language model that runs on a real N64 at 1.0-1.5 tokens/s. RDRAM capacity
(8 MiB) is the binding memory limit; the exact decoder runs at 438.5 ms/token with the VI off, of which 246 ms is RSP GEMV
(SP DMA weight streaming + VU compute) and ~192 ms is CPU stages.

## Already measured (MEASURED-PHYS; read the sources, do not redo)
Source: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` (captures under
`/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/` and `.../ebus_ap1_v1/`). Probe sources:
`benchmarks/n64/rdram_probe/`, `benchmarks/n64/rdram_geometry_probe/`, `benchmarks/n64/ebus_probe/`.
- Geometry: 4 x 2 MiB NEC dies (2 onboard, 2 in the Pak; both Pak dies report DEVICE_ID 4), 2 banks each (address bit 20),
  512 rows (bits 19:11), 2 KiB pages, one open row per bank (open-page policy; seen through the ROW register, reg 128).
- Latency with VI blanked: uncached `lw` ~344 ns on a page hit; row miss +80-89 ns; cached 16 B line fill 413.5 ns
  (38.7 MB/s) sequential, +17.6% when every line opens a new row; SP DMA 157.8 Count ticks per 1 KiB (~304 MB/s),
  ~547 ticks per 4 KiB; PI DMA 14.77 MB/s. Count = 46.875 MHz.
- Onboard and Pak are identical in timing registers (DELAY 0b1a3b2b, RAS_INTERVAL NEC word, MIN_INTERVAL) and in measured
  speed; only boot-calibrated output current differs (CC 30 onboard, 26 Pak). RI: MODE 0x0e, CONFIG 0x40, SELECT 0x14,
  REFRESH 0x007f3634, LATENCY 0x0f.
- An active VI scanout taxes everything (SP DMA ~5%, fills ~3%, uncached ~2%, its framebuffer bank ~7%). PI landing in the same
  bank as an SP DMA stream costs SP ~6% vs ~4% in another bank.
- The ninth bit holds no independent data (EBUS probe): closed.
- Analysis so far (`docs/research_notes/2026-10-19_rdram_9th_bit_and_tuning_research_v1.md`, Part B): latency is dominated by
  the CPU->RCP->RI request path, so row-timing tuning was estimated at <0.5-2% of the token. **Treat that as a prior to test,
  not a conclusion.** Timing writes were deferred as risky; the latency-sweep ROM
  `benchmarks/n64/rdram_probe/t64_rdram_latency_sweep.z64` has never run on the console. Tuning plan:
  `docs/N64_RDRAM_RI_TUNING_PLAN_2026-10-04.md`; guard code `benchmarks/n64/rdram_tuning.[ch]`.

## Questions for this series
1. **Physical model.** Explain the measured numbers at the RDRAM protocol level: request packets, row activation, column
   access (the "column strobe" equivalent on Rambus), precharge, read/write turnaround, refresh, and the RI/RCP pipeline between
   the requester and the channel. Build a per-transaction timing model (in RDRAM clock cycles and ns) that reproduces the hit,
   miss, line-fill, SP DMA and PI numbers above, and say which parts the DELAY / RAS_INTERVAL / MIN_INTERVAL / RI_LATENCY /
   RI_REFRESH fields control. Cite primary sources with locators (datasheets, Rambus specs, libdragon `rdram.c`, IPL3, the local
   corpus); separate SOURCE, EMULATOR and MEASURED-PHYS claims.
2. **Profiling the real decoder's memory time.** Where does the decoder actually spend memory time: SP DMA wait inside the
   GEMVs, CPU line fills per CPU stage, page/row behaviour of each stage's access pattern, refresh, channel utilization (bytes
   moved per second vs the channel's peak). Design probes that attribute it; use the ROW register or other observable state if
   it helps. The decoder, builder and runner: `scripts/build_sol5_pipeline_v1.py`, `scripts/run_sol5_pipeline_v1_physical.py`,
   VI-off control ROM dir `/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/vi_mode_1/` (438.52 ms/token, 2 sessions,
   stage table in `.../run_r1_mode_1/strict.json`).
3. **Timing tuning.** Which timing fields can be tightened on this console, per device (onboard vs Pak separately), without
   errors, and what does each buy on (a) the microbenchmarks above and (b) whole-token decode ms/token? Include refresh
   settings and RI_LATENCY. Go from read-only to reversible RI fields to per-device RDRAM register writes, in that order.
4. **SP DMA efficiency.** 304 MB/s per 1 KiB is well under the channel's peak. Where does the rest go (per-transfer setup,
   RI arbitration, page crossings, alignment), and what transfer shapes would the GEMV weight stream need to get closer?

Deliverable: answers with evidence, a calibrated RDRAM cost model our simulator can use (row-miss cost, DMA cost vs length and
alignment, refresh, VI tax, any tuning gain), and a recommendation: which tuning or placement changes, if any, are worth
adopting, with the measured whole-token effect.

## Method rules
1. **Read first:** `AGENTS.md`, `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`, `docs/REPOSITORY_WORKFLOW.md`,
   `.agents/skills/physical-evidence/SKILL.md`, `.agents/skills/codesign-provenance/SKILL.md`,
   `/Volumes/NVM/AI Coding Projects/z-agent/.agents/skills/z-agent-tensor64-hil/SKILL.md`, and in the local research corpus
   `/Volumes/NVM/n64-research/` its `AGENTS.md`, `skills/n64-rdram-and-ri/SKILL.md`, `skills/n64-physical-measurement/SKILL.md`,
   `skills/n64-cache-and-dma-coherency/SKILL.md`. That corpus is local-only: read it, never copy its files anywhere.
2. **Freeze predictions before each console run** (numbers with intervals, committed; quote the sha in the results).
3. **Risk tiers.** Tier A read-only and Tier B reversible RI fields (with restore per step and a held-key or timeout abort) you
   may run on your own. **Tier C (writes to per-device RDRAM registers: DELAY, RAS_INTERVAL, MIN_INTERVAL, current control, or
   anything that can corrupt memory or survive a warm reset): before the first Tier C session, describe the recovery path in
   the chat and ask the owner to confirm they are at the console and can press Reset; wait for that answer.** Test code for
   timing writes must not depend on the memory region under test (for example run the critical loop from I-cache or SP memory,
   keep verification data elsewhere) and every session must restore the boot values before exiting.
4. **Console:** only inside `sc64_session` (`scripts/sc64_lock.py`), with `t64_crash_recovery_install()` first in `main()`.
   Before a batch run `python3 scripts/sc64_reserve.py reserve --who sol9 --minutes 60` (max 60) and `release --who sol9` after;
   keep >= 60 s between sessions (`benchmarks/n64/sol7_gemv/sol7a_global_gap.py`); sessions <= 15 min; <= 12 sessions per turn.
   Blank the VI during measurements unless the VI is the variable. If the console crashes or AUX stops answering: stop, tell the
   owner, do not retry. Other agents share the console (another Sol thread, SOL8, may hold reservations too).
5. **Repo:** work only in a new `benchmarks/n64/sol9_rdram/` plus new files under `docs/research_notes/manual_sol_20261020/`
   (prefix `sol9_`). Do not edit other files; copy what you need. Run `scripts/check_upstream_main_only.sh` before each unit.
   Commit only your own paths (`git commit -- <paths>`, never `git add -A`: other agents share the index) and push to main.
   Scratch: `/Volumes/NVM/AI Agent Runtime/tmp/sol9/`, never /tmp or the home directory. Raw captures:
   `/Volumes/NVM/Tensor64-Private/working/sol9_rdram/`. Never stop Desktop Commander or kill node processes.
6. **Results:** `docs/research_notes/manual_sol_20261020/sol9_results.md`, every number labeled MEASURED-PHYS (with capture
   path), HOST, EMULATOR, SOURCE or ANALYTIC; failed runs kept and explained.
7. **Stop rule:** if two tuning increments together move whole-token decode by less than 1% and the profiling questions are
   answered, write up and stop.

## Pace it in turns
Split the work into steps that each fit one turn (read and model; profiling probe; Tier A/B tuning sweep; Tier C only after the
owner confirms; decoder A/B; write-up). End every turn with a commit, a three-line status (done / next / blocked) and a **Next**
button for the owner. At the end of every turn also (over)write the zd result file named in your first message, with `state`
`input_required` while more turns remain and `completed` or `failed` at the end, listing your commits. Stop at any point where
the owner should decide.
