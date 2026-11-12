# RSP IMEM paging: fixed windows first, measured overlap later

For tensor64-lead; Beads **b-rx1p.1**, informing **b-rx1p.2**, **b-rx1p.3**, and **b-rx1p.5**. Researched against Tensor64 `4d3bfe81` on the requested main checkout. The task-specific main/no-push instructions govern this work; historical worktree/push instructions were not applied.

## Decision

Adopt **a permanent dispatcher/loader plus a fixed replaceable code window**, grouping work so that a loaded hot routine serves a complete batch or matrix phase. Where rspq is already in use, first split cold/legacy commands from the hot command, or borrow libdragon Opus's nested function-slot pattern. Keep the current fully resident image as the control. Paging is principally a way to admit better implementations; it does not itself make a kernel faster.

**Do not make double-buffered IMEM prefetch the default.** IMEM is single-ported, so loading a different address still competes with instruction fetch. The vendor guide and F3DEX3's testing comment disagree about how much execution progresses during loading. Neither supports treating the next code page as free bandwidth. IMEM and DMEM transfers also share the SP DMA engine already feeding streamed GEMV weights. Measure useful compute progress, not just a DMA completion time.

The first useful larger aggregate should be **G3 paired `ScaledGemv_Batch` and its specialized alternatives**, with hot code resident across weight tiles. Life's existing phase-level rspq arrangement remains appropriate; its current neural code has substantial IMEM headroom.

### Evidence convention

Every quantitative claim below carries **MEASURED-PHYS**, **ARES**, **VENDOR/DOC**, or **PROJECTION**, either explicitly in its paragraph or in its table column. VENDOR/DOC includes separately identified source-derived and local-build facts; it does not imply vendor endorsement of our code. PROJECTION includes proposed budgets, experiment settings, and arithmetic derived from source limits. Identifiers, revisions, file names, source line locators and section numbering are locators, not measurements. No new console measurement or Ares execution was performed in this task.

## Opened sources and exact scope

| Key | Source and locator | Evidence scope |
| --- | --- | --- |
| SGI | [RSP Programmer's Guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf), cover Version 1.1/internal Revision 1.0; corpus `n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`; private text at `n64-reference/manuals/private/rights-unclear/sgi-rsp/SGI_Nintendo_64_RSP_Programmers_Guide.txt`; PDF identity `6ec646ba`. Printed pp.29,83,96–97,133–141. | VENDOR/DOC. Opened the primary PDF and the preserved text. The cover/footer discrepancy is retained. |
| LD | Installed `/Users/tech/.local/share/n64-toolchain/mips64-elf`; preserved source `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7`; [upstream](https://github.com/DragonMinded/libdragon/tree/e356bf3f56f7afbf7e5246329562f145965cfdfc). | VENDOR/DOC, source/build. Installed `rsp_queue.inc`, `rsp_dma.inc`, `rspq.h` match this trunk snapshot byte-for-byte, rather than the preview snapshot. This does not establish every archive member's revision. |
| LD identifiers | Installed `rsp_queue.inc` hash `68be6610`; `rsp_dma.inc` `846ffc93`; `rspq.h` `54723241`; `libdragon.a` `a196bc9b`; `rsp.ld` `fb330e68`. | VENDOR/DOC, host file identities. Full source revision is in the corpus snapshot manifest; hashes can be regenerated with `shasum -a 256`. |
| F3 | [F3DEX3 pinned source](https://github.com/HackerN64/F3DEX3/blob/91a85284821181af627d838e47d245718804f388/f3dex3.s), preserved at `/Volumes/NVM/n64-research/n64-reference/frameworks/f3dex3/private/source/f3dex3-main-91a8528/f3dex3.s`, lines 159–199,2662–2802. | VENDOR/DOC, implementation and attributed testing comment. Local exact snapshot was opened; web retrieval of this source failed. No original physical timing receipt was found. |
| AR | `/Volumes/NVM/n64-research/n64-reference/emulators/ares/source/ares-a776c509bdec/ares/n64/rsp/{dma.cpp,io.cpp,rsp.cpp,rsp.hpp}`. | ARES, model source. This is a pinned implementation analysis, not a new emulator run. |
| G3 | `benchmarks/n64/g3_champ16k_runtime_v1/{README.md,SPEED_PROFILE.md,rsp_scaled_i4_sched.S}`; `scripts/build_g3_stream_decoder_v1.py:221–250`; `codesign/rsp_superopt/search/{frontier.md,bound.json}`. | VENDOR/DOC build/source, ARES old-body results, and separately identified physical receipts. The final staged source can differ from the checked-in base assembly. |
| LIFE | `experiments/neural_life/{rsp_neural_l1.S,rsp_neural_l1.c,V30_RSP_DUAL_ISSUE_PLAN.md,build_v29_480i_group4_v31_checked.log}`. | VENDOR/DOC source and a fresh assembly/link check described below. |
| NC | `experiments/neural_composer/n64/rsp_gemv_i8.S`; extant `build/shape0_rsp1/rsp_gemv_i8.map` in that directory. | VENDOR/DOC source/build; a small correctness primitive, not a tuned full recurrent kernel. |
| LAYOUT | `codesign/LAYOUT_V2_DESIGN.md:104–108,130–142,188–214`; `codesign/rdram_placer/{check_layout.py,export_layout.py}`; `codesign/schemas/layout_overlay.schema.json`. | VENDOR/DOC current implementation boundaries, detailed below. |
| TICK | `docs/research_notes/2026-11-10_tick_g3_model_v1.md`; `docs/research_notes/2026-11-11_path_to_2toks/03_tick.md`; `codesign/tick_e2e/{service_catalog.py,g3_paired_pi_irq_calibration.json}`. | Separate physical calibration domains from projection; none currently calibrates IMEM paging. |

Corpus-relative paths in this note are rooted at `/Volumes/NVM/n64-research`; other relative paths are rooted at Tensor64. Private manuals and microcode captures remain in the corpus, with no copied proprietary source in this commit.

## Hardware contract and the disputed overlap

**VENDOR/DOC — SGI pp.29,83,96–97:** IMEM and DMEM each have **4,096 B**. PC/branch targets use the low **12 address bits**. The DMA SP address uses bit **12** to select IMEM, and the RDRAM source is a physical **24-bit address**. Production sources, destinations and lengths must be **8-byte aligned**. The hardware ignores the low **3 address bits** and interprets length as `bytes - 1` with its low **3 bits** set. Thus an invalid request can affect a different, larger span than its requested range. Reject it before issuing DMA; do not use hardware rounding to relocate instructions.

**VENDOR/DOC — SGI pp.96–97:** There is **one active plus one pending SP DMA request**, shared by both memories and directions. Queue admission is not completion. A page may be entered only after its upload completes. The conservative first implementation drains `DMA_BUSY | DMA_FULL` before setup and again before entry, while the RSP exclusively owns SP DMA. CPU HALT/BREAK observation alone does not establish that pending transfers have drained.

**VENDOR/DOC — SGI p.96 and p.135:** The guide gives a peak of **8 B/RSP clock**, **6–12 clocks** setup, and says executing overlays can only approach **50%** of peak because DMA and fetch share the IMEM port. These are documented ceilings/setup claims, not sustained RDRAM throughput. The same guide explicitly makes overwriting the executing PC undefined. A disjoint destination avoids that correctness hazard, but not port contention.

**VENDOR/DOC — F3 lines 2675–2688, community-report subtype:** The author attributes testing to Tharo in which almost no instructions issue during IMEM DMA, and uses `DPC_CLOCK` to time loading. The original trials, hardware identity and raw counters were not found. Preserve this disagreement rather than promoting either description to a calibrated overlap rate. Until measured, Tick should charge an exposed load and allow compute interference, with optimistic overlap only as a separate PROJECTION scenario.

**VENDOR/DOC — LD `include/rsp_dma.inc:98–120,144–186`:** `DMAExec` checks queue space; `DMAWaitIdle` checks busy plus full. The comment about queue readiness preceding final DMEM writes by approximately **10 cycles** is library documentation, not an IMEM latency calibration. Polling only FULL and jumping immediately can execute incomplete or stale code.

**ARES — AR `io.cpp:84–105`, `dma.cpp:20–46,67`, `rsp.cpp:33–55`, `rsp.hpp:278–300`:** the pinned emulator schedules a DMA row, copies its bytes at the completion event, and invalidates recompiled IMEM before the write. Its local address wraps within the selected memory bank. This model can check reload visibility and control flow, but does not establish beat-by-beat fetch arbitration or physical live-overwrite behavior. The production manifest should reject any transfer crossing its declared window or memory-bank boundary rather than rely on modeled wraparound.

### State and ownership contract

Keep the loader, waits, outgoing transfer instruction, its delay slot, and all possible return continuations outside the destination. Do not keep a return address into an evicted page. A page replacement must occur at a declared safe point, with no outstanding branch into the old window. Code/data DMA addresses are programmed by a single owner; an interrupt handler must not slip an unrelated transfer between address and length writes.

An intra-command pager needs an explicit register ABI: scalar clobbers, vector constants, accumulator state, VCO/VCC/VCE, DMEM workspaces, activation-cache tags, and pending weight transfers. Prefer switching after writing complete numerical results. G3's per-group scaling/rounding cannot be replaced by carrying an unscaled accumulator across groups. For rspq command switches, only declared saved state survives; BSS and general registers are not a persistence mechanism. These requirements follow from LD `rsp_queue.inc:18–73,213–238`, G3 README:93–108, and LIFE source's saved return in `s7`.

Page blobs should normally stay immutable in RDRAM. CPU-created bytes require source cache writeback before SP reads. A PI-staged blob requires PI completion before SP use, correct cache ownership, and no premature buffer reuse. SP DMA does not directly fetch a cartridge code page: cartridge/SD staging adds its own transfer and fence. After SP writes a result into RDRAM, CPU access requires completion followed by destination invalidation, with dirty cache-line sharing excluded. See `skills/n64-cache-and-dma-coherency/SKILL.md` and LD `src/rsp.c:68–149`.

## Ranked schemes

The numeric budgets in this table have their own evidence labels. For all schemes, charge the transfer and state costs defined in the next section; none gets independent IMEM and DMEM DMA bandwidth.

| Rank / scheme | IMEM available for hot code | Cost, useful cases and failure modes |
| --- | --- | --- |
| First: resident controller plus a fixed overlay window | **VENDOR/DOC, LD archive symbols:** installed rspq core **648 B**, replaceable suffix **3,448 B**. **PROJECTION:** a custom **256 B** reserved resident window leaves **3,840 B**. The fixture's **80 B** loader is only a build outline, not a complete runtime budget. | Code load on a residency miss; state/data transfer only when needed. Keep the hot loop loaded for batches/matrices. Best for G3 command/shape families and Life phase changes. Failure: stale entry/return, loader overwrite, incorrect register/DMEM ABI, or fine-grained page thrashing. |
| Second: coarse whole-image/phase swap | **VENDOR/DOC, SGI capacity:** up to **4,096 B** when the CPU drains and halts the RSP and handles replacement externally. An RSP-driven swap must retain a trampoline and has less capacity. | Pay drain, host dispatch/restart, code transfer, and any state save/restore per phase. Useful for long unrelated phases or a hot body too large for the resident suffix. It beats fine paging when each phase runs long enough to amortize host handoff. HALT without DMA drain and overwritten task state are major failure modes. |
| Third: cold/init overlays and a resident hot-function slot | **PROJECTION:** choose function-slot size from linked code. A **1,024 B** slot within the installed rspq suffix leaves **2,424 B** for other overlay code, before any additional local loader. **VENDOR/DOC:** Opus already reserves a **1,024 B** function slot (LD audio source below). | Load initialization, rare handler, or shape-specific function only on phase change; reclaim init text after its final use. Can be an especially small implementation of the first scheme. Failure: unexpected rare-path reentry, hidden pointer into reclaimed code, or scratch corrupting the next descriptor. |
| Fourth: double-buffered IMEM halves with anticipatory load | **PROJECTION:** after reserving **256 B**, symmetric slots have **1,920 B each**. Literal **2,048 B halves** instead leave a **1,792 B** low hot slot plus a **2,048 B** high slot if the loader lives in the low half. These are alternative layouts, not additive capacities. | Only useful if each segment fits, upcoming pages are predictable, and measured useful execution progress hides enough cost. Fetch contention and delayed weight DMA can erase the gain. Requires separate low/high linked variants or a verified relocatable ABI; identical binary copies are not generally location-independent. |
| Fifth: self-loading segments | **PROJECTION:** each segment must exclude a declared permanent trampoline or a disjoint successor window; available hot code is capacity minus that reservation. There is no safe zero-resident allowance. | Useful for predictable long stage chains that save CPU handoff. With a permanent trampoline it reduces to the first scheme; with disjoint slots it resembles the fourth. Reject overlapping the live loader/PC, guessing completion, or preserving a return into discarded code. Full unrestricted self-overwrite is not a supported scheme. |

### What rspq actually does

**VENDOR/DOC — LD `rspq.c:800–817,847–859`, `rsp_queue.inc:488–489,536–565`:** rspq is already a resident dispatcher plus suffix overlays, not a whole-image swap. It compares shared core bytes during registration, skips those bytes in the upload, saves the old declared DMEM state, loads new initialized DMEM, loads the new IMEM suffix, then dispatches. The state save can be queued asynchronously but uses the same transfer engine. A repeat command on the current overlay avoids the switch. Grouping compatible commands therefore matters before introducing a new pager.

**VENDOR/DOC — archive symbols and header ABI:** the installed core consumes **512 B DMEM**, leaving **3,584 B** before headers, state and buffers. Its overlay DMEM size is encoded at **16-byte granularity**; reserve the actual rounded transfer footprint. High-priority rspq work preempts only between commands (`rspq.h:133–137`). A self-paging command spanning an entire generation can hurt renderer/audio latency even if its kernel benchmark improves. Use bounded batches appropriate to the application's other queue clients.

### Published designs to borrow

**VENDOR/DOC — SGI pp.136–141:** `buildtask` separates file offsets from execution addresses, orders sections deterministically, aligns to **8 B**, and emits an **8 B** DMEM overlay entry: **32-bit** blob offset, **16-bit** length and **16-bit** IMEM destination. Runtime adds the RDRAM blob base. It supports shared symbols and omission of redundant initialized data. Borrow its separation of placement, packed storage, and runtime loading; do not introduce runtime instruction relocation by default.

**VENDOR/DOC — F3 lines 159–199,2662–2754:** F3DEX3 uses overlay families at common addresses, distinguishes file address from IMEM address, keeps DMA code permanently at the end of IMEM, and protects it with assembly assertions. The tail-preserving `G_LOAD_UCODE` path at lines 2776–2802 illustrates why an API's “ucode switch” need not replace every instruction. Adopt permanent veneers and explicit lifetime groups; do not copy the complex graphics register ABI wholesale.

**VENDOR/DOC — LD `src/audio/rsp_opus_imdct.S:328–356,755–758`, `libopus_rsp.c:123–129`:** Opus loads a **152 B** pass descriptor, selects and uploads a **1,024 B** FFT routine into a fixed slot, saves the next descriptor before scratch clobbering, then calls that slot. This nested pager inside rspq is the closest reusable example for shape-specialized GEMV. A small resident common loop plus interchangeable specialized body may be enough; a general virtual-memory subsystem is unnecessary.

## Cost model and break-even

Use RSP clocks for modeled service, while preserving raw CPU Count separately in measurements. Let `B` be the actual padded page bytes, `q` the preceding SP work, `s_sw` the instructions spent preparing/dispatching, `s_hw` DMA setup, `r_I(mode,load)` effective IMEM rate, `w` completion-fence/return cost, and `P` any persistent state save/load cost:

```
D_I(B) = s_hw + ceil(B / r_I)
C_miss = q + s_sw + D_I(B) + w + P
net benefit = compute time saved - exposed C_miss - extra data/PI interference
```

For rspq, `P` includes outgoing saved DMEM and incoming initialized DMEM; for a nested code-only page with a compatible ABI it can be absent. A residency hit has no code transfer. For whole-image replacement include CPU dispatch/restart and state spill in `s_sw/P`. For halves include their extra branch/slot bookkeeping and the computation delayed during prefetch. Never subtract “hidden time” and simultaneously count the same compute progress as unaffected.

**PROJECTION from SGI's VENDOR/DOC ceilings:** the following arithmetic is an optimistic transfer-only envelope with the documented setup range; it is not a hardware prediction or upper bound. It excludes software, queued DMEM work, RDRAM contention, state and polling. A running loader uses the executing column, even if it is only polling. The CPU-halted column applies when instruction fetch is stopped.

| Padded bytes | Halted: setup plus bytes / **8 B/clock** | Executing: setup plus bytes / **4 B/clock** | Evidence / locator |
| ---: | ---: | ---: | --- |
| 8 | 7–13 clocks | 8–14 clocks | PROJECTION, SGI pp.96,135 |
| 64 | 14–20 | 22–28 | PROJECTION, same arithmetic |
| 256 | 38–44 | 70–76 | PROJECTION, same arithmetic |
| 512 | 70–76 | 134–140 | PROJECTION, same arithmetic |
| 1,024 | 134–140 | 262–268 | PROJECTION, same arithmetic |
| 2,048 | 262–268 | 518–524 | PROJECTION, same arithmetic |
| 3,448 | 437–443 | 868–874 | PROJECTION, installed rspq suffix and same arithmetic |
| 3,840 | 486–492 | 966–972 | PROJECTION, proposed custom window and same arithmetic |
| 4,096 | 518–524 | Not a legal live whole-IMEM replacement | PROJECTION cost arithmetic; VENDOR/DOC executing-PC exclusion |

A prior DMEM transfer delays the code load, and a code prefetch queued first delays a needed weight tile. The active/pending queue does not offer priority bypass. PI is a different engine and may continue, but shares RDRAM/arbitration; its useful overlap must be measured for this workload. Keep page sources resident in RDRAM to avoid adding a PI dependency on every miss.

**PROJECTION example, based on ARES old-body screening:** an expanded body saves only **6 clocks/tile** versus the retained scheduled body. An executing **1,024 B** load at the optimistic **268-clock** endpoint needs at least **45 tiles** to recover, even before other overhead; an enter/return pair of such loads needs **90 tiles**. A **3,448 B** load at **874 clocks** needs **146 tiles**, or **292** for a pair. At those assumed costs these are illustrative minimum batch sizes, not acceptance criteria; actual service is uncalibrated. Keep the hot loop across many tiles and count the actual residency misses, rather than assuming one miss per token.

**PROJECTION overlap accounting:** compare serialized `compute + DMA` against an optimistic `max(compute, DMA)` only after measuring instruction progress. In the initial Tick model use the serialized bound or an explicit fetch-stall parameter and a single shared SP resource. Label every uncalibrated service as such. A successful resource schedule alone is not timing validation.

## Deterministic placement and runtime metadata

### Build contract

Use a separate executable-page manifest; `codesign/schemas/layout_overlay.schema.json` describes tensor-layout bindings and is not a microcode-page format. The authoritative inputs are ordered page IDs, source/build identities, resident and window reservations, page link addresses, storage order, entry symbols, legal transitions, required DMEM state and clobber ABI. Build order must not depend on filesystem enumeration, incidental map order, or nondeterministic search.

**PROJECTION — proposed tool pipeline:** implement the packer/checker in Go, reusing local utilities where useful. Emit linker fragments, page blobs, a big-endian descriptor table, a C/assembly header and a compact evidence manifest. Link each page at its actual execution address. Use separate load/file addresses for blob packing. Resolve resident symbols at build time and reject unresolved relocations. For half-slot experiments, emit a separately linked variant for each destination; a truly position-independent variant must use checked local branches and indirect calls through stable resident veneers. MIPS absolute jumps and address materialization do not become safe merely because the bytes fit.

The independent final-ELF check must inspect allocated section extents including padding, entry alignment, all relocations, and decoded control transfers. G3 includes manually encoded `.word` instructions, so relocation records alone are insufficient. Reject direct cross-page edges except declared resident gates; reject a destination intersecting the active resident/continuation interval; and validate computed-jump targets against the manifest's allowed-entry set. Keep disassembly and hashes of the actual emitted bytes. The static proof boundary remains explicit for data-dependent control flow.

**PROJECTION — first descriptor ABI:** use a **16 B** aligned active descriptor in DMEM with `rdram_phys:u32`, `imem_dma_addr:u16`, `dma_len_minus_1:u16`, `entry_pc:u16`, `abi_id:u16`, `page_id:u32`, serialized big-endian. The complete table can remain in RDRAM; do not automatically reserve a large DMEM array. For example **16 entries** cost **256 B**, material in Life's tight data map. A resident current-page identifier and generation/valid state must have their own declared storage or register reservation. The prototype uses a smaller prevalidated descriptor and is not this production ABI.

At runtime validate page ID, expected ABI, aligned physical source, effective transfer span, destination window and entry. Publish a page as executable only after completion; source buffers remain immutable until then. A DMA admission event cannot advance the residency generation. Error handling returns to an immutable halt/status path rather than entering a partially loaded page. RSP timeouts may not progress if instruction fetch stalls, so the CPU needs a bounded supervisory timeout as well.

### Fit with current layout and Tick tools

**VENDOR/DOC — LAYOUT:** layout-v2 already models distinct `rsp_imem`/`rsp_dmem` spaces, RDRAM backing, upload direction, ownership, and lifetime overlap. `check_layout.py:142–200` checks aligned SP transfers and region coverage. However, `check_layout.py:64–66` explicitly declines source-bound certification; `export_layout.py:1–5,31,72–77` only places RDRAM/cart regions and emits intentionally nondeployable previews. This proposal extends those contracts; it does not claim an existing production IMEM linker.

Emit the page manifest's storage, reservation, transfer and lifetime records into layout-v2. Extend lifetime modeling with **executable residency epochs**: a window is load-owned while the incoming page is pending, execution-owned after completion, and replaceable only after its final legal continuation has left. The source blob's lifetime covers the entire upload, and persistent DMEM covers the whole cross-page state lifetime. Code and data address spaces must remain distinct even when offsets match.

**PROJECTION — Tick changes:** add an IMEM-upload service kind carrying page ID, padded bytes, source/destination, running/halted mode, and provenance. Schedule it on the same SP DMA resource as data transfers; add an IMEM fetch-contention relationship and explicit page-entry dependency. Record queue wait separately from transfer service, and CPU-observed completion separately from hardware service. Keep PI interference conditional on the measured scenario. The scoped DMEM calibrations in `codesign/tick_e2e/service_catalog.py:181–209` are not interchangeable with IMEM uploads.

**PROJECTION — calibration discipline:** fit setup/rate/contention on a selected subset of sizes and loads, then hold out intermediate sizes, different page-switch frequencies, and full G3/Life schedules. Preserve error and unexplained residuals. Do not fit the pager to the aggregate token time or adjust unpriced work to make it match.

## Physical measurement plan: b-rx1p.2

This is a future console plan, not authorization or execution of a console session in this task. Start from `benchmarks/n64/rsp_dma_stopwatch_probe/main.c:155–188`, but place the code upload inside the timed interval. That existing probe explicitly loads IMEM outside its interval and cannot provide a pager latency.

### ROM, session and apparatus

The first executable statement of `main` must be `t64_crash_recovery_install();`, before status, debug, allocation or other initialization. Integrate normal `t64_status` reporting and the bounded recovery path. The host runner must use `scripts/sc64_lock.py::sc64_session`, `require_rom_status`, an explicit finite hold timeout, and its park/teardown mechanism; do not bypass reservation/device checks. Session acquisition, flashing, console access and parking were not performed for this design.

Record console/region, Expansion Pak, cart firmware/gateware or `unknown`, source revision, final ROM/ELF/page hashes, toolchain, linker script, PI timings, addresses, cache policy, RDP/VI/audio state and host USB/SD activity. Preallocate isolated source and result buffers, write back CPU sources, and defer logging/USB retrieval until after the interval. Compare a quiet baseline with explicitly named display/RDP/PI load conditions. Never silently change the system state halfway through a comparison.

### Test matrix

All proposed numeric settings in this table are **PROJECTION — experiment design**. Hardware alignment/capacity restrictions are VENDOR/DOC from SGI, as above.

| Slice | Proposed cases and control | What it establishes |
| --- | --- | --- |
| Halted upload | Aligned **8,16,32,64,128,256,512,1,024,2,048,4,096 B**, plus the actual linked suffix sizes and selected **±8 B** neighbors. CPU loads while SP is halted and drained; read back exact IMEM after completion. | Service curve without instruction fetch. The full **4,096 B** case is legal here because nothing executes in IMEM. |
| Running resident loader | Same legal sizes that fit a disjoint window, including a chosen maximum **3,840 B** only if the reserved loader fits **256 B**. No full-IMEM write while executing. | Transfer cost with fetch, entry visibility, permanent continuation correctness. |
| Unaligned characterization | Independently vary source/destination low-bit offsets **0–7** and requested lengths around aligned boundaries. Compute and guard the hardware-effective rounded span before every request. Use halted SP for broad/boundary cases; a live case must remain entirely disjoint from resident code. | Address masking/length rounding, with requested versus effective bytes recorded. Future production APIs should reject these inputs. |
| Compute overlap | Register-only scalar progress loop, independent vector computation, then a representative GEMV body; compare no DMA, serialized DMA, and disjoint IMEM prefetch. Check both computed result and progress count. | Whether useful instructions advance, not merely whether DMA is asynchronous. It distinguishes the SGI description from the F3 report. |
| DMEM competition | IMEM alone; DMEM alone; enqueue IMEM before/after an input or output transfer; then code load against the G3 **1,024 B** alternating weight path and a Life tile transfer. | Shared-engine queue delay, data starvation, and DMEM-port contention. These are queued/concurrent demands, not independent DMA engines. |
| PI competition | Quiet PI; fixed-size independent PI stream; representative interrupt-chained G3 PI; each repeated with/without DMEM work and useful RSP compute. Use the same sources, PI timing configuration and total PI bytes across paired runs. | Pairwise and combined interference, including CPU polling/interrupt effects. Do not infer the combined result from pairwise overlap. |
| Page protocol | Repeated A/B/A reloads at the same entry; residency hits; CPU restart; different code signatures; saved-state and DMEM guards; bounded failure injection before entry. | Stale instruction/cache visibility, stale returns, table/ABI errors and preservation of numerical results. |

**PROJECTION — sampling:** use **8 warmups** and **32 recorded trials** per initial valid cell, alternating comparison order; expand only noisy or disputed cells. Retain every raw trial, failures and outliers. A bounded initial matrix should resolve the core disagreement before adding all workload combinations. For tiny transfers, time a known repeated sequence as well as single operations, and report the actual number of transfers and residency misses. Pre-register calibration and held-out cells.

### Timing and correctness record

CPU Count brackets start/setup through observed completion, with an empty matched control and a separately identified launch/poll control. Preserve raw start/end values and wrap-safe differences. Do not call this isolated DMA service when it includes MMIO, polling, interrupts and setup. Record whether source cache work was inside or outside the interval.

**VENDOR/DOC — SGI pp.92,133–134:** RSP-side profiling can sample `DPC_CLOCK`, a **24-bit** shared RDP counter. It is not a dedicated automatically trustworthy RSP instruction counter. Establish its behavior under the chosen DP clock/freeze/idle state, handle wrap, and compare with a known work control and CPU Count. In loaded-RDP cases do not reset counters owned by the renderer. If counter behavior is unsuitable, retain Count plus useful-progress observations and mark RSP elapsed service unresolved.

Store a versioned record containing case/trial/page IDs; requested and effective addresses/lengths; queue state before/after issue; raw Count and DPC readings; progress-loop iterations/checksum; PI and DMEM bytes/completion; code signature; data and guard error counts; timeout/reset status; and physical/emulator provenance. Preserve raw bytes before derived summaries. Code readback while halted verifies the payload; executing the loaded page and checking its unique output verifies new-code visibility. A checksum alone is not a substitute for comparing all expected output bytes in correctness runs.

**PROJECTION — rejection rules:** any output/guard mismatch, unexpected page entry, overlapping live code write, unresolved ownership, or timeout fails that case. Do not “measure” executing-PC overwrite; it is undefined and does not answer a supported design question. Ares passing the functional sequence is useful preparation, never a physical bandwidth/overlap substitute.

## First larger implementation: b-rx1p.5

### G3 paired GEMV first

**VENDOR/DOC — G3 README:93–108,321–327 and `frontier.md:70–79`:** the older legacy two-command image is **3,664 B**; its expanded variants require **4,528 B** and **6,264 B**. The newer paired/tile-epilogue image is **3,808 B**. These are different configurations. Measure the final staged image because the build substitutes kernels and epilogues. An isolated loop fitting is insufficient evidence that the deployed image fits.

Separate the legacy/debug/setup/rare command code from the hot paired batch command before partitioning the inner loop. Try a specialized batch page for cached versus wide activations, matrix shape or epilogue, with the whole weight-prefetch loop resident. Additional code can buy independent load/MAC scheduling, fixed-bound unrolling, shape-specific tails and less generic dispatch. It does not buy more vector registers, DMEM, or independent DMA bandwidth. Preserve per-group rounding, accumulator width, constants, activation-cache validity and exact output bytes.

**ARES — old-body evidence, `frontier.md:16–21,70–79`:** retained w1 costs **803 body clocks**; screened expanded alternatives cost **797** and **799**. **PROJECTION — computed reductions:** only **0.7472%** and **0.4981%** versus w1, before dispatch/DMA. The expanded alternatives were rejected for total IMEM and were not delivered as bit-exact winners. Their isolated performance does not predict the newer paired path. Re-run the numerical oracle and timing on the exact selected implementation.

**PROJECTION — planning range:** target **0–3% isolated command-time reduction** from the first larger specialization, with a possible net regression once code loads and delayed weights are included. This is an engineering hypothesis, not an expected physical result supported by the older screening. Under an illustrative exposed-RSP fraction of **10–25%**, even a **3%** service reduction saves only **0.3–0.75%** of total wall time before pager overhead; if compute is hidden behind PI, the token-time gain can be absent. Measure the exposed fraction and page counts instead of claiming an unconditional token speedup.

**MEASURED-PHYS — workload context only:** `SPEED_PROFILE.md:293–299` and `/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/t75_pass28c_default_run_v1/result.json` give **777.0922608333336 ms/token**, **128 tokens**, physical/exact pass, on the synthetic untrained default (ROM `3ceabcfb`, ELF `2dcc96e7`). This aggregate is neither an IMEM transfer calibration nor RSP utilization. **PROJECTION — distinct Tick result:** `docs/research_notes/2026-11-11_path_to_2toks/03_tick.md:3,27–31,39` reports **774.089 ms** priced-only, with **66,219 priced** and **25,618 unpriced** events. Keep that uncertainty; do not use it as a physical pager baseline.

### Why Life and Composer follow

**VENDOR/DOC — fresh LIFE source build:** V31 text is **1,000 B**, including rspq's common code. Initialized data is **552 B**, BSS **3,104 B**: the brief's **3,656 B** is their sum. BSS actually begins at **0x230**, adding an **8 B** alignment gap, so DMEM high-water is **3,664 B**, with **432 B** free. A proposed **16 B** descriptor would leave **416 B** before other additions (**PROJECTION**). The final footprint, not just section sums, must control future buffer/table choices. This is the brief's V31 baseline pinned at `4d3bfe81`; another lane began changing its input buffering during this task. That concurrent work was left untouched, and its eventual footprint must be rechecked separately.

**VENDOR/DOC — LIFE `rsp_neural_l1.S:37–117`:** the **18-MAC** body is already unrolled; **5** hidden-neuron blocks and **8** cells remain looped. `V30_RSP_DUAL_ISSUE_PLAN.md:13–22` already places neural work after fine tiles become idle, at macro-phase boundaries. More code could specialize those loops or add later neural phases, but use the existing headroom first. Paging every fine tile would introduce unnecessary state/data churn. Retain the CPU pack/writeback, rspq completion, invalidate and independent exact-result checks in `rsp_neural_l1.c:15–32`.

**VENDOR/DOC — NC map/source:** Composer's existing text is **824 B**, with actual DMEM extent **1,744 B**. Its dot loop still has explicit load-hazard nops and is described as a correctness primitive. Optimize/schedule it within the current image before adding paging. A host arithmetic test that never executes RSP code cannot certify either kernel's pager.

## Build-only prototype and verification

The companion `benchmarks/n64/rsp_imem_paging/` contains a minimal permanent loader outline and GNU linker `OVERLAY`/`NOCROSSREFS` fixture. It directly exercises a key placement hazard without any console or emulator access.

**VENDOR/DOC — fresh build using `mips64-elf-gcc` tool identifier 16.2.0 and GNU ld 2.45:** the aligned resident payload is **80 B** inside a **256 B** reserved window. Both pages link at **0xA4001100**; each extracted page is **2,304 B**. The **4,608 B** page aggregate exceeds IMEM, allocated section sum is **4,688 B**, and packed load span including the reserved gap is **4,864 B**. Most page bytes are padding: this demonstrates placement, not a useful expanded kernel or a speed gain. The source explicitly assumes a prevalidated descriptor and exclusive DMA ownership.

The positive link/extraction checks pass. Negative links reject a relocation between mutually exclusive pages and resident growth into the replaceable window. These are meaningful placement checks, but `NOCROSSREFS` cannot prove numeric/encoded jumps, arbitrary computed control flow, runtime descriptor validity, code visibility, physical overlap or the absence of a live-PC overwrite. No runtime result is claimed. The production manifest, ABI and execution validation remain the implementation scope of b-rx1p.3.

Reproduce the focused fixture:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
make -C benchmarks/n64/rsp_imem_paging test
```

Reproduce the pinned Life footprint independently, with outputs in scratch (extracting the source avoids concurrent main-checkout edits):

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
mkdir -p /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro
git show 4d3bfe81:experiments/neural_life/rsp_neural_l1.S > /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/life_v31_at4d3.S
/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-gcc -march=mips1 -mabi=32 -Wa,--fatal-warnings -I/Users/tech/.local/share/n64-toolchain/mips64-elf/include -L/Users/tech/.local/share/n64-toolchain/mips64-elf/lib -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -Wl,-Map=/Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/life_v31.map -o /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/life_v31.elf /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/life_v31_at4d3.S
/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-objdump -h /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/life_v31.elf
```

The prototype build, disassembly review and fresh Life link were completed. The files in the private results symlinks were not staged. No console, SC64, model server or emulator was used.

**Single next step:** b-rx1p.2 should implement and run the paired halted-versus-running IMEM upload/progress probe under `sc64_session`, resolving instruction-fetch interference before choosing a prefetched-half runtime. The default implementation direction for b-rx1p.3 remains a resident fixed-window pager, with G3 batch/phase specialization as b-rx1p.5's first consumer.
