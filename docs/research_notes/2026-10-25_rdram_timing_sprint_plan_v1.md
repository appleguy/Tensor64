# RDRAM timing sprint plan v1

Date: 2026-10-25 PDT
Status: **plan committed before any new ROM; execute after the FFN 1024/1088 job**. No ROM was built, uploaded, or run for this plan.

## Owner direction (verbatim)

> RDRAM timing sprint (detailed, after job 1; plan it while the predictor's registration is pending)
> Invest a detailed sprint on testing more aggressive RDRAM timings. Idea to use: separate each memory chip in the address space so a corrupted chip's region is isolated from your code, stack, harness and ROM-critical data (keep those in a chip left at default timing), which makes corruption more likely recoverable with a soft reboot (SC64 AUX reboot, scripts/sc64_console_reset.py).
> Read /Volumes/NVM/n64-research (AGENTS.md, skills n64-rdram-and-ri, n64-physical-measurement) and the repository RDRAM and RI notes (rg RI_ docs/research_notes). Write and COMMIT the plan before any ROM: the chip-to-address map (which RDRAM device covers which ranges with and without the Expansion Pak), the registers or fields to change (documented RDRAM device and RI configuration only, one field per run), the step ladder from the default toward more aggressive, the integrity patterns per step (walking ones, address-in-address, refresh stress across idle intervals, concurrent PI and SP DMA), pass, fail and recovery criteria (soft reboot recovers = recorded; a state needing a physical power cycle = stop the sprint, NEEDS-OWNER, mail fleet-operator), and what throughput you will measure (bandwidth and latency measured on the console, never guessed). One variable per run; stop escalation at the first unrecoverable state; keep failed runs; cool-down between steps. Hardware safety: no undocumented registers, no repeated runs past instability signs. Report what recovered, what did not, and the fastest setting that stayed correct for each chip. A ChatGPT use for a blind review of the plan is a good one.

## Scope and evidence boundary

The sprint follows the FFN 1024/1088 paired physical run. It does not delay that run. The RAS work below uses only the existing identified SC64A9NQ69 N64 + 8 MiB Expansion Pak setup unless a separate no-Pak run is specifically scheduled. The current no-Pak map is source-derived, not a physical measurement of this console without its Pak.

Physical measurements remain specific to the identified console, cart, ROM, and firmware. Register arithmetic, vendor part-family data, source code, and emulator behavior are not physical timing results. Do not claim a faster setting from a shorter programmed delay; compare measured latency and bandwidth against a same-ROM boot-timing control.

## Address map and safe timing domains

| Configuration | Physical RDRAM offset range | Register selector / observed chip ID | Evidence and limit |
|---|---:|---|---|
| 8 MiB with Expansion Pak | 0x000000–0x1FFFFF | 0 / chip 0, onboard | MEASURED-PHYS on SC64A9NQ69; 2 MiB region |
| 8 MiB with Expansion Pak | 0x200000–0x3FFFFF | 2 / chip 2, onboard | MEASURED-PHYS on SC64A9NQ69; 2 MiB region |
| 8 MiB with Expansion Pak | 0x400000–0x5FFFFF | 4 / chip 4, Pak | MEASURED-PHYS on SC64A9NQ69; 2 MiB region |
| 8 MiB with Expansion Pak | 0x600000–0x7FFFFF | 6 / chip 6, Pak | MEASURED-PHYS on SC64A9NQ69; 2 MiB region |
| 4 MiB without Expansion Pak | 0x000000–0x1FFFFF | 0 / chip 0, onboard | SOURCE-DERIVED from pinned libdragon boot mapping; not measured on this console without the Pak |
| 4 MiB without Expansion Pak | 0x200000–0x3FFFFF | 2 / chip 2, onboard | SOURCE-DERIVED from pinned libdragon boot mapping; not measured on this console without the Pak |

Pinned source `libdragon trunk@e356bf3f56f7afbf7e5246329562f145965cfdfc` maps each callback chip at `chip_id * 1 MiB` for 2 MiB (`boot/ipl3.c:229-238`); its RDRAM initialization advances 2 MiB chip IDs by two and stops when the next device is absent (`boot/rdram.c:410-457`). The 2026-10-20 physical inventory found selectors 0, 2, 4, and 6 on the 8 MiB setup, each with 2 banks, 512 rows, and 2 KiB pages (`docs/research_notes/2026-10-20_rdram_physical_answers_v1.md`, lines 45-90).

The Pak is one timing domain for this sprint: selectors 4 and 6 both read DEVICE_ID 4, and the prior Pak RAS write changed readback on both dies. Do not report them as independently tunable. The onboard selector 2 remains individually addressable. Selector 0 is the recovery island and stays at IPL3 timing; this sprint will report its aggressive frontier as **not tested**, not infer one. The four-region layout and coupled Pak IDs are from the named physical console, not a guarantee for every Expansion Pak.

## Critical safety change before a timing ROM

Do not reuse the existing `benchmarks/n64/rdram_ras_probe` ROM for a Pak timing write as-is. Its source comment records code/data/heap below 512 KiB in chip 0 but the stack at the top of chip 6; that puts the stack inside the Pak timing domain (`benchmarks/n64/rdram_ras_probe/main.c`, opening safety comment). The 2026-10-21 Pak run then corrupted memory and crashed during the combined 1/1/1/1 setting; the prior write affected both Pak dies.

Before building a new write-enabled ROM, move and verify **all** executable code, exception/recovery path, stack, globals, harness buffers, host-output buffers, DMA descriptors, and other ROM-critical state into a reserved region of chip 0. Prove the linked addresses and runtime stack/buffer addresses from the ELF/map and a read-only startup inventory. Per repository AGENTS.md, call `t64_crash_recovery_install()` as the first executable line of each benchmark `main()` and link `crash_recovery.o` plus `sc64aux.o`. Keep chip 0 at boot timing. For an onboard chip-2 trial, write only selector 2 and test addresses 0x200000–0x3FFFFF. For a Pak trial, treat 0x400000–0x7FFFFF as one coupled target and keep the safe island in 0x000000–0x1FFFFF. If any live state cannot be proven outside the target range, stop before the first write.

On every trial, capture raw RI and per-selector RDRAM registers first. Preserve the IPL3 baseline and restore it on normal completion. A warm/AUX reset can preserve the changed timing; the new ROM must restore the captured baseline at startup before doing any other target access, and its crash path must not depend on the target region. Do not change address mapping, current control, device mode, delay, refresh interval, minimum interval, or any undocumented register.

## Fields and bounded step ladder

### Reviewer correction: per-device RAS versus global RI refresh

The chip-0 safe island isolates code and live runtime state only from a per-device `RDRAM_RAS_INTERVAL` change applied to another RDRAM selector. It does not isolate chip 0 from the global `RI_REFRESH` register. A CleanDelay or DirtyDelay change can affect refresh behavior across all devices, including the chip-0 island; the island therefore provides no chip-level corruption containment or guaranteed soft-recovery path for an RI refresh trial. Keep RI refresh as a separate, system-wide exposure phase with its own committed prediction. Do not describe chip 0 as protected during that phase, and stop on any integrity loss, timeout, or crash. Recovery must be observed and recorded, never assumed from the island layout.

Before any write-enabled RAS ROM, the read-only inventory must pass with the same build lineage and prove the runtime chip-0 addresses. The current diagnostic build's link map places `__text_start=0x80000400`, `__text_end=0x8001ad50`, `__data_end=0x80020a90`, `__bss_end=0x80022a60`, and `__stack=0x801f0000`: text, data, and BSS end below physical `0x080000`, while the stack is at physical `0x1f0000`, inside chip 0 (`0x000000–0x1fffff`). Mutable globals, scratch arrays, and buffer state are mapped into `.data`/`.bss`; `g_ovh_buf` and the chip-0 canary also have explicit runtime addresses in `ADDR`. The heap must be capped at physical `0x080000`; runtime `heap_end`, `heap_top`, stack, text/data/BSS ends, buffer addresses, all four RAS selectors, and the canary must be checked by the strict read-only capture. Software DMA state and pointers are in chip-0 code, data/BSS, and stack; the target DMA destination is deliberately in the device under test, while its source resides in cartridge ROM and SP transfer scratch is in SP DMEM. This is a static build/source proof pending the diagnostic's runtime strict pass, not yet a physical run result. No write-enabled ROM may be built or uploaded before that proof and this amended plan are committed.

The planned seven timed windows per condition are enough for a compact descriptive comparison, not a reliable tail estimate. Report every raw window, median, range, and empirical p95; label p95 **descriptive and low-confidence**. Do not use the seven-window p95 alone as a correctness gate or claim of a stable tail-latency distribution. Integrity, register readback, DMA status, and recovery criteria remain the pass/fail gates.

Only documented fields in `RDRAM_RAS_INTERVAL` (device register 6) and, in a separate later family, `RI_REFRESH` are in scope. Nintendo's captured `rcp.h` separately names the RI register group and `RI_REFRESH_REG` (CVS 1.21, lines 792–811; corpus note `n64-reference/manuals/nintendo/RCP_HEADER_SOURCE_NOTES.md`, “MI and RI register groups”). RAS values below use the project's decoded field order: precharge / sense / implicit restore / explicit restore.

**RAS phase.** The measured boot value on the identified console is `1/7/10/4` (`0x040a1c10` byteswapped register readback). Prior physical work already found:

- Chip 2: each field individually reached 0; combined `1/1/1/1` passed the recorded full check and 3 s dwell; combined `0/0/0/0` failed.
- Pak selectors 4+6: each field individually reached 1; combined `1/1/1/1` failed on all 25 recorded boots. This is a hard stop for that failed setting, not a reason to repeat it.
- On passing settings, prior row-miss latency changed only -0.03% to +0.09% on chip 2 and -0.014% to +0.009% on the Pak; no timing speedup was established.

These are MEASURED-PHYS results in `docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md`, §§8-28. Do not rerun the failed `0/0/0/0` or Pak `1/1/1/1` candidates. For the new Pak composite frontier, the only planned path is a sequence of separate ROM runs, each changing one field from the last passing state:

1. Verify baseline `1/7/10/4`; no writes in the read-only inventory phase.
2. `1/2/10/4`: change only sense, 7 → 2.
3. `1/2/2/4`: change only implicit restore, 10 → 2.
4. `1/2/2/2`: change only explicit restore, 4 → 2.

The candidate value 2 is a bounded experiment point below the boot value and above the previously tested per-field floor of 1. It is not a claimed safe value. Run each candidate once; proceed only after the preceding candidate passes the entire integrity and recovery check. Stop this Pak ladder at its first error, corruption, timeout, or crash. Do not continue to a lower value or rerun the failed candidate. Chip 2's prior `1/1/1/1` is the current fastest tested correctness point; this sprint may use it as a baseline/soak control but will not go below the already-failed all-zero combination.

**RI refresh phase.** Only after the RAS phase completes without a recovery event and a separate recovery decision is recorded, test the named `RI_REFRESH` CleanDelay and DirtyDelay fields independently. Keep refresh enable, optimize, multibank, and every other bit at the captured boot value; bit 16 is recorded but masked when comparing because prior captures show it changes as a phase bit. Start from CleanDelay 52 and DirtyDelay 54. For one field at a time, descend by one count per run, with a four-count maximum for this sprint: Clean 52→51→50→49→48, then restore it; Dirty 54→53→52→51→50, then restore it. This cap bounds the experiment and is not a datasheet safety limit. Do not change both delays in one run. Stop earlier on the first instability or if the measured gain is not resolvable.

Before each new physical arm, record the exact field/value, expected correctness/latency/bandwidth outcomes, uncertainty, and feature-domain limits. A committed Tick prediction is optional under the later verified owner answer `qitem-20261028053643-rdram0001`; if present, score it separately after capture. The RAS prior predicts no measurable latency gain within the prior probe's resolution; it does not predict that the new combined Pak setting is safe. Do not substitute a host or emulator result for a physical measurement.

## Integrity and measurement protocol per candidate

Run every console operation under the unified `sc64_session` lock and its pinned park-ROM teardown. Keep console, Pak, SC64 firmware/gateware, SD card, ROM/toolchain hashes, VI-off state, test addresses, alignment, cache state, and PI/SP payloads fixed. Use one field/value as the independent variable. Keep logging outside timed windows. Cool down for at least 60 s between distinct timing steps and record ambient temperature when a sensor is available.

At boot timing and after each candidate, perform and preserve raw results for:

1. Zeroes, ones, `0xAA/0x55`, walking-one and walking-zero words, address-in-address and inverse-address, plus seeded PRNG patterns with full-region CRC. Exercise cached and uncached aliases with explicit writeback/invalidate and verify first error address/value.
2. Refresh dwell: write a known pattern, leave refresh enabled with no target writes for 1 s, 10 s, then 60 s, and verify the full target region after each interval. Run the same intervals at boot timing for the paired control.
3. PI→RDRAM and SP-DMA transfers independently, then concurrent PI and SP DMA using preallocated, disjoint target buffers. Verify payload CRCs before and after; record all requested/completed bytes and busy/error status.
4. Timed, VI-off CPU uncached row-hit and row-miss loads; cached 16-byte line fills; sequential CPU read/write bandwidth; PI→RDRAM bandwidth; RDRAM↔SP-DMEM DMA bandwidth; and PI+SP concurrent bandwidth. Record raw CP0 Count ticks, byte counts, per-window latency samples and p50/p95, DMA status, and external time calibration. Report decimal MB/s derived from captured bytes and measured elapsed time; do not infer bandwidth from register settings or datasheets.

Use the same fixed repetition count for baseline and candidate, with 7 timed windows per condition after integrity passes. Any candidate's gain must exceed the paired measurement uncertainty to be called faster. Otherwise report unchanged or inconclusive; the prior RAS study is evidence against expecting an improvement.

## Decision, failure, and recovery rules

- **Pass:** every word and CRC matches; all read-only registers match the intended one-field delta (and no other unplanned changes); protected chip-0 canaries remain exact; PI and SP data match; no new bus error or timeout occurs; dwell checks pass; and the known-good timing is restored and read back at end.
- **Fail:** any data mismatch, CRC error, unexpected register change, new error/status, DMA timeout, guest exception, or missing strict capture. Keep that raw run and its ROM/log hashes. Do not repeat the failing candidate or continue its aggressive ladder.
- **Soft recovery:** use the existing SC64 session teardown/park path, then `python3 scripts/sc64_console_reset.py` if required after the lock is released. Re-read registers and verify boot timing plus target-region integrity. Record whether AUX/soft reboot restored operation and whether the timing register required explicit ROM restoration.
- **Unrecoverable:** if operation requires a physical power cycle, stop the entire sprint, set `NEEDS-OWNER` in the lane check-in, and mail fleet-operator once. Do not attempt another timing arm or power-cycle recovery autonomously.
- Preserve all failures and raw captures in the lane's NVM scratch and the established private physical-evidence store; do not stage raw/private captures in Git. The result note reports the fastest *tested and passing* setting by independently addressable domain, what failed, what recovered, and the setup limits. It must say chip 0 was left at boot timing and Pak chips 4/6 were coupled.

## Source record

- Physical geometry, per-selector registers, Pak ID anomaly, and measured access behavior: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md`, lines 45–90 and 150–164 (MEASURED-PHYS for SC64A9NQ69 with 8 MiB Pak).
- RAS per-field and combined outcomes, Pak coupling, recovery/crash-loop finding, and no-latency result: `docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md`, lines 8–28 and 59–64 (MEASURED-PHYS on the named console).
- Pinned source-derived address map: private local corpus snapshot `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/boot/ipl3.c:229-238` and `.../boot/rdram.c:410-457`, revision `e356bf3f56f7afbf7e5246329562f145965cfdfc`; it is implementation evidence, not a physical result.
- RI versus MI register naming: `/Volumes/NVM/n64-research/n64-reference/manuals/nintendo/RCP_HEADER_SOURCE_NOTES.md`, “MI and RI register groups”; Nintendo/SGI `rcp.h` CVS 1.21, private HTML lines 792–811. This establishes the named SDK register group, not physical timing safety.
- Existing safety limitations and write gating: `docs/N64_RDRAM_RI_TUNING_PLAN_2026-10-04.md`; `benchmarks/n64/rdram_tuning.c` (documented field descriptors; device-register writes remain raw/high-risk in the generic helper).
