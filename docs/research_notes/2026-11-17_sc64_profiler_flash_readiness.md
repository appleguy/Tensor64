# SummerCart64 profiler flash-readiness evidence, 2026-11-17

**Release status: HOLD.** The 2026-11-13 JED 4d450c6e physically booted a profiler guest, with separate FIFO loss. The later 2026-11-14 JED 76ef313f was flashed in update package 99921158, and the observed guest subsequently printed only “[Debug]: Started”; AUX Halt/Reboot were unresponsive. Its CIC state was **step 8, Compare algorithm**, which is normal compare mode, not CIC Die/invalid region. A second episode of CIC Die on **both** profiler and stock firmware disappeared after cartridge reseating. Neither a routing defect nor a contact/reset-state defect is established as the sole root cause. Never flash merely because a synthetic simulator reports PASS.

## Reproducibility and hardware distinction

- The physically booted image came from the earlier profiler RTL SHA prefix d74a900a, not the later in-place-edited 80c9371c. The sole original RTL tree change between the good booted and failed summary variants was n64_profiler.sv. PI, CIC, MCU, SD/USB/SDRAM RTL and pin constraint files match, including all 206 physical pad assignments and PI/CIC IOLOGIC FF packing. Placer/router changes remain real: failed-image internal IOLOGIC-to-logic /RD +0.438 ns, ALEL +0.672 ns, PI AD2 +1.338 ns, PI AD15 +1.274 ns. Those internal route changes are not, without an N64 electrical timing model, proof of a physical timing violation.
- Both reference routed netlists passed earlier licensed ModelSim MAX-SDF synthetic eight-ROM-read tests. That test deliberately excluded the real N64 PIF and guest boot state, so it cannot discriminate the hardware outcomes.
- The source-level real SERV/cic-rv32i handshake reaches step 8 at bit 135 for **both** sources using 8 us PIF DCLK half-period, over DIO/DCLK skew values -1000, -500, -250, 0, +250, +500 and +1000 ns (14/14 PASS). Primary sources include N64brew Checking Integrated Circuit and source-pinned UltraCIC-III: cart edge #43 is PIF DCLK, #18 is DIO, CIC clock is two AVR clocks, and the PIC get_bit routine samples DIO after DCLK falls. The **absolute** 8 us half-period is the source testbench’s deliberately generous functional stimulus, NOT measured N64 electrical timing; this cannot be sold as a real-world setup/hold qualification.
- The 2026-11-14 uploader log reports no AUX Halt/Reboot replies and the guest only “[Debug]: Started”. The updater runbook specifically required after owner cold power-cycle: upload park ROM, restore Bootloader -> ROM, **then press physical N64 RESET**, because power cycling can return boot mode to Menu from SD card. No receipt proving that final post-upload physical RESET could be found. This makes incomplete reset/boot configuration a credible first hardware discriminator. A source- or router-level regression remains a credible competing cause.

Evidence is private, not copied into Git: /Volumes/NVM/Tensor64-Private/working/sc64_fpga_profiler_v1/src_prof_cic_safe/RESULT_B.md, src_prof_summary_c1/RESULT_T5.md, and src_prof_summary_c1/sim/flash_readiness_20261117. Hardware logs: /Volumes/NVM/Tensor64-Private/working/sc64_profiler_flash_pkg_20261111/OUTCOME.md and flash_B_20261114.log, /Volumes/NVM/Tensor64-Private/working/b-7bk-profiler-flash-test-20261113-225104b/guest_usb.log, /Volumes/NVM/Tensor64-Private/working/profiler-summary-4k-20261114b/{upload.log,guest_usb.log}.

## Gateware and timing

Candidate C1 SD-safe trimmed seed27: 3,318 of 3,432 SLICE; 5,120 of 6,864 LUT4; 20 of 26 block RAMs. Prior TRACE: 99.990 MHz, 2 setup failures, 24 synthetic n64_* input hold failures, **23/24** original booted NET delay ceilings. All 24 synthetic INPUT_SETUP-to-internal-100MHz CLKNET assumptions are **not justified** for asynchronous N64 PI/CIC/SI inputs. A private isolated candidate LPF removes them while retaining the original 24 MAXDELAY NET preferences, the real 100 MHz generated-clock requirement and the SDRAM bus constraints. Re-analyzing the seed27 routed NCD against this clean PRF yields 99.990 MHz, 2 setup errors, **zero reported hold errors**, 23/24 NET budgets. The /RD NET is 1.247 ns against the booted limit of 0.931 ns (+0.316 ns). Zero reported hold is not proof of a verified external setup/hold envelope; measure PIF/N64 pad arrival and drive timing separately.

Distinct placement seeds on the same trimmed MAP with the corrected PRF were routed and TRACE-scored. Results and exact seed list remain under the private run directory. At least one exceeded 100 MHz (seed31 100.150; seed41 100.796), but both violated NET ceilings, as did earlier seed27. The 110 MHz aspiration and >=10% free SLICE goal (<=3,088 used) remain unmet. The remaining 230-SLICE headroom deficit cannot be repaired by random placement alone; feature-preserving RTL/arch optimization and rerouting would be needed. No new JED is approved or flashed.

The 24 physical async input NET budgets are not equivalent to valid clock-relative INPUT_SETUP constraints. A timing-closed candidate must meet >=100 MHz with **0 setup, 0 valid hold, and 24/24 original NET budgets**, plus post-route min/max CIC/PIF behavior and exact PI/USB functionality. The existing verification suite correctly exits a nonzero release gate on C1 failure.

## Stock firmware integrity and USB recovery boundary

Preserved stock firmware was read back independently twice in the prior authorized work, each 2,179,072 bytes with SHA-256 **a18e37fa61f89293e0b71ba3f245ba79164c651238d77a0ed1ef46615e1f412a**. A separate historical stock-restore readback matched exactly. Use scripts/sc64_firmware_verify_offline.sh to verify the two backups bytewise, SHA-256, length and offline sc64deployer firmware info metadata (MCU 0x8000, FPGA 0x2BFC0, bootloader 0x1E0000). It never connects to SC64. Positive and negative (corrupt backup) tests have been run.

Do **not** mislabel sc64deployer firmware backup as read-only to the cartridge: that operation resets cart state and stages into cartridge SDRAM even when it does not intentionally program flash. Thus a new live backup is outside this brief's strict prohibition on cartridge writes/state changes. The active cartridge was neither queried nor modified in this lane.

Recovery, if the owner separately authorizes it in a later session, is to lock the uniquely identified SC64 via scripts/sc64_lock.py sc64_session, update firmware with the saved stock image using the documented USB updater, never unplug during flash, have owner cold power-cycle, restore park ROM and Bootloader -> ROM configuration, then press physical N64 RESET and obtain a real guest boot. Any such firmware update **writes persistent firmware**. Recovery via USB may fail if USB/MCU cannot enumerate: no guarantee, no blind retry, no unapproved JTAG. The detailed owner-only A/B-A and exact recovery packet is in the private run folder FLASH_PACKET.md. Every experimental flash needs a separate explicit owner decision. The known-good JED 4d450c6e867ae009b8a1c5a75b7ffea0a7493748001506060208174be2ce5eb9 must remain untouched.

### Independent retained TRACE error attribution (2026-11-18)

The [offline auditor](../../benchmarks/n64/sc64_profiler_probe/fpga/audit_retained_trace.py)
reparsed the 17 retained corrected-constraint C1 routes from TRACE/PAR
and pinned the LPF, status and report hashes in the
[receipt](../../benchmarks/n64/sc64_profiler_probe/fpga/retained_trace_audit.json).
It requires one scored result per original NET budget and distinguishes
system-clock setup from the aggregate TRACE “setup” count, which also
includes MAXDELAY violations. All 17 used 3,318/3,432 slices; 0/17
passed the combined timing gate.

| Seed | Clock Fmax | Clock setup errors | Hold errors reported | NET pass | Aggregate TRACE setup errors |
|---:|---:|---:|---:|---:|---:|
| 27 | 99.990 MHz | 1 | 0 | 23/24 | 2 |
| 31 | 100.150 MHz | 0 | 0 | 21/24 | 3 |
| 41 | 100.796 MHz | 0 | 0 | 18/24 | 6 |

Seeds 31 and 41 satisfy the internal 100 MHz preference; **every**
aggregate setup error on those routes is a NET violation. The /RD
budget fails in 16/17 routes (including both clock-clean routes),
followed by PI AD4 in 13/17, AD8 in 11/17 and ALEL in 10/17. The only
/RD pass is seed 47, which misses six other NET budgets and reaches
78.839 MHz. Prioritize PI ingress placement/coupling in any next
isolated comparison; profiler counter optimization alone cannot be
credited with a NET win, and more random seeds cannot fix mapped area.
Retain the 24 original constraints and compare against the stock path.

No reason to install a faster simulator at this stage. The completed
licensed min/max boot simulation fails to distinguish the known-good
and failed images; fidelity, not runtime, is the current simulation
blocker. Revisit a tool installation only if runtime prevents execution
of a better discriminating fixture. Zero reported hold errors here
does not prove external pad timing or make an image flashable.

### Retained SDF ingress decomposition (2026-11-18)

An independent hash-bound replay of the three retained Diamond annotations
(booted, failed, and trimmed C1 seed 27) resolves all 24 constraint nets to
their physical pad cell, PADDI-to-IOLOGIC DI arc, and IOLOGIC IN-to-logic
fanout. All 24 booted maximum fanout delays exactly reproduce the clean LPF
ceilings. The **pad IOPATH and PADDI-to-DI** triplets, for both transitions at
all three annotated corners, are identical across all three artifacts for
**24/24** nets. The failed artifact exceeds 13 of the booted maxima, led by AD2
**+1.462 ns**, AD15 **+1.441 ns**, ALEL **+0.714 ns**, and AD4 **+0.680 ns**;
/RD is **+0.479 ns**. These are extrema over each complete routed fanout,
not the prior comparison of specific corresponding routes. Fanout sizes
also change, so an extreme difference does not necessarily identify the
same sink across images.

C1 seed 27 exceeds only **/RD (+0.316 ns, 1.247 vs 0.931 ns)**; it agrees
with the clean TRACE NET audit but still fails internal setup and the slice
headroom requirement. The annotated regression localizes after IOLOGIC on
these artifacts, making /RD placement and routed fanout a sharper offline
target than changing pad assignments. It establishes neither the external
PI arrival/setup/hold envelope nor causality for the failed physical boot.
No same-corner shipped-stock SDF is retained in this packet. Flash hold
and physical recovery/admission gates remain unchanged.

Receipt and replay: `benchmarks/n64/sc64_profiler_probe/fpga/retained_sdf_audit.json`;
`python benchmarks/n64/sc64_profiler_probe/fpga/audit_retained_sdf.py <flash_readiness_20261117>`.

### /RD sink cross-check against routed Verilog

The new [endpoint receipt](../../benchmarks/n64/sc64_profiler_probe/fpga/retained_pi_read_endpoint.json)
joins the hash-bound SDF to the corresponding routed Verilog for each
image. In all three, the **only** IOC-to-logic /RD sink is M0 of the
packed PI synchronizer slice. M0 is the post-IOLOGIC
`n64_pi_read_ff[0]` net, and Q0, M1, Q1, F0 and clock preserve the
same logical connections to `n64_pi_read_ff[1]`, `last_read` and
`read_opc_0`. The instance numbers differ (1654/1658/1435), but the
function and single-sink fanout agree. Worst-corner /RD delay across
these same logical endpoints is 0.931 / 1.410 / 1.247 ns, respectively.

For an isolated next route experiment, constrain the **logical PI
synchronizer sink** near its existing IOLOGIC and keep the stock PI
clock/pad configuration and all 24 NET budgets fixed; do not constrain a
stale numbered slice or treat profiler input fanout as the /RD cause.
Compare against an untouched placement control before attributing a
win. This check neither identifies the physical coordinates nor
establishes the external electrical margin, a boot cause, or a
flashable image. No routing, simulator, USB or flash operation was
performed for this audit.

### Placement control: preserve the routes leaving the /RD slice

The [neighbor receipt](../../benchmarks/n64/sc64_profiler_probe/fpga/retained_pi_read_neighbors.json)
starts at the same SDF/Verilog-matched slice. It retains both corners and
transitions for the local feedback and outgoing arcs. All three use the
same annotated PLL-to-clock delay (worst 1,508 ps) and cell IOPATHs;
the routing differences extend beyond the /RD input.

| Image | /RD IN → M0 | Q0 → M1 (same slice) | Q1 external fanout max (2 sinks) | F0 external fanout max (3 sinks) |
|---|---:|---:|---:|---:|
| Booted | 931 ps | 805 ps | 1,270 ps | 1,548 ps |
| Failed | 1,410 ps | 443 ps | 615 ps | 793 ps |
| C1 seed 27 | 1,247 ps | 443 ps | 596 ps | 805 ps |

These are route extrema, not through-path slack; the outgoing extrema
can be at different numbered destinations. A closer /RD placement could
give back the faster internal and outgoing routes. Score those arcs
alongside the 24 ingress budgets and global clock setup/hold in the
unchanged-placement control versus the constrained route. A copied
booted slice location alone is not a demonstrated improvement. No
place-and-route or simulator run was made, and no flash gate changes.

Replay `python benchmarks/n64/sc64_profiler_probe/fpga/audit_pi_read_neighbors.py
PRIVATE_FLASH_READINESS_ROOT`.

### Candidate physical sites from retained TRACE

The physical Connection rows resolve all 17 C1 sinks from
`IOL_B13A.IN` to the matching slice's `M0`. The hash-pinned booted
TRACE used a permissive report-only ceiling to print the path; its
**observed** 931 ps, not that ceiling, is the budget.

| Retained case | Slice input | /RD delay | Full C1 timing |
|---|---|---:|---|
| Booted profiler | `R25C13D.M0` | 931 ps | Reference only; different mapped design |
| C1 seed 27 | `R25C9C.M0` | 1,247 ps | 99.990 MHz, 23/24 NETs |
| C1 seed 47 | `R24C13C.M0` | 931 ps | 78.839 MHz, 18/24 NETs |

Use untouched seed 27 as the matched control and **`R24C13C` as the
first single-site perturbation**: seed 47 proves C1 used this site for
the intended endpoint and met the /RD budget, not that any other C1
placement can move there without conflict. The booted site was not
visited in 17 C1 routes; leave it as a secondary candidate pending a
site availability and packing check. Before interpreting a route,
verify that the tool honored the constraint on the **logical** sink,
not a numbered exported simulation cell. Keep the pinned map/PRF and
seed fixed except for the single placement constraint. Re-score all
24 NETs, global setup/hold, neighboring Q0/Q1/F0 routes, and utilization;
seed 47 itself is not a release candidate. No location constraint was
applied and no hardware, routing, or flash operation was performed.

Replay `python benchmarks/n64/sc64_profiler_probe/fpga/audit_pi_read_sites.py
PRIVATE_FLASH_READINESS_ROOT PRIVATE_SIM_T4/booted_net_probe.twr`.

### Matched CPU-only placement experiment, 2026-11-18

Diamond `ncdread` identified the packed component from its logical
M0 net and REG0 primitive in the original map. In the seed-27 control,
the intended site was occupied by a different PI slice (ALE/decode
logic); the unconstrained map had no fixed occupant there. We ran one
CPU-only Diamond 3.13 route, with the same map, cost seed and PAR
command, adding only a `LOCATE COMP` for the verified read slice. Both
the routed NCD dump and TRACE confirmed the constraint was honored.

| Seed 27 | /RD | Original NET budgets | Fmax | Internal setup errors | Reported hold errors |
|---|---:|---:|---:|---:|---:|
| Retained control | 1,247 ps | 23/24 | 99.990 MHz | 1 | 0 |
| `R24C13C` LOCATE | 931 ps | **24/24** | 94.589 MHz | 12 | 0 |

The worst reported internal setup violation changed from **1 ps**
(SD RX FIFO count to clock stop) to **572 ps** (flash arbiter address
to flash controller counter). The constrained route uses the same
3,318/3,432 slices; **it is not a release candidate**. This separates
the ingress problem from the global clock and area gates. It does
not establish whether a local Q0/Q1/F0 penalty contributed; no new
SDF was generated. Preserve this as the first all-NET timing control,
not an image to flash or a reason to retry arbitrary seeds. The next
comparison needs a bounded change aimed at the clock paths or mapped
area while preserving the all-NET ingress result.

Receipt: `benchmarks/n64/sc64_profiler_probe/fpga/pi_read_placement_receipt.json`.
Replay the read-only scorer `score_pi_read_placement.py PRIVATE_FLASH_READINESS_ROOT
PRIVATE_FLASH_READINESS_ROOT/site-ncd.rhrUhw`. There was no console, GPU,
flash, or release packaging action.

### Seed-27 internal-clock path attribution, 2026-11-18

The retained TRACE was capped at ten verbose items per preference. Of
the constrained run's **12** 100 MHz setup errors, all **10** detailed
paths start at the flash arbiter address and end at the flash controller
counter or state (nine distinct logical endpoint pairs). Two errors
have no endpoint detail; the report cannot rule out another cone. The
control's only error is still the SD receive FIFO to clock-stop path.

Nine failing paths share a **2,299 ps** route from the end of the
flash address carry chain (`R7C39C.F1`) to the next-state logic
(`R7C15C.D0`). The worst path is 10,439 ps of data delay, 60.7% route
and 12 logic levels, with a 133 ps setup requirement and zero reported
skew (572 ps violation). This is not the profiler-only increment cone.
Use the retained NCD for a TRACE-only run with a higher detail cap before
assuming all 12 paths have the same cause. Then compare a scoped
cycle-preserving address-equality implementation against this control
(equivalence and flash sequential-read behavior first); don't pipeline
that decision and silently change ack/start timing. Keep the 24/24 NET,
100 MHz setup/hold and area checks separate. No new route, flash, or
silicon timing was run for this attribution.

Replay: `python benchmarks/n64/sc64_profiler_probe/fpga/audit_pi_clock_cones.py PRIVATE_FLASH_READINESS_ROOT`.

**Detail-cap follow-up:** Ran Diamond TRACE only on the same routed NCD
and PRF (both hashes verified on the CPU runner); the only report
configuration change was `-v 10` to `-v 32`. The new report reproduced
the first ten error rows as a multiset (two equally late rows exchanged
order). **All 12** errors are in the flash arbiter address → controller
counter/state path group; **11 of 12** traverse the same 2,299 ps route.
The two additional errors are both 10 ps violations from address bit 1
to counter bits 1 and 2. This prioritizes the flash equality/decode
cone over a profiler-counter rewrite for this placement, but does not
show what limiting path would replace it.

Expanded receipt: `pi_clock_cones_expanded_receipt.json`; replay the
same audit with `--expanded PRIVATE_FLASH_READINESS_ROOT/clk-trace32.mbnRrH`.
No new map/routing, FPGA or console activity.

### Cycle-preserving flash address equality screen

Cut the hash-pinned controller at the existing QSPI interface (busy,
valid, and data are arbitrary inputs). Yosys proved all 62 matched
state/output bits for each of five grouped-equality rewrites using
equivalence and one-step induction. Changes are combinational only.
The following are isolated MachXO2 mapping results, not Diamond
placement or board measurements:

| Arm | LUT4 | CCU2D | FF | Address-to-counter cell depth |
|---|---:|---:|---:|---:|
| Original | 246 | 24 | 68 | 6 |
| Groups of four, read comparison only | 244 | 24 | 68 | 6 |
| Groups of two, shared with page program | 235 | 24 | 68 | 7 |
| Groups of three, shared | 252 | 24 | 68 | 6 |
| Groups of four, shared | 243 | 24 | 68 | 7 |
| Groups of six, shared | 260 | 24 | 68 | 7 |

Depth is an unweighted conservative mapped dependency graph to
counter-register D/CE/reset, not a sensitization or timing claim.
None shortened it. Don't spend a full route on the 11-LUT area winner
as a clock fix. An isolated Diamond map of the groups-of-four read-only
arm can check whether its explicit grouping actually removes the carry
chain from the path that TRACE identified; unchanged graph depth in
Yosys alone cannot answer that. Admit a full matching route only on a
specific map-level improvement, preserving the ingress constraint.

Replay: `python benchmarks/n64/sc64_profiler_probe/fpga/compare_flash_equality.py PRIVATE_RTL/memory_flash.sv`.
The scorer can emit a candidate to a new file with `--emit`; it does
not edit the retained design.

**Open-toolchain follow-up:** The bead calls for open tools. Kept the
Diamond TRACE as historical path evidence and screened 12 additional
Yosys arms instead of starting a new Diamond map. One arm beats the
baseline depth: `fused_8_True` keeps three 8-bit match groups, absorbing
the write veto into the low group. It leaves the page-program compare
and register structure unchanged. The mapper reports **6 → 5** cells
both to the counter and to the longest address-dependent FF endpoint,
**246 → 244** LUT4, and unchanged 24 CCU2D and 68 FF. The 62 matched
controller bits passed equivalence on each arm at the QSPI boundary.
The best other fused arms save five LUT4 but do not cut a level.

The selected experimental source is pinned in the receipt. Regenerate
it with `--arm fused_8_True --emit NEW_FILE`. This is a candidate for
an integrated toolchain comparison, not proof of a shorter physical
path or a 100 MHz pass. Compare to the original at identical constraints
and require 24/24 ingress plus the unchanged hold, area, behavior and
flash gates. No proprietary build, reroute, or physical operation.

**Integrated open mapping decision:** Both matched `sv2v`/Yosys project
top builds completed with the same 53 RTL sources and the same hashed
CIC image, changing only the pinned flash-controller source. EFB,
ODDRXE and OB cross declared hard-primitive boundaries. At the registered
flash arbiter address to counter endpoint, the integrated graph is
**9 → 9** logic cells; the isolation win did not carry over. Both
arms lower 64DD, two EEPROM banks and the MCU buffer into FF logic
(36,588 FF each); neither raw netlist can fit this device. Global LUT
counts 91,599 → 91,831 are not meaningful as a localized area estimate.
One independently invoked baseline mapped to the same depth and
FF count but 91,474 LUT4; do not treat these global LUT deltas as
stable. Do not route the candidate or give it timing credit. Revisit
the open-toolchain RAM mapping only when it supports a measured Falcon
bottleneck or removes a proven release blocker.

Replay: `python benchmarks/n64/sc64_profiler_probe/fpga/map_flash_integrated.py PRIVATE_PROJECT_ROOT`.
This produces no route or bitstream and does not use the console.
