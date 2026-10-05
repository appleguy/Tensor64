# Handoff: integrate RI/RDRAM tuning into the physical PI benchmark ROM

Date: 2026-10-04

## Goal

Integrate the already-developed RI/RDRAM characterization code into the current physical Tensor64 testing ROM without regressing or disrupting the ongoing PI-bus frontier work.

Do not begin by sweeping every RDRAM register. The immediate useful target is read-only inventory followed by a narrowly bounded `RI_LATENCY` experiment that reuses the existing PI correctness/throughput machinery.

## Concurrency / repository state

The initial RI/RDRAM implementation landed on `main` as commit `eeef256`, immediately after the PI frontier harness commit `8f6ce71`. Subsequent PI work may still be active in the single checkout, so inspect fresh Git state before touching shared files.

The RI/RDRAM work is intentionally isolated and is not wired into the shared ROM:

- `benchmarks/n64/rdram_tuning.h`
- `benchmarks/n64/rdram_tuning.c`
- `benchmarks/n64/rdram_probe/Makefile`
- `benchmarks/n64/rdram_probe/main.c`
- `benchmarks/n64/rdram_probe/README.md`
- `docs/N64_RDRAM_RI_TUNING_PLAN_2026-10-04.md`
- this handoff

Preserve those files. Before integration, inspect fresh Git state and reconcile with whatever the PI agent has since committed. Do not overwrite the PI agent's versions of shared files.

Follow `AGENTS.md`: single checkout, main only, and run `scripts/check_upstream_main_only.sh` before every repository operation.

## What is implemented and validated

`rdram_tuning.[ch]` provides:

- raw post-IPL3 RI snapshot;
- read-only scan of the 32 retail RDRAM chip-select combinations, retaining up to eight populated devices;
- parameter descriptors and field candidate generation;
- read-only field extraction;
- write/restore helpers gated at compile time by `T64_RDRAM_TUNING_ALLOW_WRITES`;
- `RI_RERROR` read and `RI_WERROR` clear helpers;
- deterministic scratch-memory patterns and first-error/CRC reporting;
- deterministic sequential/reverse/stride/random access lists;
- generic apply/probe/restore sweep scaffolding.

Important safety behavior:

- default compilation performs no timing writes;
- the generic writer only supports RI fields;
- raw RDRAM-device register writes are refused even when writes are enabled;
- the standalone write ROM requires a two-second Z+Start hold;
- every `RI_LATENCY` candidate is restored to the captured boot value before the next candidate.

Strict host compile, MIPS cross-compile, and MIPS write-enabled compile pass.

Standalone Ares v148 testing passes:

- read-only register capture;
- all eight 512 KiB memory patterns;
- `RI_LATENCY` candidates 1, 2 and 3;
- zero RI ACK/NACK errors;
- successful restore to the boot value after every candidate and at end.

Ares reports post-IPL3 RI values including SELECT=0x14, REFRESH=0x63634 and LATENCY=0. Ares currently does not expose useful RDRAM-device register values for the selector scan and does not model a useful `RI_LATENCY` performance effect. Do not use Ares timings to judge this experiment.

## Integration sequence

### 1. Land/read-only inventory first

After the active PI changes are stable, add `rdram_tuning.o` to the physical hardware benchmark only. Put all integration behind a new default-off flag, for example `MODEL_RDRAM_TUNING=0`.

With writes still compiled out:

1. Capture the RI snapshot at startup.
2. Run `t64_rdram_discover_devices`.
3. Persist all values through `t64_hwtelemetry_logf`.
4. Capture board/console metadata already available to the harness.
5. Run the ROM on the physical N64 and verify that device discovery returns plausible nonzero register sets.

Do not treat Ares `DISCOVERY,count=0` as a failure; use physical hardware to validate device-register enumeration.

### 2. Reuse the PI frontier harness for RI_LATENCY

This is the first timing register to activate.

The existing physical PI code already has better correctness and performance probes than the standalone scratch test. Reuse it.

Start with the captured IPL3 value. It is zero in Ares; if physical hardware is also zero, test 1, 2 and 3 first. Do not describe increasing values as "faster" until physical measurements establish that.

For each candidate:

1. Restore and verify the captured baseline.
2. Persist an SRAM checkpoint containing candidate index/value **before the risky write**, so a reset identifies the candidate that hung.
3. Clear RI ACK/NACK errors with `t64_rdram_ri_clear_errors`.
4. Apply exactly one `RI_LATENCY` candidate.
5. Run a short scratch-RDRAM integrity probe.
6. Run the existing known-good PI reference/CRC cases.
7. Run the existing PI service-rate cases.
8. Ideally run the existing PI+RSP overlap case.
9. Read and log `RI_RERROR`.
10. Restore the boot `RI_LATENCY` value.
11. Verify readback.
12. Persist a post-restore checkpoint.
13. Stop immediately on CRC mismatch, guard corruption, RI error, restore failure or crash.

Only after 1..3 are clean should the range be expanded toward 15.

For performance, report raw register value and physical throughput/latency. Do not infer semantics from the field name alone.

### 3. Add requesters systematically

For promising `RI_LATENCY` values compare:

- idle/static VI + PI DMA;
- PI DMA + RSP execution;
- sustained SP DMA;
- Falcon decode or a representative streamed-weight microkernel;
- VI active versus intentionally blank/minimized;
- cached versus uncached CPU traffic.

Correctness remains the gate. A faster setting with even one error is failed.

### 4. RI_SELECT next, but only after recovery is proven

Modern N64 register descriptions model `RI_SELECT` as two 4-bit timing selectors; preserve and log the raw byte regardless of naming.

Current descriptors intentionally expose the nibbles independently. Sweep one nibble at a time, initially one step around the captured value (0x14 in Ares), and retain the same checkpoint/apply/probe/restore protocol.

This setting is substantially more dangerous than `RI_LATENCY`.

### 5. RDRAM-device timings are later-tier experiments

Candidate registers already inventoried:

- RDRAM_DELAY
- RDRAM_MODE
- RDRAM_REF_INTERVAL
- RDRAM_RAS_INTERVAL
- RDRAM_MIN_INTERVAL
- RDRAM_ADDR_SELECT

Do **not** enable generic writes to these.

Before any physical RDRAM-device write:

- validate selector/device discovery on the real console;
- decode exact field semantics from the RDRAM datasheet/boot algorithm;
- implement exact per-device save/restore;
- distinguish device-specific from broadcast writes;
- account for MODE readback bit inversion and write-only fields;
- ensure the apply/probe/restore critical path can survive bad RDRAM timing, preferably using RSP IMEM/DMEM for critical state rather than depending entirely on RDRAM execution;
- persist the candidate before every write so reset recovery can identify a hang.

## Other experiments worth integrating

High-value, low-risk experiments that do not require RDRAM timing writes:

- VI active vs blank/minimized during streamed inference;
- SP DMA count/skip/block-size and alignment sweeps;
- RDRAM placement/bank-locality experiments;
- cached vs uncached/TLB-cacheability staging;
- interrupt-noise suppression during physical timing;
- PI DMA chunk size/alignment/queueing;
- RSP IMEM/DMEM and vector-load layout.

Higher-risk later experiments:

- RI_REFRESH clean/dirty delays and optimize bit;
- RI_CONFIG current-control fields;
- RDRAM refresh interval;
- RDRAM RAS/minimum interval;
- RDRAM output-drive/current settings.

For refresh changes, add long dwell/thermal retention tests; immediate CRC success is not enough.

## Standalone fallback ROMs

If useful before integration, build:

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
./scripts/check_upstream_main_only.sh
make -C benchmarks/n64/rdram_probe \
  N64_INST=/Users/tech/.local/share/n64-toolchain \
  clean readonly latency_sweep
```

Outputs:

- `benchmarks/n64/rdram_probe/t64_rdram_readonly.z64`
- `benchmarks/n64/rdram_probe/t64_rdram_latency_sweep.z64`

The latency ROM is write-enabled but remains controller-armed.

Do not deploy the write-enabled standalone ROM while another agent is actively driving PI timing experiments on the same physical console.

## Definition of done for the first integrated pass

Return with:

- physical post-IPL3 RI register dump;
- physical per-RDRAM-device register dump;
- baseline value of `RI_LATENCY`;
- correctness and RI error status for values 1..3 (or nearest valid candidates around a different physical baseline);
- PI service throughput for baseline and each clean candidate;
- PI+RSP overlap result for clean candidates if available;
- proof that the final register equals the boot value after the run;
- exact first failing candidate if any;
- all changes built/tested and committed only after the normal Tensor64 golden check passes.

Do not enable RI_SELECT or any raw RDRAM-device write in the same first pass.


## Current upstream checkpoint

As of 2026-10-04 20:44 PDT, the RI/RDRAM work is fully upstream on `main` through:

- `eeef256` — isolated RI/RDRAM tuning library and standalone probe.
- `956f384` — probe workflow, safety notes, handoff, and SRAM journal decoder.
- `29dcb82` — raw PI-DMA correctness and service-time checks inside the standalone probe.

Later commits from the main implementation stream are already above these commits on `main`; do not reset or rewrite history to these hashes.

The checkout can still contain unrelated uncommitted work owned by other agents. At this checkpoint, dirty shared files included `benchmarks/n64/falcon_decoder.c`, `benchmarks/n64/pi_calibration.c`, and `scripts/setup_summercart64_macos.sh`, plus local physical-harness artifacts. Treat them as another worker's state unless fresh inspection proves otherwise.

## Standalone PI-DMA coverage added

The standalone probe now embeds a deterministic 1 MiB `pi_blob.bin` DFS asset and performs raw PI DMA into the same sacrificial uncached RDRAM buffer.

The baseline and each `RI_LATENCY` candidate test:

- 4 KiB from ROM offset 0x1000;
- 64 KiB from offset 0x20000;
- 512 KiB from offset 0x40000;
- eight samples per size;
- exact CRC equality against the baseline reference;
- issue-to-completion lower/upper tick bounds;
- RI ACK/NACK error state.

Ares v148 validates the control flow: candidates 1, 2, and 3 preserve all three CRCs, report zero RI errors, and restore `RI_LATENCY=0`. The Ares timings are effectively invariant and are not evidence about physical performance.

## Recommended first physical run

The **first run must be read-only**. Do not use the latency-sweep ROM until this run is captured and reviewed.

At the time this handoff was refreshed, `t64_rdram_readonly.z64` had been staged on SC64A9NQ69 / firmware v2.20.2 after preserving the previous stalled PI run. The deploy command was deliberately:

```sh
dist/summercart64_payload/host-tools/sc64deployer upload \
  --save-type sram \
  benchmarks/n64/rdram_probe/t64_rdram_readonly.z64
```

**Always pass `--save-type sram` explicitly.** In testing, `sc64deployer upload ROM` without the flag changed the cart save type to `None` despite the ROM's patched `NZL` ID, which would disable the persistent journal.

For the first physical boot:

1. Verify the staged ROM is the read-only image, not `t64_rdram_latency_sweep.z64`.
2. Verify SC64 reports `Save type: SRAM 256k`.
3. Reset the physical N64. Do not use `sc64deployer reset`; that resets the cartridge, not the console.
4. Capture all `T64RDRAM,*` debug rows.
5. Wait for `T64RDRAM,DONE,status=passed,mode=read_only` and `T64BENCH,DONE`.
6. Record the exact physical RI snapshot, especially MODE, CONFIG, SELECT, REFRESH, LATENCY, and RERROR.
7. Record `DISCOVERY,count` and every `DEVICE` row.
8. Confirm all eight scratch-memory patterns pass.
9. Confirm baseline PI cases at 4 KiB, 64 KiB, and 512 KiB all pass CRC.
10. Preserve raw logs and the SRAM image before staging another ROM.

### Decision tree after the read-only run

- **If scratch memory or PI CRC fails at baseline:** stop. Do not write RI timing. First reconcile the standalone probe with the known-good PI harness and current SC64 state.
- **If `RI_RERROR != 0` at boot/baseline:** stop and investigate before tuning.
- **If RDRAM device discovery returns plausible nonzero devices:** preserve every raw register value. This is the first physical validation of the device-register enumeration path.
- **If discovery returns zero devices but all memory/PI tests pass:** do not treat that as memory failure. Investigate MI RDRAM-register read semantics and selector mapping on physical hardware before enabling any RDRAM-device writes.
- **If the full read-only run is clean:** proceed to a narrowly bounded `RI_LATENCY` experiment, preferably integrated into the main PI frontier ROM rather than immediately expanding the standalone sweep.

## Best first integrated RI_LATENCY experiment

Use the main PI frontier infrastructure as the authoritative experiment. Keep the standalone latency ROM as a recovery/bring-up tool.

For each candidate, use this order:

1. Persist candidate ID/value before the write.
2. Restore and verify the IPL3 baseline value.
3. Clear RI errors.
4. Apply one `RI_LATENCY` value.
5. Run a very short scratch-memory integrity check.
6. Run known-good PI CRC transfers first.
7. Measure raw PI service intervals at multiple sizes.
8. Run a representative PI+RSP overlap case.
9. If still clean, run one representative streamed-weight/model microkernel.
10. Read `RI_RERROR`.
11. Restore the IPL3 baseline and verify readback.
12. Persist the post-restore result.

Stop immediately on the first correctness error, RI error, timeout, crash, hang, or restore mismatch.

If the physical baseline is zero, begin with 1, then 2, then 3. Do **not** assume increasing values are faster. If all three are clean but indistinguishable, expand one value at a time rather than jumping to 15. The useful output is a physical Pareto frontier of correctness margin versus PI/RSP/model throughput, not merely the maximum writable field value.

### Additional measurements worth taking during the same campaign

Once a clean `RI_LATENCY` candidate exists, compare it against baseline under:

- static VI versus blank/minimized VI;
- PI-only versus PI+RSP overlap;
- SP DMA pressure;
- cached and uncached CPU traffic;
- representative Falcon streamed-weight access;
- cold boot versus warm reset;
- repeated runs as SC64/N64 temperature rises.

The last two are important: a timing value that survives one short run is not yet a sustainable production setting.

## Do not combine these into the first write run

Keep these out of the first `RI_LATENCY` campaign:

- `RI_SELECT`;
- `RI_REFRESH`;
- `RI_CONFIG` current-control changes;
- any raw RDRAM `DELAY`, `MODE`, `REF_INTERVAL`, `RAS_INTERVAL`, `MIN_INTERVAL`, or `ADDR_SELECT` write.

Those deserve separate experiments after reset recovery, journaling, and physical device discovery are proven.
