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
