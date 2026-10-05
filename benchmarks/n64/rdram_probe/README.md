# Tensor64 RI/RDRAM probe

Standalone physical-console bring-up for the dormant RI/RDRAM tuning infrastructure in `../rdram_tuning.[ch]`.

This directory intentionally has its own Makefile and does not edit or depend on the active Tensor64 PI-calibration ROM path.

## Safety model

There are two different ROMs and the filenames are intentionally explicit:

- `t64_rdram_readonly.z64`
  - RI and RDRAM-register inventory.
  - Read-only RDRAM device-selector discovery.
  - Destructive integrity testing only inside a `malloc_uncached()` scratch buffer.
  - Timing-register writes are compiled out.
- `t64_rdram_latency_sweep.z64`
  - Everything above.
  - RI timing writes are compiled in.
  - Requires holding **Z + Start for two seconds** before the first write.
  - Only `RI_LATENCY` is swept.
  - Every candidate clears RI ACK/NACK errors, changes one 4-bit field, runs memory-integrity stress, reads RI error state, restores the captured boot value, and verifies the restore before proceeding.

Raw RDRAM-device register writes remain disabled even in the latency-sweep build.

## Build

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
./scripts/check_upstream_main_only.sh
make -C benchmarks/n64/rdram_probe \
  N64_INST=/Users/tech/.local/share/n64-toolchain \
  clean readonly latency_sweep
```

Defaults for the write-enabled ROM:

```text
PROBE_RI_LATENCY_DIRECTION=+1
PROBE_RI_LATENCY_MAX_STEPS=3
PROBE_BUFFER_BYTES=524288
PROBE_STRESS_PASSES=8
PROBE_REQUIRE_HOST_ARM=1
```

The direction is deliberately not called "faster" or "slower": physical measurement has to establish what the field does to useful throughput. The post-IPL3 value observed in Ares is zero, so `+1` is the only non-empty direction from that baseline.

## First physical run

Run `t64_rdram_readonly.z64` first.

Expected terminal prefix:

```text
T64RDRAM,START,...
T64RDRAM,SNAPSHOT,RI,...
T64RDRAM,DISCOVERY,...
T64RDRAM,DEVICE,...
...
T64RDRAM,BASELINE,status=passed
T64RDRAM,DONE,status=passed,mode=read_only
```

On SummerCart64, use the same debug/capture process that currently owns the cartridge connection. Do not start a competing host process against the device while the main Tensor64 physical harness is connected.

Important physical observations to retain:

- raw RI values;
- number of discovered RDRAM devices;
- each device selector, config/device ID, delay, mode, refresh/RAS/minimum interval, address select and manufacturer register;
- whether every baseline memory pattern passes.

Ares v148 currently returns zero for the useful post-boot RDRAM device registers, so `DISCOVERY,count=0` is expected in Ares and is not evidence that the hardware discovery algorithm is wrong. Retail RCP addressing uses five RDRAM chip-select bits in physical address bits 11..15 (0x800-byte selector spacing, with the 9-Mbit development-only S bit held at zero). The probe temporarily enables MI RDRAM-register mode for reads, uses IPL3's CONFIG mask/value as a strong presence test, and disables register mode immediately afterward.

## First RI_LATENCY physical run

Only after the read-only run is clean:

1. Boot `t64_rdram_latency_sweep.z64`.
2. Let the baseline memory test complete.
3. The screen will stop at the arm prompt.
4. Hold **Z + Start for two seconds**.
5. Before each timing write, the display shows the exact candidate and waits one second. If the machine locks, that displayed candidate is the first obvious failure point.
6. Values 1, 2 and 3 are tested by default when the captured baseline is 0.
7. A successful candidate must:
   - survive all integrity passes;
   - report `ri_errors=0`;
   - restore the captured boot register;
   - verify the restored field through MMIO readback.
8. Final success requires `latency_after == latency_before`.

A reset/power cycle returns RI state to the IPL3 boot configuration if a candidate locks the machine.

## Ares validation completed

Ares v148 with an 8 MiB configuration has been used to validate the control flow.

Read-only:

- RI mode `0x0e`
- RI config `0x40`
- RI select `0x14`
- RI refresh `0x63634`
- RI latency `0`
- eight 512 KiB memory patterns passed

Write-path validation with the host AUX arm interlock compiled out only for emulator testing:

- candidates 1, 2 and 3 applied successfully;
- each candidate completed eight stress passes;
- `RI_RERROR` remained zero;
- every candidate restored to zero;
- final RI latency was zero.

Ares does not model a useful performance effect of `RI_LATENCY`, so these runs validate control flow and correctness only. Physical measurements are authoritative for performance.

## Integration target

The standalone ROM is a bring-up tool, not the final benchmark. The main hardware-telemetry/PI-calibration ROM should eventually own the experiment because it already has:

- persistent SRAM checkpoints;
- crash reporting and reboot support;
- trustworthy PI CRC/reference checks;
- raw PI service-time measurements;
- overlap workloads.

See `docs/HANDOFF_RDRAM_RI_TUNING_2026-10-04.md`.


## Physical deployment note

The standalone probe now includes raw PI DMA CRC/service-time checks at 4 KiB, 64 KiB, and 512 KiB in addition to the scratch-memory patterns.

When staging either probe ROM on SummerCart64, pass the save type explicitly:

```sh
dist/summercart64_payload/host-tools/sc64deployer upload \
  --save-type sram \
  benchmarks/n64/rdram_probe/t64_rdram_readonly.z64
```

Do not rely on autodetection from the patched `NZL` ROM ID: the deployer was observed setting `Save type: None` without `--save-type sram`. Verify `Save type: SRAM 256k` with `sc64deployer info` before resetting the console.

## Host-controlled physical workflow

The standalone probe supports controller-free physical automation on SummerCart64.

Write-enabled RI latency builds default to a **host AUX arm interlock**. After
the baseline RAM and PI checks pass, the ROM emits:

    T64RDRAM,ARM,waiting_for_aux,message=54364152,...

At that point, send the arm word from the host:

    python3 ../../../scripts/sc64_aux_control.py arm

The N64 echoes the AUX word before arming, then waits
`PROBE_ARM_GRACE_MS` (default 3000 ms) before the first timing write. This
allows a debug listener to be reattached without losing the candidate log.
For emulator-only validation, the interlock can be compiled out with
`PROBE_REQUIRE_HOST_ARM=0`.

All terminal idle states continue polling the SC64 AUX channel. A staged ROM
can therefore be relaunched through IPL3 without pressing Reset:

    ../../../dist/summercart64_payload/host-tools/sc64deployer upload --save-type sram next.z64
    python3 ../../../scripts/sc64_aux_control.py reboot

The Tensor64 reboot word is acknowledged first and uses the same 3-second grace
window before entering IPL3, so the debug listener can be reattached before the
new ROM starts. `sc64-reboot` is also available for the immediate generic SC64
reboot message when that behavior is specifically desired.

`sc64deployer reset` is still a cartridge-state reset and is not a substitute
for this N64-side warm relaunch.

The first AUX-aware ROM must already be executing before host ARM/reboot can
work. If the currently running ROM predates AUX support, one console reset or
power cycle is required as a one-time bootstrap.
