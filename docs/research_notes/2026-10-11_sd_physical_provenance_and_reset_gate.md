# Tensor64 Ultra: Physical N64/SC64 SD probing, attribution audit, reset gate

> **POST-RESET UPDATE (2026-10-11): RESOLVED.** The owner power-cycled the physical N64, and both uniquely build-ID-attributed SD schema-23 and PI-large schema-17 runs passed strict complete capture checks. The reset action described below was necessary *before* that event and **is no longer outstanding**. See [hardware acceptance and architecture analysis](2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md) for measured results, caveats and current guest state.

**October 11, 2026 | Console lane I7 / host-only changes plus staged physical ROM**

## Owner permission and safety posture

The owner explicitly authorized use of the physical N64 console and
believes production tape operations are paused for several days. We
checked the Mac Pro process list and found no production tape writer,
but **did not infer that the tape was safe for any modifications**.
No tape control operations were performed.

SummerCart64 serial **SC64A9NQ69**, firmware **v2.20.2**, 8 MiB
Expansion Pak; SC64 USB reachable and SD controller reports initialized
at 50 MHz. Console is connected, but the current N64 guest does not
acknowledge AUX HALT/REBOOT. SC64 boot-mode changes and ROM uploads do
**not imply that the N64 CPU rebooted**.

## Actual hardware interactions and what they establish

1. Connected over USB to the real SummerCart64; observed firmware,
   PI status and external SD controller initialization.
2. Built and staged PI-large calibration ROM
   `benchmarks/n64/t64_i7_pi_large.z64`, SHA256
   `2109d3d842ee4c804ccbefda67f3a61ab6f8a1f8176d7d234103d56949609144`.
   Read 32 KiB SRAM once after the presumed benchmark quiet period.
   Capture: `/tmp/t64-i7-pi-large-physical-20261011`.
   The host extractor validated a complete **schema-17 pi_large**
   capture with every PI transfer signature matching the expected
   value and no PI FIFO errors. However,
   `rom_telemetry_association.status=user-supplied-unverified`,
   `verified=false` and both ROM/telemetry build-ID lists are
   empty. **The SRAM may be stale from a previous physically run
   PI-large calibration. Do not call this a newly measured result.**
3. The *unattributed* sample set contains six valid reads at each
   transfer size (three each RDRAM alignment 0/8):
   - 16,384 B: median **146,443 ticks**, ~3.124 ms, ~5.244 decimal MB/s.
   - 65,536 B: median **585,325 ticks**, ~12.487 ms, ~5.248 MB/s.
   - 221,184 B: median **1,972,784 ticks**, ~42.086 ms, ~5.256 MB/s.
   - 262,144 B: median **2,337,850 ticks**, ~49.874 ms, ~5.256 MB/s.
   This is for the segmented `pi_chunk_sequence_issue_to_observed_completion`
   primitive boundary with source_mod_64k=65040. Do not replace the
   historical ~11.98 MB/s physical PI frontier or attribute these
   figures to the newly uploaded ROM without fresh matching-ID data.
4. The host SD filesystem enumerator refused access because
   **"SD card is locked by the N64 side"**. We did not force unlock,
   format, mount, write or host-scan the card.
5. First schema-23 SD ROM was uploaded with `--reboot`, but the
   deployer warned **no response to Halt or Reboot AUX messages**,
   exactly matching a documented stale-ROM failure mode.
   That upload establishes staging only, not code execution.

## Safely enhanced on-console SD probe

Updated `benchmarks/n64/sd_engram_probe.c` while preserving its
read-only data-plane and *disabled-by-default* cart staging/PI-stress
paths. Before accessing random sectors the guest now:
- Initializes the SC64 and card with libcart.
- Reads **only LBA0** and rejects a malformed partition table,
  unsupported GPT, overflowed MBR, insufficient-range partition, or
  malformed superfloppy BPB.
- Confirms an on-media FAT/exFAT partition or FAT superfloppy claims
  coverage of all LBA addresses **8192..524544**.
  This establishes declared partition bounds, **not actual SD CSD
  capacity**; failed raw-sector reads still fail the suite.
- Reads the same 4 KiB sector span twice and compares every byte;
  this establishes transfer repeatability, not a trusted source hash.
- Emits schema **23** with `STATUS,sd_geometry,validated`,
  `STATUS,sd_repeat_read,passed`, explicit geometry, six
  p50/p95/p99 latency tables of 1000 attempts each, and failure
  counts. Any failed command prevents terminal PASS.
- Does not write the card, alter the SC64 FAT, use cart staging, or
  change PI timing registers.

Host regression tests:
`test_sd_probe_geometry.c`, `test_sd_probe_capture_schema23.py`
plus retained schema-22 and stats tests. The extractor preserves
historical schema-22 support.

## Attributable ROM now staged, reset required

The newest ROM is **already uploaded** in direct-ROM boot configuration,
with 256 KiB SRAM emulation and AUX relaunch support compiled in:

- ROM: `benchmarks/n64/t64_i7_sd_attributed.z64`
- ELF: `benchmarks/n64/build_i7_sd_attributed_20261011/t64_i7_sd_attributed.elf`
- Embedded unique ID: **`t64rom1:85d0ebbce689b7753a03c8bb`**
- SHA256: **`5dad00fd4b0a9d986df9a2982f2ff58187d388b3fb8809b91535450d9155a588`**
- Build flags: `MODEL_HARDWARE_TELEMETRY=1`,
  `MODEL_SD_ENGRAM_PROBE=1`, `SC64_DEV_RELAUNCH=1`,
  cart staging/stress default disabled.
- Versioned schema: **23**.

**Boot blocker:** no known authenticated remote-control mechanism is
available in this environment for the N64's switched Wi-Fi outlet.
SC64 `reset` affects only the cartridge, not the N64 CPU, and its
unacknowledged AUX warm reboot is not a substitute. The user needs
to cycle **N64 console power once via the Wi-Fi outlet**, then signal
that it happened. No further software upload is needed beforehand.

After confirmed genuine CPU reset, invoke:

```sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
python3 scripts/verify_i7_sd_physical.py --verify-only
python3 scripts/verify_i7_sd_physical.py --ack-physical-reset
```

The second command **does not power-cycle**. It observes a host-quiet
interval, captures SRAM only afterwards, and requires:
- CRC-validated complete schema-23 telemetry;
- unique **matching ROM and guest build ID** and source ROM SHA256;
- physical geometry and duplicate-read proof;
- six 1000-attempt samples with zero read failures;
- exact terminal successful status.

Any stale, partial, mismatched, failed or unsupported-layout result
is **rejected**, not substituted with older data. Only after strict
acceptance should p50/p95/p99 SD latency feed the Engram/experts
latency and throughput frontier.

The script's host-only unit tests include success, mismatched build ID,
stale guest despite complete telemetry, failed commands and incomplete
guest status.

## Router/architecture gate remains open

Existing completed Mac Pro checkpoints discovered so far are
recurrent-only and dense, not trained T64-CS MoE checkpoints.
Synthetic expert traces in Increment 6 are retained as stress-test
models only. Real router IDs, matched quality/Top-1 vs Top-2 and
native expert staging ownership must be investigated separately;
these experiments cannot be accepted based on simulation or a
stale PI SRAM capture.

**No production tape, source corpus, ML training checkpoint or
another owner's staged Git changes were modified.**
