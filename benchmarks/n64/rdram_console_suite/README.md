# RDRAM console suite v1 (stock arm)

One physical Nintendo 64 ROM that characterizes the 8 MiB RDRAM of console
`SC64A9NQ69` at **stock boot timing** and records a versioned, byte-bound
capture. This file is the preregistration for the stock arm and the matched
timing phase that follows it.

Evidence classes: the build receipt is `HOST-BUILD`; this ROM's output is
`PHYS`; the timing phase reuses existing `PHYS` ladder ROMs. No emulator result
is mixed in.

## Hardware and settings

- Console `SC64A9NQ69`, SummerCart64 firmware 2.20.2, 8 MiB with Expansion Pak,
  one cartridge. One cold boot per arm.
- RI and RDRAM timing stay at boot values. New builds use E3fix-ceea59df
  by default with PI Domain 1 set to 5/3/15/0 for each measured repetition.
  Supply `--pi-profile stock` only for an explicit 5/4/15/0 stock gateware control.
  The v2 receipt pins the intended profile. The device waits for idle, reads
  back the phase setting and restores the boot tuple before logging. A missing,
  duplicated or incorrect PIWINDOW fails verification even with a good CRC.
  VI stays off in every measured window.
- Historical v1 stock captures retained their boot PI setting. The later
  isolation prototype used PWD 4. Neither is evidence of PWD 3 performance.
  The selector isolation verifier rejects selector 0 with this executable
  layout and treats both Pak selectors as coupled. Layout checks alone make
  no claims about runtime execution or per-chip operating points.
- Boot values expected and checked: RAS `1/7/10/4` (`0x040a1c10`) on all four
  selectors; RI_REFRESH `0x007e3634`; PI DOM1 `64/18/7/3`.
- Selector map: domain 0 = chip 0 (island), domain 1 = chip 2 (onboard),
  domain 2 = chip 4, domain 3 = chip 6. Chips 4 and 6 are the one coupled Pak
  RAS domain; they are still separate 2 MiB address windows.
- Count runs at the nominal 46.875 MHz (21.333 ns/tick). Nominal MB/s uses
  that clock and is uncalibrated; the earlier VI calibration on this console
  measured +0.19%, so treat sub-0.4% timing differences as unresolved.

## Recovery island

Physical chip 0 (`0x000000-0x1FFFFF`) holds text, data, bss, heap and the
relocated stack (`0x801F0000`). The runtime check refuses to run unless the
heap end is below `0x80000` and the stack is in `0x80000-0x200000`; the build
receipt also rejects any allocated ELF section ending above `0x80000`. Domain 0
is never a timed target and is never written by a case. A 64-word canary in
the island is checked after regions, patterns and retention.

## Scratch windows (per 2 MiB domain; offsets in the case list)

| Offset | Bytes | Use |
|---|---|---|
| `0x000000` | 64 KiB | cached/uncached A window (prepared, unused by timed cases after v1 revision) |
| `0x020000` | 64 KiB | uncached sequential-store window |
| `0x040000` | 4 KiB | row-hit/conflict load pair |
| `0x050000` | 8 KiB | row-hit/conflict store pair |
| `0x060000` | 32 KiB | PI landing 8 KiB, SP source 8 KiB, gather window |
| `0x080000` | 8 KiB | bank-cross A |
| `0x100000` | 8 KiB | bank-cross B (1 MiB from A) |
| `0x120000` | 8 KiB | selector-cross A (paired with the next selector) |
| `0x140000` | 128 KiB | cached sequential/stride span |
| `0x160000` | 64 KiB | uncached sequential/stride window |
| `0x180000` | 64 KiB | SP DMA window |
| `0x1A0000` | 256 KiB | PI landing window (ends at `0x1E0000`) |
| `0x1E0000` | 4 KiB | retention window |
| `0x1E8000` | 8 KiB | bit-pattern window |
| `0x1F0000` | 64 B + mirror | alias signature and `+0x800` mirror |

Store cases re-prepare their window before the timed window; SP read cases
re-prepare their source window. Every digest therefore holds regardless of the
shuffled case order.

## Tested coverage (64 cases, 5 repetitions)

Per domain: row hit, row conflict (2 KiB), row-hit store, row-conflict store,
bank cross, selector cross, cached sequential fill, cached stride 256 B,
cached stride 2048 B, uncached sequential read, uncached sequential write,
uncached stride 256 B, PI 4 KiB, PI 64 KiB, PI 256 KiB, SP RDRAM→DMEM 64 KiB,
SP DMEM→RDRAM 64 KiB, SP single 1 KiB, concurrent PI 64 KiB + SP 64 KiB,
staging trace (PI 8 KiB → SP 8 KiB → 4 KiB gather), and staging overlap
(PI 8 KiB concurrent with SP read 8 KiB). One hot-pair loop control runs on
the island.

- Region bytes per repetition: 3,587,072; over five repetitions 17,935,360.
- Bit patterns: 24 rows × 2 KiB = 49,152 bytes, eight patterns per domain,
  each written, synced, cache-invalidated, read back and CRC'd.
- Retention: 1 s, 10 s and 60 s dwells × three domains × 4 KiB = 36,864 bytes;
  CRC before and after, plus a word-by-word mismatch count.
- PI source is a deterministic 512 KiB ROM asset; the source window is aligned
  to a 64 KiB boundary and its offset is recorded. Cartridge service time is
  inside the PI interval and is not separated from RDRAM time in this arm.
- The staging trace is the T64-relevant access shape: cartridge → RDRAM →
  SP DMEM → CPU gather over a weight/KV-sized 8 KiB tile.

## What the ROM emits

`T64RDSUITE,` rows: `START`, `META`, four `MAP`, four `REG` at boot and end,
`RI`/`DOM1`/`VI` at boot and end, `ADDR`, `PI_ASSET`, three `ISLAND`, nine
`ALIAS`, `ORDER`, one `VICHECK` and one `CASE` per case (with per-repetition
start/end/ticks/digest/status), two `STAGE` rows per staging case, `PATTERN`,
`RETENTION`, and a final `DONE` carrying the CRC-32 of every checksummed row.
All values are raw Count ticks; MB/s is derived, not measured.

## Preregistered pass criteria

1. The build receipt hash matches every source, ROM, ELF, case list and asset
   input, and the ELF sections stay under the island heap bound.
2. All 64 `CASE` rows match the case list field by field; every repetition
   reports status 1, end−start equals ticks, and the data digest equals the
   host-computed value.
3. All 24 pattern rows and nine retention rows report zero mismatches; every
   retention dwell is within 1% of its nominal Count count.
4. Mapping, aliasing, island canary and address bounds pass. `REG` boot/end are
   identical outside two documented moving fields: the REF_ROW cursor and the
   auto-calibrated MODE current-control (CC) bits 6/7/14/15/22/23 (SCO-164 saw
   those move with zero stores). RI timing is unchanged, RI refresh config
   (low 16 bits) stays `0x3634` while its upper refresh-row cursor may move;
   DOM1 stays `64/18/7/3`; VI is zero at boot, in every measured window and at
   end; `RI_RERROR` is unchanged.
5. The `DONE` CRC equals the CRC recomputed over the captured rows; the raw
   capture carries exactly one pre-listener UUID marker; the uploaded ROM
   reads back byte-identical; the known-good demo restores and reads back
   byte-identical.
6. Transport failures (USB/deployer) are classified separately from guest
   failures and never counted as a guest result.

Any first failure stops the stock arm. The raw capture is preserved, the
known-good ROM is uploaded and read back, and no automatic replay is made.

## Timing phase (after the stock arm)

Matched confirmation first, then one bounded new rung. Every run keeps chip 0
for code and stack, uses the existing RAS ladder ROM and strict verifier, and
alternates candidate and stock-control rounds.

| Arm | Setting (RAS_INTERVAL) | Purpose |
|---|---|---|
| Stock control | `1/7/10/4` (`0x040a1c10`) | same-session baseline |
| Chip 2 confirmation | `1/1/1/1` (`0x01010101`) | re-confirm the accepted onboard frontier |
| Pak confirmation | `1/2/2/2` (`0x01020202`) | re-confirm the strict-bound Pak frontier |
| Pak positive control | `1/8/10/4` (`0x080a1c10`) | one field slower (sense 7→8), written on selector 4 only |

The chip-2 confirmation is a new `chip2-tight` profile of the committed timing
ladder (`docs/research_notes/2026-12-11_rdram_chip2_confirmation_spec_v1.md`);
the Pak confirmation reuses the committed Pak explicit-restore write ROM, and
the Pak positive control reuses the preregistered `pak-slow-control` ladder
profile.

The positive control answers the open question in the closure matrix: a slower
Pak setting either shows a resolved slowdown (the write bites and the device
accepts it) or corrupts the Pak scratch (the write bites and the setting is
refused). No change with no corruption would mean the Pak write is not
effective, which would weaken the earlier Pak nulls. Only this one field moves;
no combination, no second step, no known-bad tuple is replayed. A corrupt result
ends the timing phase, the register is restored/read back, and the known-good
ROM is restored. No global RI_REFRESH arm is included.

## Build and run

```sh
N64_INST=/Users/tech/.local/share/n64-toolchain \
  python3 scripts/build_rdram_console_suite.py --output ~/T64-build/rdram-suite-out

python3 scripts/run_rdram_console_suite_physical.py \
  --rom ~/T64-build/rdram-suite-out/t64_rdram_console_suite.z64 \
  --build-receipt ~/T64-build/rdram-suite-out/build_receipt.json \
  --output ~/T64-build/rdram-suite-run --offline-preflight
```

For an authorized physical run the operator supplies `--installed-gateware`
from the actual flash record. The runner checks this declaration against
the ROM receipt before taking the exclusive SC64 session. The gateware
identity is external evidence and cannot be inferred from a PI readback.
The runner captures
raw USB bytes behind a UUID marker, reads the ROM back, restores
`w5gptq/pebble25_demo.z64`, runs `verify_capture.py`, and writes `run_meta.json`.
Output: `usb_raw.bin`, `usb_guest_raw.txt`, `usb_log.txt`, `upload.log`,
`uploaded_rom_readback.z64`, `restore.log`, `strict.json`, `verifier.log`,
`run_meta.json`.

## Scope limits

- One console, one Expansion Pak, one cartridge, one cold boot per arm, one
  nominal Count clock. No temperature, voltage or second-unit inference.
- Stock timing only in this ROM; the timing phase is separate and bounded.
- Onboard-vs-Pak medians are within-run repetition medians (5 reps), not
  thermal repetitions; sub-0.4% differences are not resolved.
- The PI intervals include cartridge service time; this arm does not separate
  it from RDRAM time.
- Row-hit/conflict cases touch two words per row; the CRC covers exactly the
  accessed words, while pattern and retention cases cover full regions.
