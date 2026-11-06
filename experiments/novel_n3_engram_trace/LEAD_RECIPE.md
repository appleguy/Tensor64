# Nonexecuted Lead recipe — N3

**HOST-built diagnostic packet, UNCLEAN. No console action is authorized by this
handoff.** Runtime performed no console/SC64 access, lock acquisition, upload,
reset, power cycle, SD write, firmware operation, GPU job or training. The four
ROMs have not run in EMU or PHYS. This is a separate acceptance packet for the
Lead's existing device lane, not permission to prepare a device.

## 1. Pins and deterministic inputs

Use `generated/rom_manifest.json` for complete source/toolchain/ELF/ROM hashes.
Verify every selected file against `generated/artifact_manifest.json`. Source
snapshot provenance is in `generated/source_manifest.json` (canonical HEAD
`e35906d7019c9006471b4a20e1eadc91625d4c06`, referenced files clean at capture).
Never substitute a ROM with the same name but a different hash.

`generated/{naive34,packed15}.sectors` is an indexed sparse container, **not a raw
disk image**. `README.md` specifies its format. Table LBAs and every row hash are
fixed by the corresponding trace. The two layouts overlap in LBA space and
require separate fixture media states; they cannot coexist in the same ranges.

The playback selection is the first 16 positions of each public fixture, in the
explicit order recorded in `generated/playback_schedule.json`: changing, period8,
repeat, sector_edges (64 token windows, 512 rows). It uses no checkpoint, tokenizer
text, corpus or lockbox. A model-quality interpretation is invalid.

## 2. Preparation belongs to the Lead

Before any device action, establish the owner's explicit authorization for that
action and current exclusive device ownership through the shared SC64 procedure.
In particular, provisioning the synthetic sector contents is an SD write; the
HOST task authorizes no such write. The owner/Lead must identify the fixture
medium and permitted LBA range. No device-writing utility or command is included.
Retain the original media state and a hash-bound provisioning/readback receipt.
The ROM only reads. Its MBR/FAT geometry check proves reported range coverage,
not media ownership, fixture correctness, or physical card capacity.

The normal emulator/control-flow admission step also remains with the Lead. HOST
stub tests exercise control flow and rejection, but do not substitute for the
Tensor64 build skill's emulator gate. SD/SC64 behavior missing from an emulator
must be identified as an emulator limitation, never a physical pass.

For an authorized physical session, bind source, ROM and upload **readback**
SHA-256 to the current exclusive lock/session, console/cart/card identities,
firmware/gateware versions, fixture provisioning hash and private raw capture
path. Upload readback proves transferred bytes only. Do not run if any pin differs.
Do not use firmware/voltage/power/reset changes as an implicit recovery action.

## 3. Separate schedules

| Variant | Executable behavior | Declared consumer slack |
|---|---|---:|
| `*_serial` | libcart one-sector read to a guarded RDRAM buffer; eager row scatter; no weight DMA, zero sector cache | 8 ms |
| `*_short_bram` | SECTOR_SET + SD_READ to BRAM slot 0; one aligned 64 KiB known ROM weight DMA; bounded SD completion poll; BRAM copy; row scatter | 40 ms |
| `split_first_64K_then_remainder` (proposal only) | Issue SD before the first 64 KiB of a real layer; drain SD and copy BRAM before admitting the rest of that layer DMA | **unpriced**, candidate consumer time required |

Both executable schedules are built for naive34 and packed15. The proposal has
no ROM and no timing claim. It is encoded as an explicit dependency recipe in
`generated/playback_schedule.json`. Do not substitute an 8.27 MB DMA for the short
chunk or apply the short-chunk savings to the long-layer domain.

The executable modes use one current token, one SD command in flight, one BRAM
sector, one 512-byte guarded sector staging buffer, and one 272-byte guarded row
buffer. The short mode additionally uses one 64 KiB weight buffer. Rows crossing
sectors are read in two one-sector calls, so this diagnostic measures the simple
serial baseline; the HOST demand sweep's adjacent-sector coalescing is a separate
proposal with no multi-sector timing transfer.

Each token is released only after the previous token's service and validation.
These are independent token windows, not an autoregressive generator or a
candidate-wide schedule. Deadlines are predeclared experimental thresholds;
`engram_after_step=0` alone supplies no wall-clock deadline. Do not compare total
ready time between the two modes as an equal-work speedup: the BRAM mode contains
one extra weight chunk per sector. Its exposed service is the measured full
service interval minus its own measured weight interval, with the boundary
reported explicitly.

## 4. Correctness and capture

The ROM checks all 34 bytes against the frozen expected row, guards around both
DMA and row staging, and every short-mode weight byte against the known ROM
pattern. It stops at the first wrong row/guard/I/O failure. Timeout paths do not
reset: if PI/SD cannot be drained safely, the program parks with RAM retained.
No USB traffic is emitted while BRAM/PI are active. Trace arrays are bounded at
1,024 sector records (the selected fixture needs fewer); overflow fails closed.

Collect private raw telemetry after service. Preserve failed/truncated captures.
The key records are `N3_READ` (per-token relative Count endpoints, weight interval,
exposed interval), `N3_CONSUMER` (ready/deadline/lateness), `N3_ROWS` (eight CRC32s),
and one `N3_DONE`. On-device full byte comparison plus host row CRC comparison is
the verification contract. CRC alone is not a byte-comparison replacement.

Run the host parser on a copy of the captured log, using the matching layout and
mode; place its output in the private capture bundle, not this frozen result set:

```sh
python3 verify_capture.py /path/to/private/raw.log --layout packed15 --mode serial
python3 verify_capture.py /path/to/private/raw.log --layout packed15 --mode short_bram
```

The parser rejects incomplete/duplicate frames, wrong sector order/count, wrong
row CRCs, changed deadlines, inconsistent endpoint/exposure accounting and an
incorrect reported miss count. It validates telemetry only; the external session,
lock, provenance and readback receipt establish its domain. Merely feeding a log
to this parser never upgrades HOST or EMU data to PHYS.

**Kill rules:** any wrong row rejects the layout implementation. Any consumer
miss rejects that policy's fully-hidden-I/O claim. Exposed service above the
declared 1 ms/token exposure budget also rejects the claim. A correct serial
fallback is retained even if overlap or a deadline policy fails. `N3_DONE`'s
`policy_pass` covers the consumer deadline only; the host parser additionally
checks the exposure budget and is the final policy verdict.

The short-mode diagnostic includes weight validation CPU work in consumer time;
read-service endpoints exclude that post-copy validation. This instrumented ROM
is not calibration eligible. First obtain complete, correct captures; a later
paired low-observer experiment may estimate timing. Sixty-four windows on one
card do not support p99/p99.9 claims. Do not pool repeated reuse of a source trace
as independent samples or extrapolate below/above its size and LBA domains.

## Exact next step

Lead reviews the HOST report and pins, identifies a separately authorized fixture
medium/preparation path, and completes emulator admission. If those prerequisites
hold, perform one serial packed15 correctness smoke with ROM readback and private
capture; parse it and stop on any mismatch. Only a correct baseline admits the
separate short-BRAM comparison in that same explicitly authorized device lane.
The task's ~0.5-hour physical estimate is a planning estimate, excluding unresolved
media preparation and emulator support. It is not a reservation or authorization.
