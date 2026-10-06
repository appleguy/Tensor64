# Physical SC64 capture archive

Each timestamped directory contains the original 32 KiB `telemetry.sav`, its
extractor output, SC64 command logs, and host metadata. New captures copy any
ROM and ELF supplied to `scripts/sc64_capture.py`; `metadata.json` records both
the source path and retained copy path, size, and SHA-256. Older bundles may
record only the source paths and hashes. Preserve raw images when adding a new
parser or schema; a salvage-only report does not validate the text payload.
Runtime hardware-profile registers remain in the telemetry record and are
normalized separately by the co-design evidence ingester.

For the selectable co-design calibration ROM, finish the chosen suite and
ensure its telemetry is durable before invoking the capture tool. Capture each
mode separately and pass the exact ROM, ELF, and build flags, for example:

```sh
python3 scripts/sc64_capture.py \
  --label codesign-cost-primitives \
  --rom benchmarks/n64/codesign_calibration.z64 \
  --elf /tmp/t64codesigncalbuild/codesign_calibration.elf \
  --build-flags 'MODEL_HARDWARE_TELEMETRY=1 MODEL_RESOURCE_OVERLAP=1 MODEL_COST_PRIMITIVES=1'
```

Use a separate label for the resource-overlap selection. The ROM embeds the
runtime PI/RI register snapshot; keep its `META` row with the corresponding
capture so the evidence ingester can bind the physical profile.

## 2026-10-05 schema-18 revision-4 physical SC64 64 KiB decode research

The first complete physical revision-4 source-decode bundle is
[20261005-180615--0700-pi-research-rev4-pi5-7-15-1](20261005-180615--0700-pi-research-rev4-pi5-7-15-1/).
It tests single PI DMAs that cross the SC64 64 KiB source-address boundary
against expected data assembled from independently issued reads that do not
cross that boundary. All 48 physical cases pass byte/CRC/guard verification
under qualified PI 5/7/15/1. The measured cross-half delta versus the mean of
the before/after controls is +21 raw Count ticks at 64 B, +18 ticks at 256 B,
-2 ticks at 1 KiB, and -0.5 ticks at 4 KiB. Current evidence therefore shows
no 64 KiB correctness cliff and no distinct large-transfer decode penalty.
Raw endpoints remain canonical; medians and deltas are retained separately in
derived-analysis.json.

## 2026-10-05 schema-18 revision-3 physical SC64 source-row research

The first complete physical revision-3 source-row bundle is
[20261005-171910--0700-pi-research-rev3-pi5-7-15-1](20261005-171910--0700-pi-research-rev3-pi5-7-15-1/).
It holds the RDRAM destination fixed and varies SC64 source placement around the
source-derived 2 KiB row boundary under qualified PI 5/7/15/1. All 45 rows pass
byte/CRC/guard verification. At matched 64/256/1024-byte sizes, a transfer that
ends exactly on the row edge or crosses it by only 8 bytes is effectively equal
to the within-row baseline. The half-crossing placement adds a repeatable small
fixed cost of roughly 16-17 raw Count ticks. Multi-row 2/4/8 KiB transfers remain
correct and approximately linear. This supports a modest row-placement effect,
not a large 2 KiB performance cliff. Raw observations remain canonical; the
comparison medians are stored separately in derived-analysis.json.

## 2026-10-05 external CP0 Count calibration

The accepted physical Count-clock calibration bundle is
20261005-200623--0700-count-calibration-control-pi5-7-15-1.
It preserves the exact schema-19 control ROM/ELF/SRAM together with the raw
nine-sample host/AUX calibration and the bound count-clock artifact. The
archived telemetry SHA-256 exactly matches the identity hash embedded in the
calibration. The fitted CP0 Count rate is 46,875,216.657835 ticks/s with
conservative bounds 46,873,322.822335 to 46,877,253.154334 ticks/s, only
+4.622 ppm from the historical 46,875,000 nominal value. All AUX RTTs were
below 1 ms and the calibration passed the quality gate. Its IDs are
t64:count_calibration:v1:3ff7f99a72e857d4ea29200f and
t64:count_clock_binding:v1:fb4aa9c6b79c564cca475661.

The binding preserves raw RI register provenance but masks only documented
RI_REFRESH bit 16 (the live refresh-bank bit) when comparing stable RDRAM
configuration across captures. Every other CPU/PI/RI identity field must match.

## 2026-10-05 schema-18 revision-5 alignment replication

The targeted physical alignment-replication bundle is
20261005-195852--0700-pi-research-rev5-pi5-7-15-1.
It repeats all eight 32-byte source-mod-8/destination-mod-16 cells seven times
in rotated order under PI 5/7/15/1. All 56 cases pass byte/CRC/guard
correctness. The rev2 outlier cell (source_mod_8=6,dst_mod_16=0) measures
[185, 167, 184, 185, 185, 167, 185] raw issue-to-completion Count ticks
(median 185), so the earlier single 220-tick observation did not reproduce.
Do not model a dedicated source-mod-8=6 alignment penalty from these data.
The exact ROM/ELF/SRAM, normalized measurements, and derived analysis are
retained.

## 2026-10-05 schema-18 revision-2 physical PI research

The first complete physical revision-2 PI research bundle is
[20261005-161215--0700-pi-research-rev2-pi5-7-15-1](20261005-161215--0700-pi-research-rev2-pi5-7-15-1/).
It uses the qualified PI profile 5/7/15/1 and independently tests RDRAM
destination placement around the libdragon-reported 0x800 edge plus SC64
transaction size/alignment behavior. All 24 destination-edge cases, all 39
transaction-size observations, and all 16 alignment cases passed checksum and
guard verification. Transaction issue-to-completion cost falls from a median 75
raw Count ticks for 8 bytes to 4069 ticks for 1024 bytes (9.375 to about 3.97
ticks/byte), showing strong fixed-cost amortization. A descriptive raw-Count
fit across the size medians is about 48 fixed ticks + 3.926 ticks/byte
(R^2 about 0.99998); the fit is stored separately from the raw evidence in
derived-analysis.json. One 32-byte alignment cell
(source_mod_8=6,dst_mod_16=0) measured 220 ticks versus 183 ticks for most
neighboring cells; because alignment cells currently have one observation each,
that datum is an explicit replication target rather than an established penalty.
The exact ROM/ELF/SRAM and normalized measurements.jsonl are retained.

## 2026-10-05 schema-17 physical cost primitives with runtime profile v2

The first complete physical direct cost-primitive calibration bundle is
[20261005-150045--0700-cost-primitives-schema17-profile-v2-pi5-7-15-1](20261005-150045--0700-cost-primitives-schema17-profile-v2-pi5-7-15-1/).
It uses the qualified PI profile 5/7/15/1, records runtime hardware-profile v2
identity (cp0_prid=0x00000b10, cp1_fcr0=0x00000a00), and explicitly labels
the current 46,875,000 Count-rate conversion as nominal_unverified. The run
contains 48 normalized physical COST_PRIMITIVE records: two feature sizes and
three observations for each primitive configuration, with raw start/issue/end
CP0 Count values preserved. The exact ROM, ELF, SRAM, extracted telemetry, and
measurements.jsonl are retained. This is calibration evidence, unlike the
Stage-8 Falcon bundle below, which is integrated validation evidence.

## 2026-10-05 bit-exact Falcon Stage-8 verification

The first preserved bit-exact physical Falcon-H1-Tiny-90M 24-token verification
is [`20261005-143948--0700-falcon-h1-24tok-bitexact-stage8`](20261005-143948--0700-falcon-h1-24tok-bitexact-stage8/).
The bundle retains the exact ROM and ELF, the ROM build manifest, raw 32 KiB
SRAM, extracted telemetry, SC64 metadata, build flags, and hashes. The payload
validates as `kind=falcon_hardware_verify` and records the full 14-token
`What is gravity?` prompt, 24 generated tokens, `golden_match=1`,
`SMOL_RUN_DONE,1`, and `FALCON_DECODER_DONE,1`. The retained ROM SHA-256 is
`5071e507ccfc212e0ced4dba166f56b65888693fdae82a6f4f4fffb179a1de42`; its
verification manifest identifies source commit `9edaf1f`. This is Stage-8
integrated correctness evidence and must not be used as a substitute for
component-level calibration.

## 2026-10-05 v1.10 PI qualification

The user reported rebooting the physical N64 with v1.10. The resulting
`v110-followup-progress-check-*` captures show the live checkpoint advancing
through the long burn-ins, so the console was progressing rather than stalled.
The completed bundle is
[`20261005-023010--0700-v110-final-soak-progress-check-4`](20261005-023010--0700-v110-final-soak-progress-check-4/).
Its T64HW02 payload validates complete (schema 7, sequence 98). All six
neighborhood paths and the final path 100 passed CRC-checked qualification:

- Paths 1, 2, 4, and 6 repeatedly qualified PI `5/7/15/1`.
- Paths 3 and 5 qualified the matched LAT=0 profile `0/7/15/1`.
- Path 100 also passed at `0/7/15/1`.
- Each burn used 256 long repeats and 2,000 random requests. The logged
  service-rate upper bound was 11.982 MB/s for each path.

The ROM recorded `STATUS,pi_frontier_search,passed`,
`STATUS,pi_calibration,passed`, and `T64BENCH,PI_CALIBRATION_DONE,1`. This is
physical SC64 throughput evidence; it is not an Ares timing estimate.

After completion, a host PING returned `0xff000000` in 0.8 ms with both SC64
USB and N64 AUX reported alive. The PING was sent outside the timed run. No
warm reboot was issued afterward.

After the user's later physical reboot into v1.10, a second capture is
[`20261005-075452--0700-v110-after-user-reboot`](20261005-075452--0700-v110-after-user-reboot/). It records `RECOVERY_PREVIOUS,kind=0`, then six passing neighborhood burns and a passing final burn (path 100), each with 256 long repeats and 2,000 random requests. An outside-run AUX PING returned `0xff000000` in 0.8 ms. This confirms a complete v1.10 run and a responsive guest after reboot; `kind=0` means this did not exercise abnormal-evidence recovery after a crash or interrupted run.

The earlier directory named
`20261005-015410--0700-v114-followup-after-user-reboot-report` records the
v1.14 ROM/ELF paths supplied to the capture tool. Cartridge ROM identity is
not embedded in T64HW02, so use the explicitly v1.10-labeled completed capture
above for the v1.10 qualification result.

## Preserved root-level SRAM dumps

The 11 dumps formerly at the repository root are archived in
[`legacy-root-saves`](legacy-root-saves/). All are 32 KiB and salvage only:
their T64HW02 header is missing, while the legacy offset-zero T6RJ probe
journal and a T64LIVE1 checkpoint remain readable. The extractor consistently
reports live sequence 1764, startup current 9 of 46, and log sequence 132.
These records are not validated complete telemetry payloads.

## Remaining physical validation

The archive verifies repeated PWD=7 qualification and guest AUX PING response.
It does not yet establish CART-interrupt rescue from an induced hard PI stall
or automatic evidence recovery after a physical console reset.
