# Multi-group paired RSPQ codec experiment

This experimental probe executes the production paired batch GEMV body for
32 output rows and 1, 2, 8, 10, or 11 K groups per command, alongside an
interrupt-chained PI stream of trained records. Its overlay retains the legacy
Run command, but is not a drop-in production overlay or a full ring schedule.

Q4 retains the production 1024-byte ping-pong input prefetch. Lossless and Q3
use immutable 1040-byte RDRAM slots per group: a 16-byte header contains a
big-endian payload length, raw flag and seven-byte codebook; the payload is
16-byte padded. The RSP DMAs the header into W1, then DMAs the variable-length
payload into W1+16 and decodes into W0. A raw fallback instead DMAs 1024 bytes
directly to W0. Once decode is complete, W1 is reused for the next group's
16-byte header DMA while the current GEMV reads W0; the next group waits for
DMA completion before reading the header. Payload transfer and decode remain
serialized with GEMV, so this is not the production overlapping pipeline. Earlier
synthetic runs covered two codebooks and raw fallback. This slot ABI is
experimental and is not the production matrix directory. Actual command words,
DMA setup, CPU enqueue, Count polling and PI ISR are included in wall
observations, which are not exclusive RSP service measurements.

The linked overlays, including legacy Run and RSPQ state, use IMEM
3808/4072/3984 bytes and DMEM 3984 bytes for Q4/lossless/Q3. This establishes
fit for the experimental slot ABI, not for a completed production pipeline.
The trained overlay before decoder changes uses 3840/4096 IMEM and 3984/4096
DMEM. PI reads
alternate SHA-bound layer-0 shared and expert-0 records packed into a probe-local
directory format. Record sizes in bytes are 883648/495552 (Q4),
742336/403840 (lossless), and 666560/372672 (Q3); they include directory and
alignment overhead. The packer verifies all non-code bytes, lossless matrix
roundtrips, and Q3 integer codes. A separate check fetches each complete record
through PI, reads the directories and scales for all seven shared and three
expert matrices, and marshals the full 8, 10 or 11 groups into four 32-row
commands. The first 128 outputs per matrix are compared to an independent
integer oracle generated from the original Q4 codes and scales. The CPU
marshals these four chunks into three 13,056-byte command slots, queues each
with a completion syncpoint, and waits for the old syncpoint before reusing a
slot. The final syncpoint fences all queued commands before outputs are read.
The timed ABBA cases use 32-row stripes of those same two PI-fetched records
and 1, 2, 8, or 11 groups, checked against the host oracle for that group count.
Immutable record copies and each marshalled command slot are held until their
last RSP reader's completion fence. The interrupt chain writes a separate PI buffer. Marshalling
is outside the timed window; compressed SP transfers are serialized. The two
immutable records plus the PI destination lease 2,262,848 / 1,903,680 /
1,705,792 bytes of RDRAM in Q4 / lossless / Q3 respectively. The trained check
uses 39,168 bytes for its three command slots, plus a 13,056-byte scratch slot
and output state; this command ring is not the production PI record ring.
An additional 20-record test streams shared and expert 0 in layer order across
all ten trained layers, in a three-slot PI ring. The ISR pauses when the next
slot is leased; the foreground releases it after checking the CRC and fencing
the RSP consumer. It checks every output of every matrix in every record
against per-layer scalar oracles: 100 matrices and 49,920 outputs per format.
The current probe repeats the complete consumer for each record twice under
the same PI-slot lease, checking 200 matrix visits and 99,840 output visits per
format. Both visits use the same synthetic activation and the existing oracle;
the log includes separate output CRCs and the verifier requires them to match.
Each consumer fences its RSP commands before the slot is released. This is a
record-local lifetime stress case: it does not interleave shared and expert
matrices in actual layer execution order or compute a second-visit input.
The output CRC is a rotate/XOR fold of per-matrix, per-128-row-block CRCs.
Payload sizes are 13,792,000 / 11,784,064 /
10,392,320 bytes, and the maximum ring slot sizes are 883,648 / 757,504 /
666,560 bytes. Two extra slots add 1,767,296 / 1,515,008 / 1,333,120 bytes.
The full-row oracle reserves 256,000 bytes of guest data; linked ELF
text/data/BSS totals are 4,519,768 / 3,909,320 / 3,528,744 bytes respectively,
excluding runtime stack and heap. These are probe allocations, not a
production memory budget.
This fixed expert-0 route is one ordered traversal, not the full production
execution schedule or a timed end-to-end codec pipeline; the consumer uses
synthetic activations. `analyze_ring.py`
reports intersections of CPU Count observations: PI start precedes the
register write, PI end is observed by the ISR, and the consumer interval
includes CPU marshalling, queueing and output verification. It
does not measure exclusive RSP service or SP DMA overlap.

The legacy Tick 608 CP0 ticks/group is the rounded 607.450521 synthetic
resident `ScaledGemv_Batch` four-tile slope: CPU Count wall observations with
DMA, group setup, contention and interrupts excluded. The standalone paired
probe slopes are 434.228346 with G3-sized interrupt-chained PI and 434.244271
with polled 64 KiB PI; both round to 435 and are not exclusive in-situ RSP
service. The paired IRQ observation includes halt polling and IRQ observation
but excludes command DMA. The probe should separately measure the paired body,
command/setup and overlap scopes, rather than apply either slope as a global
offset. In the incomplete Tick graph, the 435 sensitivity predicts 759.267 ms
versus trained 778.213 ms; the legacy reference gap is 4.124 ms. Neither gap
is a transferable correction or a physical speedup.
**Not console-ready**: production matrix scheduling and PI-to-GEMV overlap, the
production overlapping multi-group pipeline and last-reader ring leases, SP
DMA overlap observations, and physical acceptance remain open.

Build with `make FORMAT=0`, `make FORMAT=1`, `make FORMAT=2`. The resulting
ROMs are in private `t64_codec_pi_build/formatN/`. Run Ares with
`python3 run_ares.py --rom <private-ROM> --log <private-log>` for each format;
`python3 verify_logs.py ares0.log ares1.log ares2.log probe0.z64 probe1.z64 probe2.z64`
verifies legacy Run initialization and accumulation, mixed raw/compressed
lossless groups, 144 samples per format,
Q4/lossless equality, Q3 against the guest
integer oracle, 128 trained outputs per matrix and PI record CRCs against the
corresponding ROM bytes. Ares is
functional evidence, not console timing. Keep ROMs, packed PI payloads and
logs in private storage. `pack_pi_records.py` requires the SHA-bound private
trained export and is not a general model exporter.

### Headless software-RDP check (2026-11-14 UTC)

The `04c713d9` ROMs passed the complete three-format `verify_logs.py` check
using `run_ares_cpu.py`. Each guest reported success, including 20 ring
records, two independently oracle-checked visits per record (99,840 output
visits per format), and 144 sample cases. Q4 and lossless output CRCs match;
Q3 matches its own integer oracle. This is emulator functional evidence only.

The harness is adapted from `codesign/binding_chain_750/lever10/guest_ares_fixture.cpp`.
It disables GPU acceleration, checks that Ares's Vulkan implementation remains
null before and after backend initialization, and uses the software RDP. It
stops on guest success/failure, at 50,000 CPU-loop iterations or 240 seconds,
with a 250-second subprocess limit and a separate 120-second build limit.
It uses the existing local Ares `build_t64` objects and link settings; it does
not build or verify that entire dependency tree from source.

The local Ares source checkout was clean at
`ad783fafb6237cc0a157110733c624152a5b622a`; Apple clang was 21.0.0.
The pre-existing RSP object SHA-256 was
`bb7f958d44f40430256f9155c2e22dbb39b75c9c972c85ec6e1e8f7e020059a5`,
and `build.ninja` SHA-256 was
`1a43fd3f271151b29f4500f74db8783bfe4fe17ddc762d2b7e1064142200fe7c`.
The three parallel runs completed in 80.868 / 142.992 / 119.789 seconds of
host wall time. Those durations are not N64 performance measurements.

Private artifacts are under `/Volumes/NVM/Tensor64-Private/working/`:

| Format | Directory | ROM SHA-256 | Log SHA-256 |
| --- | --- | --- | --- |
| Q4 | `codec-two-visit-f0-aBHDKGkh` | `bf3eead055ffa9e7f45683a24c0f58c8abb51c1806756088da7b9a1888d454b9` | `f7acfe6e5f741b3d79070bd4d239da0f3882ac78bc801cdb52673786a4908f55` |
| Lossless | `codec-two-visit-f1-AouLL0Dp` | `30fc9298998daa6785d548c0259bf0e82999517e5c23bc27ca5e421efd2e6af1` | `0b8531c11aff587df67c0c5492801e0c46096688bed13eaddbbc35b4b8d3967d` |
| Q3 | `codec-two-visit-f2-TXIrkXqE` | `e958e8417f87f60bfe045517d567b7aad77538b8d71cdeb1279bde482edd8006` | `201647b8a36e89e0db1e6fd8a96c2c81068be168100c8512d3c111c7b99a0515` |

Each log contains 249 Ares homebrew-mode warnings that PI wrote to an address
with a resident CPU cache line, starting during the ring test. At the Ares
revision above, `ares/n64/rdram/debugger.cpp` reports a cache-line hit; that
warning alone does not establish whether the line was dirty. The probe
invalidates the slot after PI completion, but does not invalidate it at release
before its next PI write. Passing CRCs in Ares do not settle physical cache or
DMA ordering; investigate the warnings before physical use. The fixed expert-0
route, repeated identical synthetic inputs, record-local ordering, serialized
compressed SP pipeline, and lack of physical timing remain limitations.

### Ring cache retirement follow-up (2026-11-14 UTC)

The probe now invalidates each read-only PI slot after its last RSP consumer
and CRC read, before marking the slot free for the interrupt-driven producer.
Fresh isolated builds for all three formats passed the same combined verifier:
99,840 oracle-checked output visits and 144 samples per format. The previous
249 PI cached-destination warnings per format fell to zero in these runs. Each
still emitted eight SP cached-destination warnings, which are unresolved.
This is emulator evidence, not proof of physical cache or DMA ordering.

The fresh ROMs and logs are retained under
`/Volumes/NVM/Tensor64-Private/working/codec-cache-release-46XPBkmc/`.
In format order, ROM SHA-256 values are `b76760c79a39d5a8e4af68ef5420bd20f32279a98849082f279c469697268c4c`,
`bfaf6d7bb621390e94a89c136258e822e611c430b2b4770af7096bcc96ddee33`, and
`c086de717a5122ea0094e8e63db78bdc4b71848e045c128fc095bf2a9814f75b`;
log hashes are `4f638fb3a65083df25625fd3425121b4fb8e8cf3f0320f059ff9809277c39f58`,
`6afefd54be3b9de20336368e85993a9563c080d4e5eb70615c62d417416497bb`, and
`dc94e1501140b37ae99266e8f72318e44bae3278c28713d37498fdf0847a4451`.

### Legacy accumulation cache retirement (2026-11-14 UTC)

The eight remaining SP warnings pointed to `output`, read by the CPU when it
compared the first legacy accumulation pass and then written by the RSP in
the second pass. The probe now invalidates those read-only comparison lines
before the next RSP accumulation. Fresh independent builds in all three
formats pass the complete combined oracle verifier, with no PI or SP
cached-destination warnings in these Ares runs. Passing emulation still does
not certify physical cache coherence, scheduling, or timing.

Artifacts are in `/Volumes/NVM/Tensor64-Private/working/codec-sp-retire-dNBuqh0q/`.
In format order ROM SHA-256 values are
`951c0b799601dca41f5a5768fa5f6689979a95c0316457d6f5d2f551e624615c`,
`ff8d3adc39fd024a10b1d5eeb61764dda5c260b23b4427bc808e2fb95df4a057`, and
`ba7dd4987e24039614be67474b8a78da153ff2d5a902a1cd5f3721026663badd`;
log SHA-256 values are
`7479d30753e4d3194e0f8bbbd9d0bb8676884c9631e74c18c3a20e5f6f5bbad8`,
`a16b4fc65bf2be92655d51e3353d868a92efc694527047c138a96b6b747d5931`, and
`170e44354b75454a16a770f47090615c9cd79083a480a6d359d1283ffda34e93`.

### Production route (worst lossless expert per layer, 2026-11-15)
`pack_pi_records.py` now routes each layer to its worst lossless-encoded expert (routes `0,9,8,2,9,0,8,7,1,7`) instead of expert 0. 3-format CPU Ares `verify_logs.py` PASS (3x99,840 visits, 3x144 samples); Q4/lossless ring CRC 40f41c10, Q3 814c1c42. Runbook: `codesign/tick_e2e/b2lec_console_runbook.md`.
