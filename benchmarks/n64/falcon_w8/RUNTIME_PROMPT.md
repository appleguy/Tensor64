# Falcon W8 runtime-prompt TestFS diagnostic

This is a separate offline image, not a replacement for either retained Falcon
ROM. The TestFS decoder reads pinned bank record 1 and encodes its 14-ID chat
prompt from the embedded cart tokenizer at runtime. The decoder receives the
fresh IDs only if they exactly match the bank record; no pre-tokenized fallback.
`W8_PROMPT_CART` separates tokenizer init and encode PI read counts and bytes.
The decoder writes this marker through its SRAM logger and flushes it before
prefill. The model weights remain an embedded TestFS bank, not raw SD.

Build (from Tensor64, with the pinned local libdragon toolchain and assets):

```sh
make -C benchmarks/n64 -j4 falcon_w8_runtime_prompt_testfs \
  FALCON_W8_CART_ENCODER=/absolute/path/to/falcon-encoder.bin \
  FALCON_W8_BANK=/absolute/path/to/falcon-w8.bank
```

Use the target's relative build directory: the libdragon RSP binary-object
symbol names depend on the path. The encoder is SHA/length checked before
staging. The default decoder and other build targets do not use this path.

Offline build receipt, 2026-11-18:
- ROM SHA-256: `1b20956d39f57015b6857665d6e1b0b7f6fd9292449fe9ad2ee460f50997262b`.
- The ROMPAK TOC points to DragonFS at ROM offset 434,336. Its bytes match the
  generated DFS SHA-256
  `32540e714d1d8e81c99d69011dc9784ca55e1f936524f2368a7b4b1803b2c0f4`.
- The DragonFS lookup resolves `model_tokenizer.bin` to ROM offset 434,848,
  length 1,506,868 and SHA-256
  `07c11b0b33d01e3e8649998f977b5e2d24ad16e71366a3c3f68ec72cfa304bd9`.
  Its PI range is `[0x1006a2a0, 0x101da0d4)`, outside the USB aperture.
- `model_weights.bin` resolves to ROM offset 1,942,176, length 103,346,176
  and SHA-256
  `ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1`,
  the same bank as the previous full-prompt image.
- The target map records `__bss_end = 0x80061918` (previous full-prompt
  TestFS image: `0x800546b8`). The 9,920 B host-reviewed target local-frame
  bound for the tokenizer is not a whole-call-stack bound. Exact ELF disassembly adds
  main/decoder/generation frames of 160/152/1,120 B, and adapter/callback
  frames of 144/72 B, for a subtotal of 11,568 B before libc, nested DMA
  or interrupts. The general interrupt entry reserves 576 B. Linked sbrk
  starts at BSS end and caps heap at RDRAM end minus 64 KiB. These are
  static facts, not measurements of boot SP or stack high-water usage.

The exact build disables the asynchronous Falcon ring and hardware telemetry.
The preceding TestFS read completes synchronously, as do the tokenizer reads
and the following SRAM flush. No tokenizer PI transaction survives to prefill.
Before any tokenizer PI reads, the diagnostic checks the exact target SP:
8 MiB RDRAM, aligned KSEG0 stack and at least 32 KiB below the current
frame before the linked heap ceiling. SRAM reports SP and remaining
reserve on success. This does not measure stack high-water usage.
The one-shot Ares run for this exact image booted and emitted the fresh-ID
marker before prefill. Its early SRAM SHA-256 is
`38aff00452e2ee5b4e1d55cb5cd7b382d663c27fdcfe5c681d605e597eab6c4f`.
Ares reported SP `0x807ffa58` (64,088 B above the heap ceiling). The 2
init reads / 40 B and 116 encode reads / 42,116 B match the host callback
replay at the exact linked PI base. These are transaction counts, not timings.

Final acceptance requires successful DONE and the same 32 generated IDs and
CRCs as the native oracle. The early snapshot does not establish final parity,
physical PI timing, or hardware qualification. Lane 957 remains held.

After the existing process exits, audit its immutable launch, native oracle,
terminal receipt, and final SRAM with:

```sh
python3 -m scripts.audit_falcon_w8_runtime_prompt /path/to/ares-headless-01
```

The verifier rejects missing terminal evidence, a misplaced runtime marker,
a linked PI or stack mismatch, and divergence in any token ID or logits CRC.
It is pinned to this specific guarded image and one-shot launch.

## Terminal result — Ares only

The independently guarded run exited successfully with a valid terminal
SRAM receipt and passed the pinned verifier. The cart encoder produced
all **14** expected input IDs at runtime; all **32** generated token IDs
and **32** logits CRCs matched the native C sampler, with no divergence.
The [receipt](runtime_prompt_testfs_receipt.json) binds the ROM, launch,
oracle, final SRAM and startup stack/PI observations. This proves one
TestFS prompt for this exact emulator image, not raw SD, broad prompt
coverage, physical parity, or 750 ms/token. It does not release lane 957
or authorize accessing the console that is showing an assertion.

## Separate raw-SD runtime-prompt candidate — offline only

Use the libdragon environment in [RUN.md](RUN.md) and build from a clean
output directory:

```sh
make -C benchmarks/n64 -j4 falcon_w8_runtime_prompt_raw \
  FALCON_W8_CART_ENCODER=/absolute/path/to/falcon-encoder.bin \
  FALCON_W8_BANK=/absolute/path/to/falcon-w8.bank
python3 -m scripts.verify_falcon_w8_raw_prompt_rom /path/to/candidate.z64 \
  /path/to/falcon-w8.bank \
  --rom-sha256 9fb1f1a00e3c940af9c6b9f208a536bd60844e0cf5aed6c4e049b50972e5c2e1
```

The [offline receipt](runtime_prompt_raw_offline_receipt.json) binds the
2,998,272-byte ROM, the 1,506,868-byte encoder at PI
`[0x1006a3b0,0x101da1e4)`, and the separate padded W8 bank file.
There is no DragonFS weights entry. The linked entry point checks the
8 MiB stack window and minimum reserve, initializes DragonFS, and
synchronously encodes before entering `sd_load`. The disassembly
places the encoder call before raw cart initialization and its SD
read. After raw startup, the bank's pinned prompt index 1 is only a
control: any ID count or order mismatch stops generation; on match,
the decoder feeds the fresh 14 IDs into prefill. No tokenization after
raw startup is supported by this candidate.

The ELF, disassembly and build log are retained in the private Falcon
results under `runtime-prompt-raw-offline.PRWI9z/`. No emulator or
console ran this image. Before any physical evaluation, resolve the
current assertion, use exclusive SC64 admission, and get a separate
successful physical `falcon_sd_verify` receipt for the exact padded
LBA interval `[10000000,10201848)` and SHA-256 in the offline receipt.
The raw candidate would then need its own successful terminal and
`W8_PROMPT_CART` SRAM records proving the fresh/control match, 32 output
IDs/32 logits CRCs matching the cap-19 C oracle, and PI/cache and timing
evidence. The
guarded TestFS verifier is pinned to a different image and cannot
certify this one. Lane 957 and the earlier images stay held.

The actual cart adapter, reader and encoder were replayed as host C
over bytes from this raw ROM at the exact linked base. The shim checked
cart DMA alignment, extent and 64 KiB boundaries; it returned the exact
14 expected IDs, 2 init reads / 40 B and 116 encode reads / 42,116 B.
This is a software reference, not physical PI/cache behavior.

To check collected files offline (not an instruction to gather them now):

```sh
python3 -m scripts.audit_falcon_w8_raw_tapes --runtime-prompt \
  --rom candidate.z64 --rom-sha256 ROM_PIN \
  --verifier-rom bank-verifier.z64 --verifier-rom-sha256 VERIFIER_PIN \
  --bank-log bank-verifier.log --bank-log-sha256 BANK_LOG_PIN \
  --sram decoder.sram --sram-sha256 CAPTURE_PIN \
  --oracle expected_32.txt --oracle-sha256 ORACLE_PIN
```

Use independently recorded pins for the two distinct ROMs, captures and
C oracle. This profile additionally requires the exact linked cart
marker between init and prompt, matching stack arithmetic, the fresh/control
gate, and both complete 32-row parity tapes. A passing audit does not
establish capture origin, same-card custody, exclusive admission, or speed;
record and verify those independently. It does not admit a run.

Add `--profile` to that offline audit to require the raw ROM's six
existing sparse compute records (prefill and steps 1, 2, 10, 20, 30).
The auditor joins each triple to its actual emitted-token window and
checks the C planner totals: 110,739,456 payload / 110,873,600 sector
bytes at prefill and 103,071,744 / 103,199,232 per sampled decode.
Forward and head partition compute; the raw read bracket (including
direct-path pre-read cache writeback where used) sits inside the bank
wrapper, not alongside it. Sector bytes are software-accounted
requests, not an independent SD bus counter. Marker format and
availability were checked in the pinned ELF; the new audit has only
synthetic raw-profile fixtures, not a captured physical profile.

Neither the sparse windows nor matching byte counters can establish
750 ms/token. They omit output-piece lookup, rendering, and unsampled
compute, among other costs. Qualify speed separately on a parity-passing,
admitted physical run using an independently bound end-to-end cadence
measurement of all steady emitted tokens, with prefill/first-token latency
reported separately. Do not substitute guest/emulator ticks for that
measurement.

## Separate cadence specimen — built offline, not run

The `falcon_w8_runtime_prompt_cadence` target retains the raw runtime
prompt, SC64 bank transport, sampler and 32-row CRC profile in a **new**
image. It takes a counter sample after prompt acceptance and one after
each existing live status update returns, and emits them as one batch
after the token loop. The 31 steady intervals include sampling, piece
lookup, telemetry already present in the diagnostic, and status update
work; the first interval starts **after** encoding/bank startup and
includes prefill. On this SD build the status update is not a decoded-text
render, nor does returning prove when a frame was presented. Deferred
printing avoids paying for the new timing log inside every interval.

The clean offline specimen is SHA-256
`599c288d8a94733814c944f61fa6af6f80a301536bc3d3c96c808d6a3aedd8c9`,
retained under private Falcon results `runtime-prompt-cadence-offline.1WdExw/`.
Its verified DragonFS PI encoder interval is `[0x1006a5b0,0x101da3e4)`;
the exact-linked-base host replay produced the same 14 IDs, with
2 init reads / 40 B and **118** encode reads / 42,116 B (not the 116 reads
of the non-cadence image). The external bank pin is unchanged. Disassembly
shows the live status call before the counter sample. The original raw
specimen still matches its original SHA.

For this image only, the offline auditor takes
`--runtime-prompt --cadence` (also accepts `--profile`). It requires all 32
emitted IDs and CRCs to pass, and exactly one contiguous, ordered batch of
32 increasing counter samples after parity and before text completion.
The nominal 46.875 MHz counter results are a diagnostic, **not** an
independent physical timebase or a pass of the 750 ms gate. For perspective,
103,199,232 requested sector bytes per steady decode would require at
least 137.60 MB/s effective request service to fit 750 ms, even with
zero compute cost; profile bytes are not an independent bus measurement.
The two images' receipts cannot be interchanged. There is still no physical
capture; assertion resolution, exclusive SC64 admission, same-card bank
proof, live origin and independent timing remain prerequisites. No
instruction here admits a run or changes lane 957.

For counter reconciliation after a capture is independently admitted and
attributed, use both `--cadence --profile`. The sampled compute brackets
must fit their **own** status intervals on the shared counter: prefill
maps to emitted index 0 (not input length 14), and step `n` maps to
the interval ending at emitted index `n`. The audit partitions each of
these six intervals into raw read bracket, other bank wrapper, profiled
compute outside the wrapper, and time outside profiled compute. The last
is a residual, **not** a render-time or idle estimate; it includes any
work not enclosed by the profile. There are no per-engine durations for
the other 26 steady intervals. An impossible bracket fails even if the
IDs, CRCs and separate marker formats are all valid. This is an internal
consistency check before interpreting timing in Tick, not an independent
physical clock or proof of the throughput target.

### External visible cadence audit — host verifier only

`python -m scripts.audit_falcon_w8_display_cadence` takes the same five
file/SHA-256 pairs as the raw tape audit (ROM, verifier ROM, bank log,
SRAM and oracle), plus `--video`, `--video-sha256`, `--annotations`
and `--annotations-sha256`. Exact runtime-prompt, profile and cadence
parity must pass before the tool compares NTSC guest counter timing
with external video status transitions. Deferred USB output timestamps
are not live status timestamps; do not poll the AUX path during raw PI
activity to obtain them.

Use original continuous, unretimed capture from the exact independently
admitted run, with source/clock provenance recorded separately. Review
the selected video stream in presentation order against the original.
The annotation JSON has `video_sha256`, `sram_sha256`, `rom_sha256`, and
`frames`. Each row gives zero-based `before` and `first` adjacent frame
indices and `before_phase`, `before_count`, `phase`, `count`. Record
BOOT (count null) → PREFILL 0, PREFILL 0 → DECODE 1, and each successive
DECODE count through 32. If a transition is not visible, including if
DONE hides DECODE 32, this method cannot certify a complete span.
Missing/nonmonotonic recorded frame timestamps or any gap above 50 ms
within the span fail closed. The tool bounds prefill-to-first-status and
31 steady status intervals; it does not infer unseen text updates,
verify the physical origin, or pass the release speed gate. No Falcon
video timing has been captured with this verifier.

### Reproducible host negative-path PI checks

Run `python -m scripts.replay_falcon_w8_prompt_pi ROM` on either pinned
raw specimen. It verifies the offline ROM pin and resolves the encoder
through DragonFS, then links the production C adapter, cart reader,
segmenter and BPE against a host-only DMA shim. The shim requires
invalidate → copy → invalidate on the same aligned bounce buffer and
rejects DMA beyond the encoder file or across a 64 KiB boundary. The
[receipt](host_prompt_pi_replay_receipt.json) confirms both exact
14-ID controls, with 116/118 encode reads as appropriate, and records
a hash over the complete ordered physical-address/length sequence
(including the two initialization reads).

On both linked assets the adapter also rejects a missing member, odd
address, USB-aperture overlap, wrong extent, corrupted header,
incorrect input count and a differing bank control ID. No control IDs
are changed on these failures, and the subsequent valid call still
passes. This tests host-observable adapter behavior only. It does not
measure electrical or on-console PI/cache behavior, clear the console
assertion or admit either ROM.

### Cold prompt hash-page cache screen (no target cache change)

`python -m scripts.audit_falcon_w8_prompt_cache ROM MANIFEST` reads the
encoder bytes from either pinned linked ROM, reproduces all four manifest
prompt ID sequences through host C, and filters only the current
single-page reader's hash-page misses through a hypothetical extra cold
LRU. Both real linked PI bases are applied, including 64 KiB packet splits.
Prompt #1 is the runtime-controlled prompt; the other three are host
workloads, not new target prompt support. Init and scalar byte-ID reads
are unaffected.

| Prompt #1 configuration | Raw / cadence PI packets | Read bytes |
|---|---:|---:|
| Existing (C adapter baseline) | 116 / 118 | 42,116 |
| 4 extra pages (2 KiB payload) | 109 / 111 | 38,532 |
| 8 extra pages (4 KiB payload) | 82 / 83 | 24,708 |
| 16 extra pages (8 KiB payload) | 82 / 83 | 24,708 |

Eight pages remove 34–44 raw-ROM packets on these four cold prompts
without considering cache metadata, page copies, or cycle costs. Sixteen
save at most two more raw-ROM packets. This can only affect **prompt
startup**, not the matrix traffic per generated token. Keep the parity
candidate unchanged. Revisit an 8-page cache only if admitted target
telemetry finds prompt encode is a material bottleneck and the linked
memory budget can absorb the space. See the
[machine receipt](../../../codesign/rdram_placer/falcon_w8_prompt_cache_receipt.json).
