# Falcon W8 real-data parity: TestFS only

The corrected W8 g32 GPTQ body / tied row-W8 head ROM matched its
independently built C sampler: **32/32 token IDs and 32/32 logits CRCs**.
Context 64, bank prompt index 1 truncated to the single input ID 709,
max-new 32. This is the bounded Ares TestFS diagnostic, not an
untruncated prompt, a decoded-text evaluation, a physical raw-SD run,
or a 750 ms/token result.

See [bank-manifest.json](bank-manifest.json), [ares-parity.json](ares-parity.json)
and the [acceptance notes](../../../docs/research_notes/2026-11-18_falcon_w8_testfs_acceptance.md).
The run used candidate source `67311c7aa`; the local integration rebuild
has byte-identical ROM contents outside the ROMPAK ELF symbol member
(307 source/debug bytes differ). The execution receipt pins the **actual**
candidate ROM, not the rebuild. The W8 layer trace stays off.

From Tensor64, the offline TestFS build command is:

```sh
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make -C benchmarks/n64 -j4 falcon_w8 FALCON_W8_TEST_FS=1 \
  FALCON_W8_BANK=/Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/falcon-w8.bank
```

### Accepted full-prompt TestFS receipt

Add `FALCON_W8_FULL_PROMPT=1` to the command above to build the separate
`falcon_w8_full_testfs.z64`. This flag is rejected unless TestFS is enabled.
It keeps context 64 and max-new 32; the cap is 19 (longest prompt in the
pinned bank), so all 14 IDs at prompt index 1 reach prefill. The cap-1
diagnostic above is unchanged. Cap-19 native rows were generated independently
from source `440b13f84`; the oracle sha256 is
`45fc7a17c2e3deb8a8e2bebe10eab4184027ff9ac2c79d8c4c3b91e3eb476672`.
The staged ROM and proof files are under
`/Volumes/NVM/Tensor64-Private/results/falcon-w8/fullprompt-candidate-20261118/`.
The one-shot headless Ares run exited successfully at 17:16:10 UTC and
matched the C sampler on **32/32 emitted token IDs and 32/32 logits CRCs**,
with a matching text-completion count and successful terminal tape.
[The full-prompt receipt](ares-full-prompt-parity.json) pins the actual
ROM, independent oracle and run provenance. The elapsed host wall time
(1,452.7 s) is not a model throughput measurement. This proves all 14
pre-tokenized input IDs for this one bank prompt, not raw SD, controller
prompt encoding, display, silicon or speed.

For read-only re-verification use that receipt's independent ROM, SRAM and
native oracle pins with `--context 64 --max-prompt 19 --prompt-index 1
--prompt-tokens 14`. The bounded run is terminal; do not rerun lane 957.

The separate [text-byte receipt](ares-full-prompt-text.json) reuses those
pins, reads the bank through the actual ROM's DragonFS lookup, checks the
14 bank prompt IDs and label, and verifies all 32 logged hex pieces
against the bank's token table. They combine to 156 UTF-8 bytes; none
changes under the guest's ASCII substitution or length cap for this
fixture. This reconstructs the expected guest text buffer; it does not
observe rendering, measure general text quality, or test runtime encoding.

```sh
p=/Volumes/NVM/Tensor64-Private/results/falcon-w8/fullprompt-candidate-20261118
python3 -m scripts.audit_falcon_w8_text "$p/ares-headless-01" \
  benchmarks/n64/falcon_w8/ares-full-prompt-parity.json
```

### Accepted cap-1 receipt

The original run files (including the independent native build and verifier
receipts) are under:

```text
/Volumes/NVM/Tensor64-Private/results/falcon-w8/allocator-candidate-20261118/
```

The bounded runner source is [capture.cpp](capture.cpp). The recorded
`ares-headless-01/launch.json` pins the Ares revision, complete compiler
argv, build directory, binary, ROM, and run settings. The actual run command
was `./capture candidate.z64` from a fresh run directory with no prior save,
under an outer 1900-second supervisor; the capture program enforces its own
1800-second bound. Do not rerun lane 957 or use its ROMs. Do not run any
command here on physical SC64; the raw-SD W8 end-to-end route remains
unqualified. Use the vetted retained capture for read-only replay:

```sh
p=/Volumes/NVM/Tensor64-Private/results/falcon-w8/allocator-candidate-20261118
python3 scripts/audit_falcon_w8_testfs.py \
  --rom "$p/ares-headless-01/candidate.z64" \
  --rom-sha256 b3fa463dc3da737a2af3a63c5557c169b5b9b1847d78d938cb4a242123f813c9 \
  --sram "$p/ares-headless-01/capture.sram" \
  --sram-sha256 18edb53c5dd0dea2296c17e619aa00c3a0720fb0d236ef2cd3120488d733f774 \
  --oracle "$p/expected_32.txt" \
  --oracle-sha256 149e13305a36f499c76d9f6f9e8be7b278d7cdae77c2531f3e4572d70c482ff6 \
  --context 64 --max-prompt 1 --prompt-index 1 --prompt-tokens 1
```

### Separate raw-SD build: static preflight only

The clean `6099d66fc` build with `FALCON_W8_TEST_FS=0` linked the
allocator-owned W8 decoder and the raw SD read path. Its 1,425,408-byte
ROM has no DragonFS `model_weights.bin` entry. The executable selects
sector LBA 10,000,000 plus the bank-relative sector index, in at most
16 sectors per request. For the pinned bank, the sector-rounded byte
extent is 103,346,176 (LBA interval `[10000000,10201848)`). These are
build-time expectations, not evidence that any card has this bank.

The static ROM SHA-256 is
`2d8b476b9f7c1dc3de5248cc9faeeca2b4d07966fe8b7991dd4fdbfb54f33297`.
The private `rawsd-offline-20261118/` receipt (next to the TestFS
receipts) retains the audited config, ELF and disassembly. TestFS parity
does not qualify raw SD: first establish exclusive physical admission
and run a separate raw-bank verifier that proves the exact interval,
extent, bank digest and successful terminal marker. SD card behavior,
direct-DMA cache coherence and on-console parity/latency are untested
for this ROM. This section is not a deployment instruction.

The generic `falcon_sd_verify` target can be built offline with
`BANK_LBA=10000000`, `BANK_BYTES=103346176` and the pinned bank SHA-256
from the manifest. Give it a private scratch build/output directory.
The verifier uses the **padded** bank extent (not the decoder's
103,345,920 logical bytes). It always recompiles, relinks and repacks:
timestamp-based relinking on GNU Make 3.81 was observed to keep the
old ROM after a bank change in the same second. Its build config stamp
is diagnostic only. Bind the actual new ROM digest, successful build
status and independent extent/hash transcript before considering
physical admission. The legacy physical runner still admits only the
older 9,400,000-LBA manifest; this is not a W8 live-run path.

#### Cache-aligned raw-SD candidate (offline)

Commit `2b4327e5` requires a 16-byte-aligned destination for direct
cart DMA because the linked libdragon cache invalidation API requires
whole 16-byte lines. An 8-byte-aligned destination that shares a cache
line now uses the aligned bounce buffer. The clean raw-SD candidate is
`230d0a3f178b67781cc5991d42c8398c2338cde36e62d565c92f298a6da52470`,
retained with its build log and disassembly in
`rawsd-offline-20261118/align16-candidate/`. It still has no embedded bank.
The host byte-copy model passes 2,048 request cases covering both paths,
all destination alignments, partial sectors and the last logical bank
byte. This does not exercise DMA or cache behavior on hardware. The
previous raw build and both Ares ROMs are separate artifacts; their
receipts must not be assigned to this candidate.

#### Bounded SRAM logging (offline follow-up)

Commit `3b7ee80e` prevents overlong formatted output from extending the
SRAM DMA past the buffer. A saturated tape preserves complete prior
rows and records `SMOL_ERROR,sram_log_truncated` instead of appending
a successful terminal. A TestFS-only checkpoint now saves the accepted
prompt before prefill and each emitted ID/CRC pair before the next step.
Clean rebuilt raw and full-prompt TestFS images are retained at
`sram-log-offline-20261118/`; neither was executed. Use the older exact
receipts above for the runs, not the new hashes.

#### Full-prompt raw-SD candidate (offline only)

`make -C benchmarks/n64 falcon_w8_raw_full` builds the fixed ctx64/cap19/
index1/32-output profile as `falcon_w8_full_sd.z64`. It does not write an
SD bank or contact a device. The existing TestFS target remains distinct.
The clean raw image from `ee39a4ae` is
`5906558e17ee715dd0fdf0bc32e1c7b1bacbc63327e4881fe161b6b6e0243d90`;
its private `rawsd-offline-20261118/full-prompt-candidate/` receipt
contains the actual ELF, config and disassembly. The ROM has no embedded
bank. Its raw-ready log identifies the compiled extent, not its contents.

If a physical run is separately admitted, first establish the card
identity and extent ownership, and retain the outcomes of the exact
padded-bank verifier and decoder under one exclusive session. Pin both
uploaded ROMs and both captures in the session receipt. The offline
`scripts/audit_falcon_w8_raw_tapes.py` checks the supplied pins, exact
bank-verifier extent and digest, raw transport marker, 32 emitted
IDs/positions, 32 CRCs and terminal success against the independent
cap19 oracle. It cannot prove card identity, live origin, or exclusive
admission, and never sets those flags. Neither the new ROM nor this
transcript comparator has a physical W8 capture yet. Physical speed and
end-to-end prompt I/O are independent acceptance gates.

#### Optional embedding-only gather (offline native parity)

`make -C benchmarks/n64 falcon_w8_raw_gather` builds a separate raw
`falcon_w8_full_sd_gather.z64`; the accepted TestFS receipts and the
default raw-SD target do not adopt it. The experimental branch reads
32 code bytes and four scale bytes per g32 group of the input embedding
instead of the entire tied-head slab. The head scan, body slabs, bank
format, and group dequantization are unchanged.

Two current-source native ctx64/cap19 builds, with and without
`-DT64_FALCON_W8_EMBED_GATHER=1`, independently matched the retained
oracle SHA-256 `45fc7a17c2e3deb8a8e2bebe10eab4184027ff9ac2c79d8c4c3b91e3eb476672`
(all 32 token IDs and logits CRCs); the logged output pieces were also
identical between controls. Native bank API counters (not DMA):

| Phase (prompt 1) | Full slab | Gather |
|---|---:|---:|
| Prefill requested bytes | 110,739,456 | 102,489,984 |
| Decode requested bytes (each of five logged steps) | 103,071,744 | 102,482,496 |

The earlier pinned-bank sector model predicts 73 commands / 590,336 B
versus 32 / 16,384 B per embedding, or 8,035,328 fewer nominal SD
bytes across the 14-input prefill. This does not establish faster real
SD service: the gather uses 32 small, separated reads and the tied head
still dominates. The raw gather ROM SHA-256 is
`66c1dbefb23fe8cd23743e420b3c951328200ba6eceed3a2c6c8e0914deb371c`.
The private `rawsd-offline-20261118/embed-gather-candidate/` archive
has both native logs/receipts and the separate raw ROM/ELF/build log.
No guest execution, physical upload, DMA proof, or speed claim. Keep
the simpler baseline as the first admitted raw run.

### Physical cap-1 baseline (scalar CPU W8 GEMV) and RSP GEMV

Physical SC64 run `physical-20261119T002703Z-cap1` (ROM `falcon_w8_cap1_sd.z64`,
raw SD, bank LBA 4610560): **32/32 token IDs and 32/32 logits CRCs** vs the
cap-1 oracle. Median 87.73 s/token (min 87.56, max 92.95); SD raw 27.3-27.6 s
and 103,199,232 B per token, so about 60 s is scalar CPU GEMV (rsp_ticks=0).

`make falcon_w8_raw_cap1 FALCON_W8_RSP=1` / `make falcon_w8 FALCON_W8_TEST_FS=1
FALCON_W8_RSP=1` move the W8 g32 GEMV (body and head) to the RSP
(`rsp/rsp_gemv_w8.S`): the RSP returns `256*dot` per (group,row) as int32, the
CPU applies the group scale (`falcon_w8_gemv_dots`). Ares TestFS cap-1:
**32/32 IDs and 32/32 logits CRCs** vs the same oracle. Physical RSP numbers
are recorded in the lane RESULT.md.

Physical cap-1 with the RSP GEMV (`physical-20261119T011502Z-cap1-rsp`, ROM
`falcon_w8_cap1_sd_rsp.z64`): **32/32 IDs and 32/32 logits CRCs**, median
**37.62 s/token** (min 37.37, max 43.02; was 87.73), SD raw median 27.31 s.
fwd 30.95 s + head 6.66 s. SD is now 73% of the token.

### Host prefill snapshot (decode from token 1)

`T64_FALCON_STATE_DUMP=1` (native build, `T64_STATE_OUT=<file>`) writes the 14-token
prefill state (conv, FP32 SSM, FP16 KV rows, first token, logits CRC) as a big-endian blob
with CRC32s; `MODEL_FALCON_STATE_FILE=<blob> MODEL_FALCON_STATE_LOAD=1` embeds it as
`falcon_state.bin` and restores it at boot instead of prefilling;
`MODEL_FALCON_STATE_CRC=1` prints the console's own state CRCs after a real prefill.
Ares TestFS full prompt + RSP + loaded state: 32/32 IDs and CRCs vs the cap-19
oracle (sha256 45fc7a17...).

### Cart-SDRAM resident prefix (`FALCON_W8_RESIDENT_BYTES`)

`FALCON_W8_RESIDENT_BYTES=N` embeds the first N bank bytes as DFS `zz_falcon_resident.bin`
(the SC64 maps the ROM image into its 64 MiB SDRAM); the runtime reads bank offsets below N by
PI DMA (<=256 KiB chunks, bounce for unaligned) and only the remainder from raw SD.
The whole image must end below SDRAM 0x3800000: the SC64 USB-debug window
0x3800000-0x3900000 reads back as zeros, which corrupted the first 60 MB attempt. The `zz_`
name sorts the resident file after state/pi_blob so those sit below it. N=52,051,968 gives a
58,654,720-byte ROM. `-DT64_FALCON_RESIDENT_VERIFY=1` re-reads each DMA piece from SD and logs
`RESIDENT_MISMATCH` (diagnostic only; doubles SD time).
Physical (`physical-20261119T022631Z-res52`): 32/32 IDs + 32/32 CRCs, median 26.92 s/token
(was 37.62); split per token: SD 13.6 s (51.4 MB), SDRAM DMA 3.2 s (51.8 MB, 16 MB/s),
RSP/CPU/epilogue ~9.9 s. Ares TestFS (`ares-res52-20261119T022657Z`): 32/32 IDs + CRCs vs 45fc7a17.
