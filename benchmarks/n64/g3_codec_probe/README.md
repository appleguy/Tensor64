# G3 codec host prototype

`codec.py` defines a host-only, deterministic tile/matrix wire format. A Q4
symbol sequence is the paired byte's low nibble followed by its high nibble
XOR 8. Q4 data stays byte-for-byte unchanged. Lossless uses the seven most
frequent symbols per matrix (ties by symbol number), MSB-first 3-bit indices,
index 7 followed by a 4-bit literal, and 16-byte payload alignment. A tile
falls back to its original 1024 bytes whenever the aligned compressed payload
would be at least 1024 bytes. An all-escape tile would use 1792 bytes before
fallback, so the actual payload never exceeds 1024 bytes. Matrix metadata is
64 bytes of codebook plus a 64-byte-aligned big-endian offset table of one
32-bit start/raw flag per tile and one terminal offset. Offsets are relative
to the payload. Each matrix has its own table and terminal bound. Scales and
non-code bytes must be copied verbatim in a future record/container ABI.

Q3 is an experimental quantizer, not a trained model: for each Q4 code `c`
use `q = clamp(floor((c-8)/2), -4, 3)`, store `q+4` in 3 bits, and reconstruct
`2*q` with the original scale. This uses 768 bytes per 1024-byte Q4 tile.
Changing Q4 to Q3 alters weights and has not passed a model-quality test.

`python3 -m unittest discover -s benchmarks/n64/g3_codec_probe -v` runs
randomized, fallback, boundary, truncation, integer dot, and cross-language portable C decoder checks.
`python3 benchmarks/n64/g3_codec_probe/verify_export.py > report.json` checks
all code tiles against an independent decoder and Q3 integer oracle in the
SHA-bound trained physical-counter ROM. Its JSON contains offsets and sizes,
not trained weights. Scale extents are checked and charged in that scan. A separate host-only
record container preserves every non-code byte and is exercised separately by
`python3 benchmarks/n64/g3_codec_probe/verify_records.py --all`; it is not a
hardware wire ABI.

The SHA-bound trained build `build/obj/rsp_scaled_i4.elf` has `.text`
0xF00 = 3840/4096 bytes (256 free IMEM) and `.data` 0xF90 = 3984/4096
bytes (112 free DMEM), including RSPQ, command, activation, constants and
the 0xD10-byte paired-kernel state. A separate v3 trace overlay linked at
4064/4096 IMEM and 4096/4096 DMEM. Neither includes a codec; even one 1024-byte
decoded tile cannot be added to the production build without reusing a live
allocation or changing the schedule. Decoder code, codebook, offsets, encoded input, decoded staging,
command state, activation and overlapping DMA buffers all need a linked
allocation and lease audit. Three-slot figures in the export report are size
accounting only, with no proof of last-reader ownership or production fit.

The legacy Tick group price rounds an isolated legacy unpaired body slope of
607.451 Count ticks to 608 after empty-control subtraction. The standalone
paired IRQ probe's 434.228346 slope rounds to 435; it uses resident group
inputs, alternating interrupt-chained shared/expert-sized PI transfers, and
Count wall observations including polling/interrupt effects but excluding
command DMA. The independent 434.244271 probe uses CPU-polled 64 KiB PI
transfers with interrupts disabled. Neither slope is exclusive in-situ RSP
service. The paired-body graph predicts 759.267179 ms versus the trained
778.213142 ms; the legacy reference gap is 4.124246 ms. Neither gap is a
universal correction. The requested probe must decompose production paired
body, full command, SP DMA, observer and interrupt scopes before replacing a
price, and must measure actual candidate decoding under the real chain.

The checked-in `trained_export_host_report.json` reports ROM SHA-256
`f0678839e34e079b73d3302139c7a671095fc46e55789f47219559c172da816e`,
56,480 verified tiles, 110 records, and actual per-matrix ROM/scale offsets.
Worst-route logical chain sizes are 13,786,880 / 11,813,952 / 10,387,200
bytes for Q4 / lossless / whole-model Q3. The conservative three-slot sizes
are 4,136,064 / 3,570,240 / 3,116,160 bytes respectively, before any decoder
scratch or new allocations. None of these measurements prove ring lifetimes
or execution service time. No candidate console ROM exists yet.

Calibration sources: `codesign/tick_e2e/TICK_BOUND_SCOPE.md`,
`codesign/tick_e2e/g3_paired_pi_irq_calibration.json`, and
`docs/research_notes/2026-11-11_path_to_2toks/03_tick.md`. The production ELF
inspected above has SHA-256
`b5b88421cda70a882142683c3522aac655e5dce7cbda2a9fe60df7b706b346cd`.
