# SOL5 RSP RoPE, bounded standalone slice

`sol5_rope_rsp_run(x, cos_q15, sin_q15, heads, out)` rotates 2 or 8 contiguous
64-element FP32 heads using the paired layout `(j, j+32)`. Call
`rspq_init()` and `sol5_rope_rsp_init()` first. Each caller-owned Q15 table has
32 entries; table preparation stays outside the primitive. Input, tables, and
output must be 8-byte aligned in RDRAM, and output must not overlap an input.
The wrapper returns false for unsupported shape, exponent, trig-table norm, or
Q14 representability.

The RSP validates the full call before writing output. It rejects non-finite
inputs and nonzero per-head maximum exponents outside `[-12,14]`; subnormal
inputs round to zero. The block exponent is `E=max_exponent+1` per head (zero
head uses `E=0`). Q14 input conversion uses round-to-nearest-even and rejects a
value outside signed Q14 `[-16384,16384]`; it does not clamp. Each cosine/sine
pair must have VU-rounded Q15 norm in `[32700,32800]`, which admits unit-circle
Q15 tables including axis and diagonal corners while rejecting invalid table
values. Paired products use `VMULF`; add/sub results are therefore in Q14 and
fit without saturation under the table-norm contract. The RSP packs the
rotated Q14 integers back into exact binary32 values `q * 2^(E-14)` by building
their sign, exponent, and fraction bits on the RSP. The CPU performs no
per-element arithmetic or output conversion.

`sol5_rope_ref_fixed` is the portable integer contract oracle;
`sol5_rope_ref_float` computes the continuous rotation using the provided Q15
table values. `make host-test` verifies exact identity/quarter-turn vectors,
all-zero and subnormal heads, signed and sparse data, exponent boundaries,
2/8-head layouts, and axis/diagonal trig corners. The worst observed error was
1.0 Q14 step against the FP64-evaluated FP32-input oracle; the bound is 2.0
steps. Invalid exponents, nonfinite values, unsupported input range, and invalid table
norms are transactionally rejected by the C reference. These host results do
not establish RSP runtime parity.

The synchronous CPU wrapper performs writeback for FP32 input and both trig
tables, writeback+invalidate for output and an 8-byte status word, queues one
24-byte RSPQ command, flushes and waits, then invalidates output and status.
RSP DMA payload is `heads*256 + 128 + heads*256 + 8` bytes: x input, the two
tables once per call, FP32 output, and status. That is 1,160 bytes for 2 heads
and 4,232 bytes for 8 heads. This byte count excludes cache-line rounding,
RSPQ queue traffic, and CPU call/flush/wait overhead. Q15 table construction is
caller-owned and outside those costs.

`make native` builds `sol5_rope_link_probe.z64` with the native toolchain. Its
main initializes and polls SC64 AUX, registers the overlay, and prints
`T64_SOL5_ROPE_LINK_PROBE`; it never invokes RoPE. It is a link probe only.
The compiled overlay is 2,088 bytes of IMEM text and 1,600 bytes of data+BSS
(552 bytes data including RSPQ state, 1,048 bytes BSS), below the 4 KiB RSP
limits. No console run, physical speedup, or runtime parity is claimed.

Instruction semantics follow SGI's *Nintendo Ultra64 RSP Programmer's Guide*,
Chapter 3, Table 3-4 (VMULF) and the vector add/subtract section (printed p. 67).
The queue/DMA interface follows the pinned native `rsp_queue.inc` and
`rsp_dma.inc`. The guide's edition and source provenance are recorded in
`/Volumes/NVM/n64-research/n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`.

The positive Q14 endpoint +16384 is accepted: RNE of a maximum just below a power of two legitimately reaches it. It fits int16; the validated trig norm keeps rotated magnitudes below 23,200. This preserves the two-step error gate without clipping the input. The target wrapper checks the complete 64-bit DMA status, because rejection is big-endian words `{1,0}` and checking only low32 would falsely accept it.
