# SOL5 fixed-point RMSNorm + activation quantization

This directory contains the first standalone SOL5 RSP vector primitive. It
converts runtime FP32 `x` and `gamma` arrays to a bounded Q14 contract, forms
the elementwise product on the RSP vector unit, emits INT16 activation codes
and signed sums for each 64-code group, and returns the normalized scale as a
Q31 mantissa plus a binary exponent. `sol5_normq_scale_to_float` performs the
single scalar conversion needed by the existing E2E `float scale` field.

After `rspq_init()`, call `sol5_normq_rsp_init()` once and then
`sol5_normq_rsp_run(x, gamma, n, act, sums, &scale)`. Supported dimensions are
128, 256, and 512. All pointers passed to the RSP entrypoint must be 8-byte
aligned. The synchronous wrapper writes back both inputs, writes back and
invalidates output cache lines before DMA, waits for the overlay, and invalidates
the RSP outputs before returning. An E2E `e_quant` has enough sum storage for
the supported group count.

The RSP uses two passes over the FP32 inputs: one validates values and finds the
maximum `x` exponent; the second decodes Q14 values, computes Q14 products with
`VMULF`, computes rounded Q15 square terms with `VMULF`, and keeps the product
vector in DMEM. A final pass quantizes that DMEM vector, writes codes by
64-element group, and forms each group sum on the RSP. The CPU does no
per-element arithmetic. It performs cache maintenance and converts the one
returned scale pair when the caller needs an FP32 scale.

The contract and host reference are in `sol5_normq.h` and
`sol5_normq_ref.c`. Inputs must be finite. The maximum nonzero `x` exponent must
be between -12 and 14; FP32 subnormals round to zero. Gamma magnitude must be at
most 1.99993896484375 so signed Q14 conversion cannot overflow. Invalid input
leaves activation and sum outputs untouched. All-zero `x` or an all-zero
quantized product returns zero codes, zero sums, and the same 1e-8/8191 scale
floor used by the existing C kernel.

`host_test.c` checks exact fixed-contract gold vectors, transactional rejection
below and above the supported `x` exponent range, gamma range acceptance and
rejection, and bounded error against an independent FP32
RMSNorm+quantization oracle. On the deterministic 512-element case, the fixed
C reference reports scale relative error `1.88e-5`, maximum code difference 1,
maximum group-sum difference 10, and maximum restored-output error 1.13
activation-quantization steps.

The stress set covers `n=128,256,512` with 15 vectors: minimum-exponent inputs
where epsilon matters, maximum exponent 14, signed sparse vectors, pairwise
cancellation, and mixed exponents from -12 through 14, with gamma in `[0.35,
1.67]`. Its worst host-reference results are global relative L1 `5.51e-4`,
per-64-element relative L1 `5.97e-4`, scale relative error `3.74e-4`, maximum
code difference 1, and restored-output error 3.52 quantization steps. These are
host-reference results; they do not establish execution parity on an RSP or
timing on an N64.

Builds, run through the Moshi-visible wrapper during implementation:

```sh
make host-test
make native
```

`make native` uses `~/.local/share/n64-toolchain` by default and creates a
build-only ROM. The corrected base RSP image has 2,560 bytes of IMEM text and 2,768
bytes of DMEM data+BSS (668 bytes of data and 2,100 bytes of BSS); the linked
data includes the RSPQ shared DMEM structures from `rsp_queue.inc`. Both stay
below the 4 KiB RSP limit. The ROM is not evidence of RSP runtime parity or a
physical speedup.

The instruction contract follows SGI's *Nintendo Ultra64 RSP Programmer's
Guide*, Chapter 3: VMULF multiply format in Table 3-4 (printed p. 61), vector
add/clamp semantics (printed p. 67), and the RSPQ/SP-DMA interface in the pinned
libdragon `rsp_queue.inc` and `rsp_dma.inc` supplied by the native toolchain.
Corpus provenance and the guide's edition/rights notes are in
`/Volumes/NVM/n64-research/n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`.

The experimental rsp_sol5_normq_recip.S preserves the integer contract while
replacing each element's restoring division with a shared exact reciprocal,
vector products, one quotient correction and the original ties-to-even round.
HOST-CHECK: host_quant_reciprocal_test.c exhaustively checks 536,887,295 pairs
with 0 <= numerator magnitude <= maximum <= 32767, including maximum one.
Build its host test with clang -std=c17 -O2. Select the overlay with the SOL5
builder's --fixed-norm --norm-overlay options. Native compilation and the host
proof do not establish physical parity or a speedup by themselves.
MEASURED-PHYS: the combined full-context decoder passes this overlay's exact
CPU oracle at 659.159 ms/token; its norm stage is 52.265 ms/token, compared
with 133.511 ms/token for the scalar restoring-divider overlay. Both are
experimental and slower overall than the accepted CPU-activation decoder.
Evidence: SOL5 report, video_norm_recip_run1.

The further experimental rsp_sol5_normq_vector.S processes eight quotients
and signed32 lane sums per iteration, preserving the reciprocal, clipping,
residual correction and ties-to-even contract. Its native text is 3,064 bytes,
with the same DMEM footprint. It has build-only status until the existing
canaries and full decoder CPU oracle pass physical verification.
