# Mamba2 fixed-point scan reference (2026-10-24)

## Scope

This note records a CPU-only fixed-point C reference and host oracle for the
Mamba2 scan row, as a basis for a future N64 probe ROM. The reference includes
the 64-element recurrence update and C dot product. It deliberately excludes
softplus/decay preparation, normalization-scale tracking, convolution,
projections, and output gating.

## Numerical contract and source anchor

The recurrence uses signed Q15 state/B and `r`/`c`, and signed Q14 `C`:

```text
state_next[n] = sat_int16(floor((state[n]*r_q15 + B_q15[n]*c_q15 + 0x4000) / 2^15))
dot = sum_n(state_next[n] * C_q14[n])
```

This matches the stated update in the existing scan assembly
`benchmarks/n64/rsp/rsp_mamba_scan.S` and the scalar fixed-point fallback in
`benchmarks/n64/falcon_decoder.c` (source-derived behavior at repository
revision `6da7e66148ae647e190d38d944fe4ab6284d23df`). The C reference performs
explicit signed floor division rather than relying on implementation-defined
right shift. It accumulates the dot in int64; an eventual int32 probe output
needs a separately established range/narrowing rule.

## Oracle and evidence class

`codesign/mamba2_ref/host_oracle.py` independently computes the quantized
arithmetic using NumPy float64. All products and sums in the test ranges are
exactly representable; the oracle uses `floor((acc + 16384)/32768)`, clamps to
int16, and calculates the dot from updated integers. The committed vectors
cover zero, signed ties, clipping boundaries, and four deterministic random
rows up to full int16 input ranges.

Verification command: `python3 codesign/mamba2_ref/host_oracle.py`.
Observed result: PASS, 4 cases / 7 rows, with C compiled using `-std=c11 -O2
-Wall -Wextra -Werror`. This is **host numerical evidence only**. It is not an
Ares result, a physical N64 measurement, or evidence of probe-ROM timing.

## Open probe integration check

Before using the reference as a ROM oracle, establish that all legal candidate
inputs keep the RSP output contract in range (or explicitly match the RSP's
full accumulator extraction and output narrowing), then compare the compiled
RSP path against these fixtures. No console access or training run was used
for this reference task.
