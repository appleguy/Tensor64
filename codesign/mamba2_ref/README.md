# Mamba2 scan fixed-point reference

This directory isolates the recurrent scan row used as a basis for a later
probe ROM. It covers the scan stage only: it does not calculate softplus,
`dA`, per-row normalization coefficients, input projections, or output gating.

## Numerical contract

- `state` and `B` are signed Q15 int16 values; `C` is signed Q14 int16.
- `r` and `c` are signed Q15 int16 coefficients.
- For each state element, calculate `acc = state*r + B*c` in signed 64-bit
  arithmetic, then `floor((acc + 16384) / 32768)` and saturate to int16.
  This pins negative half-way behavior too; it is not C's default truncating
  division rule.
- The row output is the exact signed 64-bit sum of updated state times `C`.
  A probe ROM that writes this to int32 must define and prove its legal range
  or narrow explicitly; this reference does not silently wrap or saturate it.
- No C floating-point arithmetic, fast-math, FMA, or implementation-defined
  signed right shift is used.

## Reproduce

From the repository root, generate the deterministic vectors and run the
host oracle:

```sh
python3 codesign/mamba2_ref/generate_vectors.py
python3 codesign/mamba2_ref/host_oracle.py
```

The harness compiles the standalone C reference with warnings as errors and
compares every updated state element and dot product against a NumPy float64
oracle. Test vectors are committed in `test_vectors.json`; regeneration uses
NumPy seed `0x4D414D32`.

The NumPy oracle represents the quantized integer products exactly in float64,
applies the stated floor/offset operation, and does not invoke the C code or
round through a narrower float. Covered cases include all-zero inputs,
positive and negative half-way values, saturation boundaries, and a seeded
range sweep through full int16 state/B values. These are host numerical
fixtures, not physical console measurements or a claim that a full Mamba2
layer has been validated.
