# SOL5 fixed-point softmax / attention weight primitive

This directory defines a standalone RSPQ overlay and an independent host
reference for converting one query head's Q8.8 attention scores plus
per-token FP32-derived V scales into nonnegative Q0.15 weights and one scalar
output scale. The batch API queues all eight GQA query heads, then uses one
`rspq_flush` and one syncpoint wait for the attention call.

The ABI is in `sol5_softmax.h`; `sol5_softmax_rsp.h` exposes the target calls.
Every input record is 1040 bytes and every output is 272 bytes. The RSP
inspects only the first `n` slots (at most 128), and flags clear means padded
or masked. Those output slots remain zero. A valid token with V scale zero
still participates in the softmax denominator, matching softmax followed by
per-token V scaling.

`sol5_softmax_enqueue8` reports only queue/argument errors; after its single
wait, inspect each output's status. `sol5_softmax_run8` waits once and returns
the first non-OK per-head status.

The fractional LUT product is renormalized repeatedly (up to two shifts) to preserve the block-floating mantissa invariant. A single shift was insufficient and was caught by the trained-decoder parity gate; the host suite now sweeps all fractional positions over eight integer boundaries.

The RSP finds the maximum score, computes `exp(score - max)` from a Q1.15
block-floating LUT, accumulates the denominator in Q9.23, and finds the
largest `exp(score - max) * vscale`. It quantizes each ratio against that
largest product into `[0,32767]`. The returned scale metadata describes
`max(exp * vscale) / (sum(exp) * 32768)`, so multiplying a code by the
metadata reconstructs the desired normalized coefficient. This avoids a
per-token divide; the caller's scalar metadata conversion and use remain part
of its timed path.

The CPU still computes and converts every score inside the timed attention
path. For the existing kernel, preserve binary32 operation order:

```
score = ((float)dot * qscale) * kscale * 0.125f
score_q8 = round_to_nearest_even(score * 256)
```

`sol5_score_from_dot` implements that conversion. It rejects NaN, infinity,
and values outside the signed Q8.8 interval `[-128, 32767/256]`; it never
silently saturates. The converter performs no max subtraction. A caller may
subtract the per-head maximum before conversion because softmax is invariant
to a common score offset; that scan/subtraction remains caller-side timed
work. It must still reject a translated score outside Q8.8. The RSP does not
clip logits. `sol5_vscale_from_f32` converts the per-token V scale (including
finite FP32 subnormals) into unsigned Q1.15 mantissa plus exponent. Both
conversions are caller-side work and are included in any end-to-end timing.

For a `score_q8` delta, the LUT covers the full representable difference
`[-65535,0]` without logit-tail clipping. The fractional table has 1/256
natural-log spacing. Values are rounded into Q1.15, multiplied with the RSP
`VMULF` rounding rule, and kept block-floating so small exponentials do not
underflow during LUT evaluation. Q9.23 denominator rounding and final Q0.15
weight rounding are part of the fixed contract. The host comparison suite
checks reconstructed coefficients against FP64 softmax with original FP32
scores and scales, including quantization, random contexts, score extrema,
scale extrema, and exponent-dominant cases; its acceptance bound is relative
coefficient L1 error <= 0.006. This is a tested empirical bound, not a proof
for all possible inputs. The C reference is the exact fixed-contract oracle;
physical RSP timing or console correctness has not been measured here. The expanded host suite covers 2306 coefficient comparisons. Decoder integration additionally passed 61440 attention-head comparisons across five full-context fixtures with maximum local relative L1 0.00216993, preserving all five next-token IDs. These fixtures are correctness checks, not language-quality evidence.

The RSP work is fully inside the overlay call: one score-max scan, then one
numeric pass that evaluates the exponential for every valid slot, accumulates
Q9.23 `sum(exp)`, and finds the maximum `exp*vscale`; then one output pass
that recomputes the exponential for each valid nonzero-scale slot, multiplies
by V scale, and performs a 15-step restoring Q0.15 ratio division. Thus the
LUT exponential is evaluated twice per valid nonzero-scale slot and once per
valid zero-scale slot. The overlay reads one 1040-byte input block and writes
one 272-byte output block per head. Eight head commands are queued before the
single API flush/syncpoint wait.

To build reproducibly with the configured native toolchain:

```
make host-test
make native
```

The native target is a compile/link probe only. It is not run or uploaded.
The libdragon RSP linker's `size` report for this source was 1,864 bytes of
text and 2,088 bytes of data plus 1,312 bytes of BSS. Since this source
includes `rsp_queue.inc`, these totals include its queue engine/state as well
as this overlay's LUT and input/output scratch: IMEM text is 1,864/4,096 bytes
and DMEM data+BSS is 3,400/4,096 bytes. These are static link sizes, not
physical timing evidence.

`rsp_sol5_softmax_recip.S` is an isolated implementation of the same integer
contract. It computes `R=floor(2^31/d)` once per head, then uses two vector
products for `q0=floor(n*R/65536)`. For `n<32768` and `16384<=d<32768`, q0
underestimates the true quotient by at most one. The residual is less than
`1.5*d<65536`, so a low-word product recovers it exactly; one correction and
the original half-up round finish the division. It preserves the exponent
delta and the maximum across helper calls. This is not a VRCP approximation.

Reproduce the exhaustive host arithmetic check with:

```
clang -std=c17 -O2 host_reciprocal_ratio_test.c -o /tmp/sol5-ratio-test
/tmp/sol5-ratio-test
```

This checks every normalized denominator and every numerator below 32768.
It does not validate vector instruction behavior or timing. Select the
candidate with the SOL5 builder's `--fixed-softmax --softmax-overlay` option;
the ordinary C oracle and full-context physical CRC gate remain mandatory.
The candidate is not promoted without those physical checks.
