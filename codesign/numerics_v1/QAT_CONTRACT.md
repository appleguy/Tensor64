# Integer QAT reference contract v1 — experimental

This specifies **integer intermediates**, not an integrated model, production
ABI, differentiable QAT rule, RSP kernel, or replacement for the shared C
oracle. `qat_reference.py` is CPU PyTorch integer emulation; `qat_candidate.h`
and `fixed_gate.h` are standalone C candidates. Only the sampler test uses the
existing production shared C (`t75_sampler.c`). The other C references must be
integrated with guest and oracle together, and full trainer/ROM exactness and
quality evaluated, before deployment. No straight-through gradient is specified.

All inputs are already quantized; scale selection, float-to-code rounding,
clipping and their gradients are outside these interfaces. These functions
reject malformed inputs. Integer division on nonnegative values rounds to nearest
with exact halves upward unless otherwise stated; ties in argmax choose lowest
index. Outputs are integer tensors or Python integer scalars on CPU.

* **Router gate**: 1–255 signed 16-bit Q8.8 logits; subtract quantized max;
  exp terms are Q24, a pinned 257-entry `exp(-i/16)` table interpolated at
  Q8.8 resolution with half-up rounding, zero for differences greater than 16.
  Sum fits u32, since at most 255 terms each <= 2^24. Return lowest-index max
  and selected probability as u32 Q16.16, computed as `(2^40 + sum//2)//sum`.
* **Attention**: 1–255 *valid*, unmasked signed Q8.8 scores; same table,
  cutoff and Q24 sum as router. Every u32 Q16.16 probability is
  `(term*2^16 + sum//2)//sum`. Masked positions must be excluded and mapped
  back by the caller. Separately rounded probabilities need not sum to 65536.
  This defines the softmax intermediate only, not Q/K, value aggregation or
  the deployed attention algorithm.
* **RMS intermediate**: exactly 512 signed codes in [-2047,2047], sharing a
  positive power-of-two scale selected by the caller. Pass integer `epsilon_sum`
  in [0,2^31-1], representing rounded `512*epsilon/scale^2`. Sum code squares
  plus epsilon in u64; root = max(1, floor_sqrt(total*2^32)); each output is
  sign(code) times `(abs(code)*97184015999 + root//2)//root`, a signed Q16
  normalized value. The multiplier is round(sqrt(512)*2^32). The largest
  square sum is 2,145,387,008, so it fits s32; total plus allowed epsilon fits
  u32 and the shifted radicand fits u64. It does not quantize/apply the RMS
  weight. Q8.8 was rejected because it saturated the observed RMS inputs.
* **Sampler**: 1–16,384 signed s32 input codes and a bool seen vector of the
  same length. Multiply in s64 by 130 for unseen, 100 for seen positive, or
  169 for seen nonpositive; select lowest index with maximal rank. The guest
  shared-C ABI requires Q6 accumulators and a common positive scale; arbitrary
  float logits are not interchangeable with that ABI.

Run bit-for-bit randomized and edge-case C/PyTorch comparisons with:
`/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python -m unittest codesign.numerics_v1.test_qat_reference`.
The router and attention references use the same pinned table as the prior DEV
intermediate experiment; RMS uses the observed block-scaled intermediate but
requires caller-provided codes and epsilon. For DEV errors, input ranges and
known changed decisions see `FLOAT32_CENSUS.md`. These component tests do not
establish end-to-end greedy agreement, instruction cost or model quality.

## CPU straight-through training adapters

`qat_fake_quant.py` provides experimental float32 CPU adapters for router gate,
masked attention and block RMS. Their forward calls the integer references;
backward uses a float softmax or RMS straight-through surrogate. Router index
selection and sampler argmax remain nondifferentiable; sampler's integer
reference is already provided separately. RMS multiplies its exact Q16
intermediate by float weights and uses the caller-provided power-of-two scale
and integer epsilon correction. A zero row with zero epsilon has zero output
and zero surrogate gradient. Inputs are checked and clipping is rejected,
not silently saturated. These Python row-loop adapters are training research
primitives, not a performant kernel or an integrated trainer/guest contract.
`test_qat_fake_quant.py` checks exact integer-forward values, mask behavior,
invalid ranges and surrogate gradients.

## Q6 epilogue candidate

`epilogue_candidate.h` and `epilogue_reference.py` define an additional
standalone conversion candidate for the `tile_epilogue.h` operation
`(float)dot * (activation_scale/64)`. Dot is signed s32, scale is unsigned
Q0.31 in [0, 1), and output is signed s32 Q16.16. The signed s64 product is
rounded to nearest with ties away from zero after shifting 21 bits; overflow is
rejected without modifying the C output. The product fits s64 for all allowed
inputs. Scale quantization is external. The CPU float32 STE adapter converts
a float32 scale with nearest-even rounding, rejects output overflow, and uses
a float scale-multiply surrogate gradient. Converting an s32 Q16 code to f32
can itself round for magnitudes above 2^24; use `epilogue_q16` for bit-exact
integer codes. These are not deployed code or a guest oracle change.

For a finite real scale in [0,1) rounded to a representable Q0.31 code and a
non-overflowing output, absolute error against real `dot * scale / 64` is at
most `abs(dot)/2^38 + 2^-17`: scale quantization and final Q16 rounding. This
excludes f32 evaluation, scale outside the range, upstream dot error and the
weight/requantization consumers. Randomized C/PyTorch agreement, exact tie and
overflow cases, the rational bound, and STE gradient are covered by
`test_epilogue_reference.py`.

The optional route-preserving variant is also defined by
`route_preserving.h`/`route_preserving.py`: retain the unique f32 maximum ID,
require that it remains a maximum of the supplied Q8.8 codes, and return the
same integer Q16 gate. C rejects NaNs, ties and inconsistent codes without
writing outputs; the caller owns float-to-fixed conversion. Python's helper
rounds nearest-even and rejects clipping. C/Python randomized tests are in
`test_route_preserving.py`. This preserves the ID for the same input logits,
not the float gate bits or upstream logits, and is not a shared guest oracle.

`rms_bounds.py` gives a conditional real-arithmetic, per-row L-infinity error
bound against ideal RMS normalization given nearest code/epsilon rounding and
no clipping. It includes candidate integer root/multiplier/Q16 errors but not
floating-point arithmetic or integer weight quantization; see the derivation,
DEV scope and numerical limitations in `FLOAT32_CENSUS.md`.
