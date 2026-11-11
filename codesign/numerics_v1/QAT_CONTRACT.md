# Integer QAT reference contract v1 — experimental

This specifies **integer intermediates**, not an integrated model, production
ABI, differentiable QAT rule, RSP kernel, or replacement for the shared C
oracle. `qat_reference.py` is CPU PyTorch integer emulation; `qat_candidate.h`
and `fixed_gate.h` are standalone C candidates. Only the sampler test uses the
existing production shared C (`t75_sampler.c`). The other C references must be
integrated with guest and oracle together, and full trainer/ROM exactness and
quality evaluated, before deployment. Straight-through gradients for the experimental candidates are described below.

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


## Existing shared-C Q13, Q6 and int8 KV forward

`shared_qat.py` implements **the current shared C**, distinct from the new
integer alternatives above. It is an opt-in CPU PyTorch training reference;
it does not modify the shared C or automatically rewire the trainer. Its
validated domain is finite f32 inputs, CPU nearest-even rounding and the G3
4,096-column limit. The reference rejects nonfinite values; the KV C routine
itself does not define a safe nonfinite conversion. Neither this reference nor
its tests establish whole-model or physical ROM identity.

* `quantize_act`: per-vector `peak=max(1e-8f,max(abs(x)))`, f32
  `scale=peak/8191`, f32 `inverse=1/scale`, and each f32 `x*inverse` rounded
  nearest-even and clamped to [-8191,8191]. It returns s16 codes padded with
  zeros to a 64-wide boundary, s32 sums per group and the exact f32 scale;
  source `benchmarks/n64/kernels/norm_quant.c:t64_quantize_act`.
* `kv_quantize`/`kv_store`: independently for each key/value head, f32
  `scale=max(1e-8f,max(abs(x)))/127`, f32 reciprocal and multiply, nearest-even
  integer rounding clamped to [-127,127]. K uses `[head,pos//8,dim,pos%8]`,
  V `[head,pos,dim]`, with separate f32 per-head/per-position scales. The
  functional store copies the incoming banks and alters only the selected slot;
  source `benchmarks/n64/kernels/kv_store.c:t64_kv_store_ctx`.
* `gemv_q6`: signed INT4 unpacked codes and per-8-row/per-64-column unsigned
  Q15 scales, s16 activation codes, group dot in integer arithmetic, then
  **floor** each `dot*scale/512` before summing groups with checked s32 final
  output. `q6_epilogue` converts to f32 using separate `scale/64` and
  `(float)q6*factor` steps, rejecting nonfinite output. Sources
  `benchmarks/n64/kernels/gemv_i4.c:t64_gemv_i4_q6_checked,t64_q6_epilogue`.
  The reference accepts row counts divisible by eight and column counts
  divisible by four, including a partial final 64-column group.
* `encode_weight_q15` follows the existing trainer 8x64 max/7 code choice,
  nearest-even INT4 and Q15 scale rounding and trainer scale clamping;
  exporter range policy is stricter. `linear_ste_from_weight` combines this
  with Q13 and Q6/f32 forward for batched CPU tensors; its backward is a dense
  float linear surrogate, **not** the derivative of the discrete kernel.
  `kv_ste` uses shared KV codes/scales forward and identity backward; dequantized
  float values alone do not reproduce all attention operation ordering.

`test_shared_qat.py` compiles and calls the actual shared C kernels, comparing
activation codes, group sums, scale bits, all KV bank/scale bytes, Q6 integer
outputs and epilogue float bits across random and tie/boundary inputs; it also
checks the opt-in adapter's C-forward and gradients. For CPU experiments `with shared_c_qat(model):` from
`shared_qat_integration` enables the Q13/Q6 projections in hybrid attention
and shared and routed SwiGLU projections and int8 per-token, per-head K/V after RoPE, with STE
backward. Call the model with QAT enabled; the context rejects existing attention
optimizations and restores module methods even on exception. It is deliberately
slow and is not safe for concurrent model use or compiled blocks.

This is only a partial integration: attention reduction still uses float SDPA,
and RMS, RoPE, expert SiLU/dispatch, router, head and other kernels still use trainer
arithmetic. The dequantized KV is not a bit-exact integer attention reduction.
Whole-model parity is therefore not established and this must not be presented
as a ROM-matching training forward. GPU support is not implemented.

## Experimental CUDA projection and KV integration

`cuda_qat.py` supplies experimental batched-FP64, per-group FP64, int8-limb
and int32-chunk Q13/Q6 projection STEs, plus int8 KV STE. The separate
`experimental_cuda_qat(model, method='batched_fp64')` context installs these
only on hybrid attention, shared FFN and routed expert projections; the existing
CPU API is unchanged. It must remain active around compiled execution and is
not safe for concurrent use. Inputs and parameters must be finite float32,
with matching devices and shared-C-compatible matrix geometry. Out-of-range
Q6 accumulators trigger a device-side assertion that may invalidate the CUDA
context; validate bounds before use.

CUDA scalar float32 division differed from CPU on a sampled random case; the
experimental path uses float64 division followed by float32 rounding. On a
4090, GPU0 job 112 compared batched-FP64 eager and compiled projection and KV
against the C-tested CPU reference on random input and 32 layer-0 DEV
attention-norm rows (512-wide), and checked STE gradients within tolerance.
It measured 0.272265 ms for the DEV 32x512-to-64 forward. This is not a
whole-model or training throughput measurement; it does not validate all
activation ranges, attention arithmetic, FFN nonlinearity, norms, routing,
head or end-to-end ROM parity. CPU references define the supported finite
input domain; CUDA data-dependent finiteness is not checked inside the graph.
GPU0 job 111 measured 33,977 layer-tokens/s for a synthetic compiled single
SwiGLU layer, batch 64, width 512, hidden 704, forward plus backward for ten
steps after warmup, with no optimizer step. This is not decoder tokens/s and
does not establish whether a three-hour continuation will be practical.
