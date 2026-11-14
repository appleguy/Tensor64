# Float-scale setup experiment — build-only, NOT ADMITTED

## SOURCE contract (checkout b1e504c5; verify_sources.py pins actual blobs)
`kernels/norm_quant.c:t64_quantize_act` rejects nonfinite inputs, finds
`amax=max(1e-8f,abs(x[i]))`, then produces binary32 `scale=amax/8191.0f`;
activations use nearest-even rounding and clamp to ±8191. No bound on finite
input magnitudes establishes `scale<1`, and upstream dot extrema and an
acceptable output/route error budget are not specified by this source.
`e2e_decoder_v1/e2e_core.c:quantize,gemv_with_quant` transfers that float to
`e_quant` and computes one `f=scale/64` per GEMV. `g3_champ16k_runtime_v1/
tile_epilogue.h:g3_tile_epilogue` also computes f once per matrix invocation,
then applies it to each 32-row tile; it includes RSP synchronization/unpacking
outside this experiment. `rank_head.h:g3_rank_head` uses 128 rows, requantizes
the 128 floats to a new scale, then computes the vocabulary logits and selects
best by integer dots. The G3 generator `configure_sol11.py` changes the
vocabulary to 16384; the unconfigured e2e header says 8192. `DOT_BYTES=65536`
in `heldout_x5_v6/x5v6_common.h`; `rsp_gemv` additionally checks dimensions.
These are source-derived shapes, not an assertion that every tested shape is
an observed invocation. No scale is charged once per token or across GEMVs.

`probe_float` extracts the source scalar expression on already-unpacked signed
32-bit Q6 dots: binary32 `(float)dot * (scale/64.0f)` to binary32 output.
It intentionally excludes rank selection, DMA, unpack, polling and quantizer.
`probe_fixed` takes the same float scale and outputs float, includes one actual
float-to-Q31 conversion per invocation and calls the original
`numerics_v1/epilogue_candidate.h:t64_epilogue_q16` per dot. It is not a
production integration. Length is guarded to 1..16384; null pointers reject;
input/output must be valid nonoverlapping arrays of that length. Baseline
retains source IEEE behavior even for negative, nonfinite, or large scale.
Candidate rejects nonfinite, negative, >=1 and any scale whose nearest-even
Q31 code exceeds INT32_MAX; -0 is accepted and becomes +0. Binary32 scale is
converted exactly to double, multiplied by 2^31 and rounded nearest-even.
Each signed dot times Q31 is rounded to Q16.16 nearest, ties away from zero;
overflow rejects. Prior output elements may have been written on rejection;
callers must discard the entire output. Q16-to-float can round for codes above
2^24. The proposed fixed method can lose signed zero and is not bit-exact to
float baseline. `probe_admitted()` unconditionally returns false.

For non-rejected finite scale and output, the mathematical Q16 result satisfies
`abs(q/65536 - dot*scale/64) <= abs(dot)/2^38 + 2^-17`; this excludes the
additional binary32 output conversion, baseline floating operations, upstream
errors and downstream quality/rank effects. This is a bound, **not an accepted
model error policy**. Failure/rejection is not replaced by zero. There is no
source evidence that the trained model stays in the candidate domain or that
this bound is acceptable.

## HOST and TARGET-COMPILED
From repository root: `python3 codesign/numerics_inventory/float_setup_probe/test.py`
and `codesign/numerics_inventory/float_setup_probe/build.sh`. Host tests use
independent rational nearest-even and integer nearest-away references, explicit
positive/negative ties, 3000 reproducible binary32 bit patterns, nonfinite,
negative, boundary, underflow and overflow, partial-write failure, float
baseline, error bound, and lengths 1/8/32/64/128/1024/8192/16384. The latter
uses generated adversarial dots, not private model data. HOST pass is not N64
execution or physical timing. Drift guard verifies whole source blobs before
testing/building; updating a pin requires re-review of the extraction.

Build-only GCC 16.2.0, `-march=vr4300 -mtune=vr4300 -mabi=o64 -O2
-fno-fast-math -ffp-contract=off`: big-endian MIPS relocatable object, `.text`
720 B, `.sdata` 32 B, `.data`/`.bss` 0 B; GCC stack-usage says 0 B each
function, excluding callers/interrupts and any future wrapper. No link/ROM,
console execution, FCSR validation, or total-runtime footprint is claimed.
Object, disassembly, stack and full command/hash receipt are regenerated under
`/Volumes/NVM/Tensor64-Private/working/float-setup-probe/` by build.sh. Object
SHA256 `322f871baefc5eb5ba1f04877807fc5d39f42cb917f34dfbe17afae888bc0aab`;
disassembly SHA256 `90c49121870a045293ed83e59622024f2d3e79c0f28a9bf22f1b8e9d3151f2bc`.
Compiled disassembly includes setup in `probe_fixed`; host Apple M2 Ultra, no
host elapsed time is used as a target cost.

## PHYSICAL and next evidence question
Existing independent **MEASURED-PHYS** precomputed-Q31 experiment at 128x64
had fixed-to-float 155850–155851 Count versus float 65679–77966, all 63 paired
samples slower (inventory a20f5d5c, `epilogue_cost_calibration.json`). It did
not include float-to-Q31 setup; neither those numbers nor this build determine
complete-setup Count. **Complete-setup physical Count: UNKNOWN.**

Actionable source-domain question for the model/runtime owner: for each actual
rank-head and tiled GEMV invocation, provide pinned workload/weights identity,
per-invocation float32 activation scale bit patterns, signed dot minima/maxima
and lengths including 16384, scale lifetime/reuse, FCSR rounding/exception
mode, and an approved absolute/relative output and rank/route error policy;
include outliers and failed quantizations, not only averages. Which invocations
may reject/fallback, and how is fallback cost charged? Without that evidence,
admission stays false even if synthetic tests pass.

After lead review and separate authorization only: a minimal future single
paired physical batch should compare matched baseline and complete candidate,
with one setup per actual scale lifetime, 128 and 16384 head lengths plus any
owner-established tile shape, measured realistic and boundary scales/dots;
verify both outputs and rejection, use observable checksums, warm cache and
separate empty/control intervals, randomized paired ordering and repetitions,
Count spread and pinned ROM/toolchain/FCSR/hardware provenance. Include output
conversion and separately identify any unpack/cache/rank work; no cross-shape
extrapolation. This object alone is not such a ROM or an authorization.
