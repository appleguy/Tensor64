# N7 numerical ABI and certificates

**HOST / ANALYTIC; UNCLEAN.** This is `n7-q6-v1`, a declared output-head scenario,
not certification of a deployed student. Residuals: no trained 16K head, no
corpus-derived hidden distribution, no model quality/data-cleanliness claim,
no DMA/console/emulator/simulator execution, no whole-model fit or N64 timing.

## Source binding and numerical scope

`source_manifest.json` pins the inspected source bytes. `vendor/head_argmax.c`,
`gemv_i4.c`, `norm_quant.c`, `t64_kernels.h`, and `blobfmt.py` are byte-identical
copies from canonical source. The full-scan baseline calls the original
`t64_head_argmax(..., out_logits=NULL, vocab)`; it has not been reimplemented.
The skip path uses the same packed readers. An independent NumPy integer oracle
also checks every score against the original `t64_gemv_i4_q6`.

Arch A declares vocabulary 16,384, d=512, rank=128, and **head_tied_input=false**.
The training parameters are A[512,128], B[128,16384]. Deployment uses A transpose
[128,512] and B transpose [16384,128]. Input embedding stays separate. No bias,
vocabulary permutation, approximate shortlist, or implicit tying is introduced.

The training QAT branch performs two floating-point linears with fake-quantized
weights. It does **not** requantize the intermediate rank vector in that branch.
The packed e2e simulator requantizes each linear's input. Its old shape constants
and exporter assertions are for a different 8K dense/Engram graph. The synthetic
factorized-head ROM uses yet another fixed shift/clamp rank requantizer. Neither
is adopted as proof of the complete Arch-A deployment ABI.

For this experiment:

1. B has rows padded to a multiple of 8; `vocab` excludes padded rows. Its width
   is exactly 128. Tiles are 8 rows by 64 columns, group-major. Tile index is
   `g*(padded_rows/8)+r/8`. Each 256-byte tile has 16 groups of eight big-endian
   u16 words. Word lane `r%8` packs columns `4*j+k` at nibble shift `4*k`;
   decode is nibble minus 8, giving [-8,7].
2. Scale planes have one big-endian u16 Q0.15 value per tile in identical tile
   order. Values are 0..32767; zero is admitted only for an all-zero tile,
   matching `export_tile_bits_v1.py`. The older e2e exporter allows only 1..32767.
   Metadata uses the serialized integer scale, never the earlier FP32/FP16 scale.
3. A query to B is exactly 128 signed INT16 codes in [-8191,8191]. In the
   complete-head timing wrapper, canonical `t64_quantize_act` quantizes finite
   FP32 hidden[512], canonical A GEMV emits FP32 rank[128], and the same quantizer
   produces B's rank codes. It uses `amax=max(1e-8,max(abs(x)))`, binary32
   `s=amax/8191`, reciprocal multiplication, `lrintf` in round-to-nearest-even,
   and clipping to [-8191,8191]. No FMA/fast-math: compile with
   `-fno-fast-math -ffp-contract=off`.
4. Each row score is the signed Q6 integer
   `L_r = sum_(g=0,1) floor(S_rg * sum_(j=0..63) C_rgj*q_gj / 512)`.
   The dot is INT32, multiplication and accumulation are INT64, final score
   fits INT32. There is no post-GEMV saturation in this ABI. Negative division
   uses floor, not C truncation. Choose maximum score, then minimum token ID.

Dot magnitude is at most 4,193,792; scale product magnitude is at most
137,417,982,464. The two-group negative score bound is -536,788,994, safely
inside INT32. Bounds themselves stay INT64, including centroid overestimates.
The preceding A projection also checks overflow and finite output in the
canonical helper. Invalid dimensions/scales/zero tiles are rejected offline;
query ranges are checked online. NaN/Inf float inputs are rejected.

This certificate includes all **runtime** floors in the chosen B ABI. Quantizer
rounding/clipping has already occurred and its actual integer output is the
query. No approximation error allowance is needed to compare two paths using
that identical query and the identical packed B. This does not bound the error
relative to the float training model; claiming that would require a different
certificate and the N1 model ABI.

## Two metadata schemes, both conservative

Let the exact effective integer weight be `W_rgj = S_rg*C_rgj`. Blocks contain
contiguous token IDs, with no row permutation. All metadata is computed offline
from these integer weights. Block ends exclude invalid padded rows.

**Component intervals (scheme 0).** Store `lo_gj=min_r W_rgj` and
`hi_gj=max_r W_rgj`, each INT32. Choose `e_gj=hi_gj` when `q_gj>=0`, else `lo_gj`.
For every row in the block, `sum_j W_rgj*q_gj <= sum_j e_gj*q_gj`. Hence

`U_interval = sum_g floor(sum_j e_gj*q_gj / 512) >= L_r`.

This uses the exact group floor *after* summing coordinate products. Rounding
each term or replacing the two floors by a different expression is not the
implemented formula. Payload: 2*128*4 = **1,024 bytes/block**.

**Integer centroid + L1 radius (scheme 1).** Set
`center_gj=floor(sum_r W_rgj / block_valid_rows)`, and store
`R_g=max_r sum_j abs(W_rgj-center_gj)`. Center rounding is harmless: the radius
is computed from the actual rounded integer center, not an ideal mean.
Let `Q_g=max_j abs(q_gj)`. Hölder's inequality gives

`sum_j W_rgj*q_gj <= sum_j center_gj*q_gj + R_g*Q_g`.

Therefore

`U_centroid = sum_g floor((sum_j center_gj*q_gj + R_g*Q_g)/512) >= L_r`.

Payload: 128 INT32 center values, two INT32 radii, eight padding bytes =
**528 bytes/block** (16-byte aligned). No square root or floating-point bound.
It is cheaper in metadata than intervals but loose for dispersed trained rows.
No third scheme was prototyped.

Each serialized metadata file has a 96-byte header: version/magic, vocab and
padded dimensions, block size and scheme, packed-factor SHA-256, payload
SHA-256, and padding. Offline loading verifies hashes **and recomputes the
canonical conservative metadata**. Rehashing forged intervals cannot pass.
This gate is model-load/preparation work, not repeated in the timed token path.
The C routine is a trusted-metadata primitive, not an untrusted-file parser.

## Ordering, tie proof, fallback

Compute every block bound, then evaluate the block with the highest bound first
(lowest block index for tied bounds). That is a heuristic for a promising first
block, not a claim that the block contains the winner. Process the remaining
blocks in natural token order. Keep the complete `(score, token_id)` incumbent.

A block can be skipped iff `U < best_score`, or `U == best_score` and its minimum
valid token ID is greater than the incumbent ID. The second condition is required
because we evaluate blocks out of token order. Otherwise evaluate the entire
block, updating on a larger score or an equal score with smaller token ID.
If all rows tie and a later block is evaluated first, block zero must still be
evaluated. Tests force exactly this situation. No sorting/permutation array is
needed: a first-block index and arithmetic traversal suffice.

Natural worst case is a full factor scan plus all metadata and bound work.
`force_fallback` exercises explicitly scanning all remaining blocks once, without
refetching the first block; the already-paid metadata/bounds remain charged.
No heuristic switches modes based on an unproven expected savings. Invalid
metadata is rejected, and a caller can select the separately exposed baseline
with zero metadata work. The experimental path is not enabled by default in any
production code.

## The float-tie counterexample

`make_fixture('float_tie',256)` produces Q6 row scores 234845184 and 234845185.
With query scale 1, both float logits become 3669456.0. The pinned baseline
returns token **1** with `out_logits=NULL` and token **0** with float output.
Thus the comment “identical result since scale factor f > 0” is insufficient:
IEEE conversion/multiplication is monotone but not strictly monotone. This is a
baseline ABI boundary, not a skip soundness failure; no float equivalence is
claimed. N1 was informed in SCO-173 comment `25d0c481-93f5-4564-ae46-798763ef3c0d`.

## Validation scope

`validate.py` covers 16K random, identical rows, favorable clusters, extremes,
high-bound/low-value adversaries, negative floor residues, all-equal logits,
cross-block ties with a forced later block first, padded vocab ends at
1/7/8/9/31/32/33/127/128/129/255/257/16383, and block sizes 8..512.
It exhausts 625 query combinations over four active coordinates across both
rank groups, adds 200 randomized shapes/queries, and rejects corrupt metadata
and invalid numerical inputs. The same suite runs with UBSan; `asan_smoke.c`
checks exact-sized native buffers, tie ordering, tails, fallback and complete
head execution with ASan+UBSan. Every tested block bound is checked against its
full oracle maximum, and every skipped row is checked for score/tie safety.
