# Arch A / Lightning-16K student numerical contract v1

**Status:** HOST (host-computer evidence) / ANALYTIC (reasoned specification) / UNCLEAN (no clean-data claim); no independent review.
**Scope:** the Lightning-16K graph in `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json` (a JavaScript Object Notation (JSON) file; 16,384 output tokens), for the physical Nintendo 64 (N64) target; architecture Secure Hash Algorithm 256-bit (SHA-256) `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`.
**Evidence basis:** SCO-173 packed-arithmetic audit (called N1 below), SCO-176 transaction-state audit (N4), and SCO-179 output-head audit (N7), with the SCO-173 audit bundle.
**This specification makes no EMU (emulator), SIM (simulator), PHYS (physical-console), model-quality, clean-data, throughput, or deployment-parity claim.** No model code, exporter, trainer, kernel, or runtime file is changed here.

This freezes a decision-ready v1 numerical interface for the independent central processing unit (CPU) deployment interpreter and later runtime work. The defaults below are concrete. The quality-sensitive decisions listed near the end require Lead/owner acceptance before they are used to promote a checkpoint or make a parity claim.

## 1. Audit basis and graph identity

SCO-173 reports strict 32-bit floating-point (FP32) control failure and a missing complete deployment application binary interface (ABI) (`report.md:L3`, `L34-L36`, `L76`). Its unsigned Q0.15 (15-fractional-bit fixed-point) full-graph run used FP32 quantization-aware training (QAT) codes, stored 16-bit floating-point (FP16; IEEE binary16) scales, then rounded those scales to Q0.15. That path changed 3/1,110 public synthetic route assignments and 5/1,110 on the existing step-9 student (`report.md:L5`, `L17`, `L23-L30`). The first synthetic route change followed embedding dequantization perturbation into the shifted lookahead source (`report.md:L38-L40`). These counts are route observations, not quality estimates.

The draft configuration has a 512-wide residual stream, 16,384-token vocabulary, eight query heads, two key/value heads of width 64, five groups of two physical layers, two loops per group (20 effective steps), a 704-wide shared feed-forward network, ten experts with 640-wide feed-forward networks, top-1 per-layer routing from `prev_token_early`, and an untied rank-128 output head. It sets a maximum sequence length of 512, rotary base 10,000, root-mean-square normalization (RMSNorm) epsilon 1e-6, loop-shared key/value (K/V), and no attention head gate. `use_engram` is false in this JSON even though an Engram-v2 parameter block is present. The row-scale and Engram-state rules below are conditional on the Lead enabling Engram; the as-written graph does not execute it. The configuration is `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json`; its SHA-256 is recorded above. SCO-173's graph summary is at `report.md:L15`. The audit bundle is under `/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n1_packed_abi/`; its `README.md`, `contract.json`, `reproduce.py`, and `report.md` were read. The report's ten-finding table is `report.md:L59-L72`.

### Arithmetic vocabulary

- `RN32(x)` means IEEE-754 binary32 (32-bit floating point) rounded to nearest, ties to even. Every specified binary32 operation rounds before the next operation. Compilers use `-ffp-contract=off -fno-fast-math`; fused multiply-add is not part of this contract.
- `RNE(x)` means round to nearest integer, ties to even, independent of the process rounding mode. C implementations must set `FE_TONEAREST` or use an equivalent explicit routine before `lrintf`.
- A graph tensor boundary canonicalizes every numeric zero to the positive-zero bit pattern. Nonzero values are unchanged.
- Non-finite inputs to quantization, routing, or a packed linear operation fail the current token with an error. They are never clamped into a plausible result.

## 2. Normative v1 decisions

### 2.1 Packed weight scales: direct binary32 to Q0.15

**Decision.** The student artifact stores direct Q0.15 tile scales derived from the original binary32 QAT scale. The exporter must not serialize a tile scale through FP16 before making Q0.15. Codes remain those selected from the binary32 QAT scale:

```text
scale32 = RN32(max(RN32(max_abs(tile) / 7.0f), 1e-8f))
code    = clamp(RNE(RN32(weight / scale32)), -8, 7)
q15     = RNE(exact_binary64(scale32) * 32768)
```

The floor is applied after division, matching the INT4 QAT tile rule. `q15` stores a nonnegative scale as `q15 / 32768` (Q0.15 fixed point), in `[0, 32767]`. Zero is valid only when the source tile is exactly all-zero and every code is zero. Any positive scale that rounds to zero, as well as an unrepresentable, negative, or non-finite scale, rejects the export. There is no saturation or silent zeroing. At decode, the effective scale is `RN32(q15 / 32768.0f)`.

The deployment manifest records `scale_format=q15`, `scale_source=fp32_tile_scale`, `scale_conversion=RNE(scale32*32768)`, `scale_denominator=32768`, `scale_bridge=none`, logical and padded dimensions, and the hashes of both source tensors and emitted blobs. Every packed tensor records code-layout and scale-layout versions. The C kernels read the big-endian nonnegative Q0.15 value and use that integer directly; they do not reconstruct a scale through FP16.

**Reason and audit evidence.** The recorded bridge adds a rounding step and is numerically different from direct conversion: the `double-round` reproducer gives 3276 through the stored-FP16 bridge and 3277 directly with identical codes (`report.md:L72`). The bridge is also the path associated with the observed route changes; the first divergence is downstream of embedding dequantization (`report.md:L38-L40`). Direct conversion removes that extra representation step. It does not establish route or quality parity.

**Acceptance.** New fixture `scale-direct-q15` checks the `0.7` tile from `double-round`: direct export and the C decoder must agree on 3277, while the manifest must reject a bridge-labelled artifact. Then run `scale-route` and the full N1 dynamic-route fixtures using the declared direct format; record routes and deltas without a quality interpretation. The existing `double-round` remains a useful negative control.

### 2.2 Engram-v2 row scales: shared floor, finite FP16, fail closed

**Decision.** When the Lead enables Engram v2 for the artifact, its INT4 row quantization uses the trainer's pre-division floor:

```text
scale32 = RN32(max(max_abs(row), 1e-8f) / 7.0f)
code    = clamp(RNE(RN32(weight / scale32)), -8, 7)
```

For a nonzero code row, `scale32` is converted once to IEEE binary16 using round-to-nearest, ties-to-even, and stored big-endian. A valid stored scale is finite, positive, and at most 65504; positive subnormals are allowed, with the smallest stored positive value `2^-24`. If conversion produces zero or infinity, export fails. A true all-zero code row uses positive-zero scale as its explicit sentinel. No nonzero row may be silently zeroed. Decode is `RN32(code * RN32(scale16))`.

**Reason and audit evidence.** The training expression is `max(absmax,1e-8)/7`, while the exporter expression is `max(absmax/7,1e-8)`; the `1e-9` case produces a nonzero trainer scale and zero exporter result (`report.md:L66`). Positive tiny rows also exercise FP16 underflow rejection; ordinary rows show FP16 rounding drift (`report.md:L67`). Engram occurs after the first lookahead route source and did not cause the first route flip (`report.md:L57`).

**Acceptance.** `engram-floor` must produce identical binary32 floor values in trainer fixture and exporter. `engram-storage` must reject the nonzero `1e-8` and `5e-8` rows, preserve the ordinary `0.02` row's exact stored FP16 bits, and accept an all-zero row only with zero codes and positive-zero scale. Add boundary fixtures at the half-way points around zero, the smallest subnormal, and 65504.

### 2.3 Router, raw gate, and lookahead state

**Router precision and ordering.** Router weights and inputs are binary32 and are stored as big-endian IEEE-754 values. Each logit is a dot product accumulated in increasing input-coordinate order: `p=RN32(h[k]*w[k])`, then `acc=RN32(acc+p)`. There is no FMA. The top-1 route is selected from logits, not softmax values. Exact ties choose the lowest expert ID by retaining the incumbent on equality (`>` update only).

**Softmax and raw gate.** Compute a stable binary32 softmax: find the maximum logit; in increasing expert-ID order compute `e_i=RN32(exp_RN32(logit_i-max))`; sum `e_i` in that same order with `RN32` after every addition; divide each `e_i` by the sum with `RN32`. `exp_RN32(x)` denotes the correctly rounded binary32 value of mathematical `exp(x)`; the interpreter and runtime must use the same versioned implementation. The top-1 gate is the selected softmax probability as raw binary32. Do not renormalize it to one and do not replace it with a straight-through unit gate. The same stable binary32 `exp_RN32` rule is used by the Engram sigmoid and the Swish gated linear unit (SwiGLU), whose gate uses the sigmoid linear unit (SiLU).

**Lookahead.** `prev_token_early` is the sole v1 route source. For token `t>0`, use the binary32 normalized output of the global step-zero resident attention plus shared feed-forward network (FFN) pass for token `t-1`, before MoE and Engram. At document start, use the learned default route vector. Within a multi-token input block, shift by one token. Across serial calls or accepted transactions, carry the last committed source vector; rejected speculative suffixes do not advance it. Route once per physical layer per token; reuse that expert ID and raw gate in the layer's second loop. Groups and physical layers own separate route entries.

**Mixture-of-experts (MoE) accumulation.** Evaluation has no expert-capacity dropping. Compute the selected expert output, multiply each component by the raw gate in binary32, add the routed result to the shared-FFN result, then add that FFN result to the residual stream. Each multiply and add rounds separately to binary32. If a future top-k ABI is introduced, accumulate selected experts in ascending expert ID. No implementation may use atomic or unordered floating reductions as the reference.

**Reason and audit evidence.** The audit measured a low-margin route flip after the early source changed and found no top-two softmax tie in that example (`report.md:L38-L40`). It states that deployment precision, tie ordering, raw gate, lookahead default/shift, and MoE accumulation were absent; Torch's tie result is explicitly not a portable ABI (`report.md:L71`). The graph audit observed route reuse in loop one but used prefix recomputation rather than an incremental deployment state machine (`report.md:L32`).

**Acceptance.** New fixture `router-equal-logits-raw-gate` checks lowest-ID tie selection and exact raw gate bits. New fixture `router-near-margin-lookahead-shift` checks the default at position zero, one-token shift, carry across a serial-call boundary, and no carry after abort. Extend `router-tie` from a missing-ABI observation into this assertion. Replay the original `scale-route` and public fixtures with dynamic routes; forcing recorded expert IDs is not an acceptance path.

### 2.4 Shared binary32 operator rules

Unquantized graph operations use binary32 with `RN32` after each scalar operation and increasing-index reductions. The independent central processing unit (CPU) reference follows the same rules. Root-mean-square normalization (RMSNorm) uses epsilon `RN32(1e-6f)`: sum `RN32(x[i]*x[i])` in increasing `i`, divide by width 512, add epsilon, take correctly rounded binary32 square root and reciprocal, then compute `RN32(RN32(x[i]*inverse)*gamma[i])` in that order. The model has no RMSNorm bias. For grouped-query attention, map each four-query-head group to its shared key/value head. Compute each query/key dot in increasing feature order, multiply by `1/8` (the reciprocal square root of head width 64), apply causal softmax across visible positions with the stable procedure in §2.3 and increasing position order, then sum value vectors in increasing position order. Masked positions are excluded. The graph has no head-wise attention gate. The sigmoid linear unit (SiLU) is `RN32(x / RN32(1 + exp_RN32(-x)))`; sigmoid is `RN32(1 / RN32(1 + exp_RN32(-x)))`. Rotary position embedding (RoPE) uses base 10,000 and absolute document positions. For each head, split the 64 features into two 32-feature halves, pair feature `i` with `i+32`, compute `frequency_i=RN32(1/pow_RN32(10000.0f,RN32(2*i/64)))` and `angle=RN32(position*frequency_i)`, then use correctly rounded binary32 sine/cosine of that angle; each multiply and add rounds separately. `pow_RN32` is part of the versioned scalar math module. Softmax uses the stable procedure in §2.3. Every operator output applies positive-zero canonicalization.

The binary32 CPU reference must preserve the same output-major/input-minor reduction order as the packed matrix. A library general matrix-matrix multiplication (GEMM) may be used only after it passes the exact fixture for that shape and reduction order. This contract makes host arithmetic deterministic; it does not make the existing training backend bit-identical. The current strict FP32 control first diverged at an expert batch matrix multiply because its effective weight strides changed accumulation (`report.md:L34`, `L64`).

**Acceptance.** Add fixture `resident-operator-bits` for RMSNorm, RoPE at positions 0, 255, 256, and 520, causal attention, and SwiGLU. Extend `bmm-layout` with fixture `linear-order-f32` to compare the independent scalar order, portable C order, and a backend GEMM across singleton and multi-token cases. Require exact bits for scalar C versus interpreter and report any training-backend divergence. Include zero-sign checks from `signed-zero` at every tensor boundary.

### 2.5 Activation quantization and packed linear arithmetic

**Activation quantization.** The C programming-language arithmetic sequence is normative:

```text
amax = max(1e-8f, abs(x[0]), ..., abs(x[logical_cols-1]))
scale = RN32(amax / 8191.0f)
inverse = RN32(1.0f / scale)
for each logical x[i]:
    product = RN32(x[i] * inverse)
    q[i] = clamp(RNE(product), -8191, 8191)
pad q[i] = 0 up to padded_cols
```

Reject NaN and infinity before finding `amax`. Do not compute `RNE(x/scale)`, do not calculate the reciprocal in higher precision, and do not use the old `x/scale` ablation. The recorded portable C sequence is `scale=amax/8191`, `inverse=1/scale`, then rounded multiplication (`contract.json`; `report.md:L69`, `L74`). The returned activation scale is the binary32 `scale` above.

**Signed 4-bit integer (INT4) / Q0.15 matrix-vector operation.** Decode each signed code as `nibble-8`. For each output row and each 64-column group, accumulate the signed code × signed activation dot in int32. Compute `product=int64(dot)*q15`; add the mathematical floor `floor(product/512)` to an int64 output accumulator, one group at a time. This integer result is in Q6 units: its represented real value is the integer divided by 64. Check the final int64 accumulator fits signed int32 before narrowing; return an error on failure. The float epilogue is `factor=RN32(activation_scale/64.0f)`, then `output=RN32(RN32(q6_acc)*factor)`. This is the existing C kernel's tested Q6 (integer value scaled by 64)/binary32 path (`report.md:L17`, `L74`).

**Acceptance.** `activation-reciprocal` must return the C result 4948 for its fixture, not the division result 4949. Run the existing activation Q6 primitive fixtures for 64, 128, 512, 640, 704, and 80 logical columns; compare exact q codes, group sums, Q6 values, and binary32 epilogue bits against an independent scalar oracle.

### 2.6 Rank-128 / 16K head: integer score selects the token

**Decision.** The 512→128 `head_a` output is materialized in binary32 and requantized using §2.5. The 128→16384 `head_b` produces signed Q6 integer scores. The emitted token ID is the lowest vocabulary ID with the greatest integer Q6 score. A materialized binary32 logit is diagnostic output only and never selects the token. If a caller requests float logits, use the §2.5 epilogue for every row while retaining the integer winner.

The head uses int64 group and total accumulators. Check every final total against signed int32 bounds before casting. Overflow returns an explicit error and no token ID; it never wraps, saturates, or continues to argmax. Equal integer scores select the lower ID by a strict-greater update.

**Reason and audit evidence.** `head-overflow` shows the GEMV rejecting an extreme 704-column result while the head narrows and returns token 0; SCO-173 calls for the same checked bound before narrowing (`report.md:L70`). The existing rank-head tie fixture selects the first row in both currently tested modes (`report.md:L74`). N7 adds a decisive adjacent-score example: Q6 scores 234845184 and 234845185 both become float 3669456.0; integer selection picks ID 1 and float selection picks ID 0 (SCO-179 report, “Numerical contract and source findings”).

**Acceptance.** Extend `rank-head-tie` to cover equal integer scores across tile and vocabulary-block boundaries. New fixture `rank-head-int-float-collision` must select ID 1 from the adjacent-score witness even though materialized logits tie. `head-overflow` must return the explicit overflow status before narrowing. Require bit-exact agreement for both head stages and the final integer winner.

### 2.7 Layout, final-group padding, expert accumulation, and zero sign

**Packed tile layout.** A tile covers 8 output rows × 64 input columns. Signed INT4 code `c` is encoded as nibble `c+8`; nibble order, 16-bit big-endian code words, and scale order follow the audited exporter: input-column group outermost, then 8-row tile. Each Q0.15 scale is a big-endian nonnegative two-byte value in the same group-major order.

**Short final group.** Descriptor fields distinguish `logical_cols` from `storage_cols`. `storage_cols=ceil(logical_cols/64)*64`; padded weights encode numeric zero and padded activations are zero. The kernel receives `storage_cols` for tile strides and excludes the pad from activation `amax`. For a zero tile, padded code positions decode as zero and the Q0.15 scale sentinel is zero. Compact-tail storage is not part of v1.

**Expert layout.** The logical QAT view is `(expert,input,output)`, while the effective physical view used for accumulation is contiguous `(expert,output,input)`. Serialize `w_gate_up` as `[expert][output][input]`, where output enumerates gate rows then up rows; serialize `w_down` as `[expert][output][input]`. The input/reduction dimension is contiguous and accumulated in ascending input index. Do not make `[expert][input][output]` contiguous as the CPU reference; that layout caused the singleton bmm mismatch.

**Signed zero.** Canonicalize all output zeros to positive zero at every graph operator boundary, before state capture, and before hashing/manifest output. This covers the FP32 control, dequantized weights, gates, logits, and state vectors.

**Reason and audit evidence.** `short-group` reads code 0 instead of 7 at `(row=8,col=64)` when the C accessor receives logical rather than padded width (`report.md:L68`). `bmm-layout` proves equal weight bits can yield different outputs when QAT and packed CPU strides select different accumulation (`report.md:L34`, `L64`). Signed-zero cyclic redundancy check (CRC) values differ although the numbers compare equal (`report.md:L36`, `L65`).

**Acceptance.** `short-group` must pass with logical width 80 and storage width 128, including `(8,64)=7`; reject descriptor/storage mismatches. `bmm-layout` and `linear-order-f32` check `[E,O,K]` bytes and exact reduction. `signed-zero` checks the same zero tensor hashes identically after the specified boundary canonicalization.

### 2.8 Per-token state, transaction, and rollover ABI

The logical state follows SCO-176 N4's application binary interface (ABI) document (`ABI.md`) and state-ownership table. The independent CPU oracle stores its floating state as binary32. State fields are:

| Field | v1 meaning |
|---|---|
| `document_epoch` and `absolute_position` | Document epoch plus monotonically increasing position within the document. Rollover never rebases position. A new document increments epoch and resets position. |
| K/V ring | Post-RoPE K and unrotated V, binary32, owned separately by group and physical layer when loop sharing is enabled. Loop zero writes; later loops reuse those K/V values. Slot is `absolute_position mod 256`. |
| Attention window | The current token and at most 255 predecessors. Eviction preserves already contextualized K/V. The N4 RoPE extension at positions beyond its 512-entry cache is indexed by absolute position. |
| Lookahead carry | Last committed normalized step-zero resident attention + shared-FFN output, before MoE/Engram. Position zero uses the learned default vector. |
| Per-layer route | Expert ID and raw top-one binary32 probability for each of ten physical blocks. Route is created once per token and reused on that block's second loop. |
| Engram history (conditional) | Present only if the Lead enables Engram v2. Then store two prior token IDs, using `vocab_size` as the missing-history sentinel. Maintain order-2/order-3 hash results for four heads each; rows use the prime-adjusted counts 1,179,649 and 1,966,123. History advances by accepted token order and is independent of K/V eviction. |
| Expert cache metadata | Immutable canonical CPU weights plus synchronous two-slot least-recently-used (LRU) ownership tags per physical block. Replay in token/step order; speculative suffix tags are discarded on rollback. This is logical state, not DMA/cache-coherency evidence. |
| Output capture | Last final-normalized hidden vector and last logits are diagnostic state. The early carry above, rather than final hidden, drives this graph's route source. |

At document boundary, increment epoch and clear rings, early carry, route-valid flags, Engram history when enabled, and cache tags. EOS stops at the first accepted EOS or repair EOS; further input requires reset. For speculative blocks, `begin` leaves committed state untouched; `accept_prefix` restores the original state plus accepted deltas; `repair` computes the first rejected target token on that restored prefix; `commit` publishes the new state atomically; `abort` discards all speculative effects. A rollback retains overwritten ring values until resolution. N4's full-snapshot implementation is not a storage recommendation: it used 17,596,520 extra bytes at actual trunk/head dimensions and was rejected against its strict budget (SCO-176 report, “HOST payload and ANALYTIC memory decision”).

**Reason and audit evidence.** SCO-173 checked loop-zero K/V reuse, route/gate reuse, and Engram history hashes, but used prefix recomputation and says it did not validate an incremental deployment state machine (`report.md:L32`). It also calls the selected graph's full cache/state ABI missing (`report.md:L76`). N4 supplies the logical rollover and transaction rules; its report says the full-snapshot policy is rejected and that it does not supply a packed Q6/integer-8 K/V state representation.

**Acceptance.** Reuse the N4 618-case transaction suite and five state falsifiers as the state-behavior oracle. Add packed-interpreter serial fixtures at prefix lengths 255, 256, 257, 264, and 520; compare every state field and the next-token score exactly. Include speculative candidate-block sizes M=1/2/4/8 (M is the number of candidate tokens) for accept, reject, repair, abort, end-of-sequence (EOS), reset, and rollback after ring overwrite. If the Lead enables Engram, require its two-token sentinel/hash fixtures; always require the lookahead carry fixture above.

## 3. Required implementation changes

These are assigned by role. The only file changed by this task is this specification.

| File or artifact | Owner role | Required change | SCO-173 finding closed |
|---|---|---|---|
| `experiments/t64_quality/export_tile_bits_v1.py` | exporter | Make direct FP32-scale→Q0.15 the only Arch-A export path; include logical/padded width in descriptors; fail closed on scale range and zero-code violations. Keep old bridge as diagnostic only. | 1 low-margin route reversal (reduce the extra bridge rounding; route outcome still needs measurement), 6 short final group, 10 direct vs bridged Q15 |
| Per-export `weight_manifest.json` schema | exporter | Record scale source/rounding/denominator, endianness, logical and padded dimensions, code/scale layout versions, tensor identity and blob hashes. Reject mislabeled bridge artifacts. | 1, 6, 10 |
| `experiments/t64_quality/engram_v2.py` | trainer | Match the pre-division row floor in forward QAT and define zero-row behavior. | 4 Engram tiny floor, 5 Engram range/storage |
| `experiments/t64_quality/export_tile_bits_v1.py` Engram-row path | exporter | Share §2.2 floor; preserve positive FP16 subnormals; reject nonzero-row underflow/overflow and canonicalize all-zero rows. | 4, 5 |
| `experiments/t64_quality/moe_lookahead.py` | trainer | Bind default/shift and `prev_token_early` source semantics to the ten per-layer routes. | 9 router/gate runtime semantics |
| `experiments/t64_quality/t64cs_hybrid.py` | trainer | Train/reference with the declared logit/tie/raw-gate/softmax and accumulation order; serialize router tensors as big-endian FP32. Preserve output-major expert accumulation view. | 2 FP32 singleton exactness, 9 router/gate runtime semantics |
| `benchmarks/n64/kernels/norm_quant.c` and `t64_kernels.h` | kernels | Enforce the specified multiply-then-RNE activation sequence, logical/padded dimensions, zero policy, and quantization error return. | 6 short final group, 7 activation reciprocal |
| `benchmarks/n64/kernels/gemv_i4.c` and `t64_kernels.h` | kernels | Accept the versioned Q0.15 descriptor; retain per-group mathematical floor and int64 accumulation; check before int32 narrowing. | 6 short final group, 8 head overflow |
| `benchmarks/n64/kernels/head_argmax.c` | kernels | Check Q6 int32 range before narrowing; use integer-score argmax in both fused and materialized-logit modes; preserve lowest-ID ties. | 8 head overflow; rank-head integer/float tie ABI from N7 |
| `benchmarks/n64/kernels/` (new `student_v1_loader.c`, `student_v1_state.c`, `student_v1_graph.c`) | runtime | Build the independent manifest reader, graph interpreter, route state, Engram state, ring, and transaction API described in §4. Do not import the training graph. | 1, 4-10 plus the complete-ABI gap |
| New binary32 scalar math module under `benchmarks/n64/kernels/` | kernels | Supply the versioned correctly-rounded exp/sqrt/division path and fixed operation ordering used by routers, gates, and other binary32 operators. | 2, 3, 9 |

The old `export_engram_v2.py` is a legacy signed 8-bit integer (INT8), 66-byte-row format. It is not the Arch-A INT4/34-byte-row consumer and must not be silently substituted (`report.md:L76`).

## 4. Independent CPU deployment interpreter plan

Five bounded implementation runs, all HOST. One run produces one reviewable checkpoint; none authorizes GPU or console work.

| Run | Modules and milestone | Existing C kernels | Gate |
|---|---|---|---|
| 1 | `manifest_reader`: validate artifact version, hashes, dimensions, code tiles, Q0.15 scales, FP16 Engram rows, endian markers, padding, and unquantized FP32 tensors. Keep parser independent of PyTorch and training imports. | `t64_mat_get_code` and scale reader from `gemv_i4.c` as byte readers only. | Malformed hashes, shape mismatch, bridge-labelled scales, non-finite scales, and nonzero zero-scale rows all fail closed. `scale-direct-q15`, `engram-storage`, `short-group`. |
| 2 | `numeric_primitives`: activation quantizer, Q6 tile GEMV, binary32 epilogue, deterministic router math, head stages and error propagation. | Reuse `norm_quant.c`, `gemv_i4.c`, `head_argmax.c`; first fix the head overflow and float-argmax behavior. Add scalar oracle code separately from the kernels. | **First parity gate:** every primitive output matches the independent scalar oracle bit-for-bit over existing and adversarial fixtures, including negative floors, RNE boundaries, activation reciprocal, Q6 overflow, equal integer ties, float-collapsed adjacent scores, and the direct-scale witness. No training code supplies expected outputs. |
| 3 | `resident_graph`: embeddings, RMSNorm, query/key/value (Q/K/V) projections and attention, shared FFN, expert projections, route and raw gate. Run first on one token and then the 20 effective steps. Freeze per-operator tensor hashes. | Reuse `t64_rmsnorm` in `norm_quant.c` where its fixed epsilon/order matches; reuse `gemv_i4.c` for packed projections. `attn_gqa.c` is a candidate only after a separate 256-window/FP32-state conformance wrapper; its current INT8/128-context behavior is not normative. | `router-equal-logits-raw-gate`, `router-near-margin-lookahead-shift`, `linear-order-f32`, `scale-route`; exact route IDs and raw gate bits. |
| 4 | `engram_and_state`: independent integer hash, row lookup, injection, per-layer route reuse, K/V rings, absolute-position rollover, document reset, begin/accept/repair/commit/abort. Use bounded overlays or a complete undo journal; do not use the rejected full-snapshot policy. | Implement a new hash/state module. Existing `kv_store.c` is not reused unchanged because it stores INT8 K/V and has a different context contract. | The N4 618-case transaction suite, its five falsifiers, and the v1 packed boundary cases pass with exact state bytes and next-token results. |
| 5 | `whole_graph_runner`: load an authorized public/synthetic deployment artifact, run all groups/loops and rank-128 head, emit per-stage hashes, routes, gates, state, error codes, and an immutable manifest of the run. | Reuse the qualified primitives only; no host timing is projected to N64. | Full graph agrees with independently generated v1 expected bytes and the declared dynamic-route fixtures. Compare with SCO-173 as a diagnostic delta report; do not require equality to its failed FP32 control or label the delta as quality. |

The interpreter must not instantiate `T64CSHybrid`, import `moe_lookahead.py`/`engram_v2.py`, call PyTorch forward, or use the exporter as its decoder. It consumes serialized weights and manifests only. Expected values for the first gate come from a separately written scalar C oracle and fixed literal binary fixtures. Later graph fixtures are frozen byte outputs produced by that independent oracle, not callbacks into the trainer. A separate trainer run may export comparison tensors, but its code and outputs are diagnostic evidence and never the interpreter's implementation or oracle.

## 5. Decisions reserved for the Lead or owner

1. **Confirm Engram activation in the target graph.** The JSON sets `use_engram=false` despite containing Engram-v2 dimensions; the Lead decides whether the deployed graph enables it. The row-scale and Engram-state rules are conditional until then.
2. **Accept the direct-Q0.15 model choice.** It avoids an extra scale rounding. SCO-173 did not run a complete direct-Q15 graph. The Lead must decide whether its future route/output changes are acceptable; no one may infer quality loss or safety from the 3/1,110 and 5/1,110 bridge observations.
3. **Accept integer-head token selection.** The v1 default is integer Q6 with lowest-ID ties. N7 proves that a float-collapsed near-tie can select a different token. The Lead/owner owns that visible output policy choice.
4. **Resolve the 256-versus-512 context intent.** N4's ring exposes 256 positions, while the Arch-A JSON says `max_seq_len=512`. This spec follows N4's current-token-plus-255-predecessor window and absolute-position rollover. The Lead must confirm whether 512 means RoPE support only or a 512-token attention window; if 512 visible tokens are intended, revise the state contract before implementation.
5. **Choose the deployed K/V representation.** N4 establishes a binary32 CPU state oracle. It does not establish a packed N64 K/V representation or its rounding. A compressed target representation needs an owner-approved state quantizer, memory/lifetime proof, and new parity fixtures. N4 rejected full snapshots as an N64 storage policy.
6. **Choose checkpoint/trainer migration.** The row-floor, softmax, operation-order, and head rules can change trained outputs or routing. The Lead decides whether to update the trainer and retrain/re-export the student, or to retain a compatibility version. No change to training recipe or data is authorized here.

Until those decisions are recorded, the rules above are the implementation target for a standalone HOST interpreter. They do not authorize training, deployment, a physical run, or a claim of parity with the existing checkpoint.

## 6. Evidence and Wiki handoff

Plain-language summary for the Wiki Maintainer: SCO-173 found that converting weight scales through half-precision numbers can change which expert a low-margin token uses, and several runtime rules were missing. This v1 document sets one direct scale format, an Engram row-scale rule if Engram is enabled, precise router and rounding rules, integer output-token ties, padded tile layout, and the state behavior already checked by N4. The Arch-A JSON disables Engram despite carrying its parameter block, so the Lead must confirm activation. Direct-scale route behavior, the integer-versus-float output choice, 256-versus-512 context, and N64 cache encoding still need Lead/owner decisions. The audit and this document are CPU/specification evidence only; neither proves model quality or console execution.

Evidence pointers: [SCO-173 audit report](/SCO/issues/SCO-173#document-report), `/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n1_packed_abi/{README.md,contract.json,reproduce.py,report.md}`, [SCO-176 N4 state report](/SCO/issues/SCO-176#document-report), [SCO-179 N7 head report](/SCO/issues/SCO-179#document-report). Keep all four results labelled HOST / ANALYTIC / UNCLEAN; no EMU, SIM, or PHYS results were generated for this task.
