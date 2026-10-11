# BitNet b1.58, extreme 2-bit quantization, and ternary GEMV on N64 RSP

**Date:** 2026-10-10
**Portfolio lane:** M — Models & Quality (with an H-lane implementation hypothesis)
**Status:** Literature-backed design note; RSP kernel, throughput, and quality **not measured or validated**.
**Target:** MIPS RSP: eight signed 16-bit SIMD lanes, 32 vector registers, 4 KiB DMEM and 4 KiB IMEM, streamed weights via SummerCart64/PI → RDRAM → SP DMA.
**Scope:** Decode-oriented matrix-vector multiplication (GEMV), not general training on the console.

## Executive assessment

1. BitNet b1.58 is **ternary-weight, INT8-activation, quantization-aware pretraining**, not a general-purpose conversion of an FP16 checkpoint. Its ternary dot product replaces each scalar multiplication by an add, subtract, or no-op [1, 2].
2. For **independently decodable one-byte blocks**, base-3 coding gives five weights per byte: 3^5 = 243 <= 256, or **8/5 = 1.600 physical bits/weight**, excluding scale, padding, and alignment. “1.58 bits” means log2(3) ≈ 1.58496 information-theoretic bits/weight, **not** exactly 1.58 stored bits in this encoding.
3. An RSP kernel can synthesize a ternary multiply with vector compares, VMRG selection, VADD, and VSUB, but **VMRG is not an arbitrary bitmask instruction**: it reads the preceding compare's VCC flags. The time spent decoding base-3, installing vector lanes, moving activations, and managing SP DMA is **not eliminated** by multiplier-free arithmetic.
4. RSP VADD/VSUB **saturate signed 16-bit lanes**, so long dot products require bounded partial sums and an explicitly tested wider accumulation/scaling path. With symmetric INT8 activations in [-127,127], at most 258 contributions per lane are safe under a worst-case bound (258 × 127 = 32766); choose **K_tile = 128** initially for headroom and conservative implementation [7].
5. QuIP# and AQLM are **post-training weight-only quantizers** at approximately 2–4 bits/weight, and may preserve already-trained model quality better than naive INT2. Their runtime transforms/codebooks are materially more complicated than BitNet's add/subtract/skip; “2-bit” does **not** imply multiplication-free ternary inference [3, 4].

## 1. Paper taxonomy and applicability

| Scheme | How precision is achieved | Decoding work | Primary RSP tradeoff |
| --- | --- | --- | --- |
| BitNet b1.58 [1, 2] | Train BitLinear with {-1,0,+1} weights, typically 8-bit activations | Ternary decode, masked add/subtract; optional scale at chunk/row boundary | Low weight bytes, simple underlying arithmetic, substantial unpack/predicate cost |
| Uniform signed INT2 (control) | Quantize conventional weights to four fixed levels | Bit unpack then shifts/adds or multiply-accumulate | Predictable packing, quality loss without suitable training |
| QuIP# [3] | PTQ; randomized Hadamard incoherence, Hessian-aware BlockLDLQ, E8 lattice vector codebook, fine-tuning | Hadamard transforms at boundaries, vector-codebook decode and dot products | Strong PTQ accuracy candidate, but more complicated tiny-DMEM schedule |
| AQLM [4] | PTQ; learned sums of multiple codebook vectors, activation-aware fitting and joint block optimization | Multiple codebook fetches and accumulation of decoded coefficients | Quality control for ~2 b/w, but codebook access and coefficients cost compute/memory |

Neither QuIP# nor AQLM should be relabeled “BitNet QAT.” Both principally compress an existing full-precision model; BitNet b1.58 changes the **training constraint** so the network learns the ternary representation. Compare them at **matched model, context, quality evaluation, packed bytes, and physical RSP wall time**, not claimed nominal bits alone.

## 2. Packed ternary representation (five trits per byte)

Map a ternary weight w ∈ {-1,0,+1} to digit d = w + 1 ∈ {0,1,2}. Use **least-significant trit first**:

    packed = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4

All 243 valid patterns map injectively to byte values 0..242; **243..255 are invalid** and must be rejected by a reference decoder or explicitly handled by an optimized kernel. Example: weights [-1,0,+1,0,-1] become digits [0,1,2,1,0] and byte 48. All +1 is byte 242; all -1 is byte 0.

**Reference packing and decoding pseudocode** (ordinary host-side integer operations):

~~~python
WEIGHT_TO_TRIT = {-1: 0, 0: 1, +1: 2}

def pack5(weights):  # exactly five signed ternary elements
    assert len(weights) == 5
    byte, power = 0, 1
    for w in weights:
        byte += WEIGHT_TO_TRIT[w] * power
        power *= 3
    assert 0 <= byte < 243
    return byte

def unpack5(byte):
    assert 0 <= byte < 243  # do not silently decode spare values
    out = []
    for _ in range(5):
        digit = byte % 3
        byte //= 3
        out.append(digit - 1)
    assert byte == 0
    return out

def pack_row(row):
    original_k = len(row)
    # Padding is zero weight => digit 1. Store original_k externally.
    row = list(row) + [0] * ((-original_k) % 5)
    return bytes(pack5(row[i:i+5]) for i in range(0, len(row), 5))
~~~

For a matrix of M rows and K columns, row-major storage is **M × ceil(K/5) bytes**, plus any scales, row padding, and block headers. For non-multiple-of-five K, padding per row is up to four ternary elements. **Never confuse byte packing with RSP register layout.** The RSP executes eight **16-bit** lanes and has no native five-trit instruction.

**Density limits:**

- The entropy floor for a uniformly distributed ternary symbol is log2(3) = 1.5849625 b/w; a non-uniform symbol distribution has lower entropy but might demand a less convenient variable-rate representation.
- Five trits per byte use 1.600 b/w. The extra 13 byte values are unused; larger cross-byte radix blocks can approach the entropy bound but greatly increase decode complexity.
- An ordinary bit-aligned representation with two bits per weight uses 2.000 b/w: **25% more bytes than 5-trit coding** at the same weight count (1.25× byte traffic). Its simpler decoding could nevertheless make it faster on RSP.
- Packed weights are not automatically the full model size. Count scale metadata, unquantized norm weights, embeddings/output head, activation/KV buffers, and alignment.

### RSP-friendly interleaving hypothesis

For **eight output rows in parallel**, put one base-3 byte per output row encoding **five successive input columns**. An 8-byte record represents an 8-output × 5-input microtile (40 ternary weights, 1.6 b/w), and each of the five input activations can be broadcast to the eight output lanes. This aligns the GEMV *mathematics* to eight RSP output lanes, but the eight base-3 bytes still have to become five eight-lane ternary vectors.

Consider at least these decoders:

1. **Host/CPU pre-expanded**: preserve packed PI reads but spend CPU cycles, RDRAM traffic and SP-DMA bytes to create signed/flag-compatible RSP weights. Measure overlap and CPU contention.
2. **RSP scalar table decode**: a 243-entry table stores five 2-bit ternary digits in a 16-bit value (~486 bytes of DMEM); eight packed bytes are decoded into 8 × 5 lane entries with shifts/masks and MTC2 or comparable moves. No scalar division is required after lookup, but register moves and DMEM use may dominate.
3. **Simple two-bit packed weights**: accept 25% more PI payload, use shifts/masks for easier unpacking. This is the necessary speed baseline.

An even simpler initial correctness kernel may use **K-in-lanes** (one output row, eight input columns processed together), at the cost of a horizontal reduction. Compare this against **outputs-in-lanes** (eight output rows) rather than assuming either wins.

## 3. Multiplication-free GEMV on the RSP

For output row o and input k:

    y[o] = Σ_k wq[o,k] * xq[k]
         = Σ_{wq[o,k]=+1} xq[k] - Σ_{wq[o,k]=-1} xq[k]

The following is **algorithm-level RSP-style pseudocode**, not tested assembler or an assertion about exact instruction scheduling. Use eight lanes as **eight output rows**, and let xq[k] be broadcast into all eight signed 16-bit lanes:

~~~text
# Inputs: qx[k] in [-127,+127], ternary w8[k] in {-1,0,+1} per lane.
# Constants: v_zero = 0 in eight lanes, v_one = +1 in eight lanes.
# v_acc contains eight independent int16 partial sums, reset at K_tile boundary.

v_acc = v_zero
for k in K_tile:
    v_w = DECODE_TERNARY_8_LANES(packed_weight_stream, k)  # significant cost
    v_x = BROADCAST_SIGN_EXTEND_INT8(qx[k])                # 8 x signed int16

    # Negative lanes: VLT populates VCC (one predicate bit per lane).
    VLT  v_tmp, v_w, v_zero          # predicate w < 0
    VMRG v_neg, v_x, v_zero          # VCC=true => take v_x, else zero

    # Positive lanes: VGE populates a NEW VCC; do not insert another compare
    # between this compare and its VMRG. w >= +1 exactly means positive.
    VGE  v_tmp, v_w, v_one           # predicate w >= +1
    VMRG v_pos, v_x, v_zero

    VADD v_acc, v_acc, v_pos         # 16-bit SIGNED SATURATING add
    VSUB v_acc, v_acc, v_neg         # 16-bit SIGNED SATURATING subtract

# Per tile: spill signed16 results, widen/add safely on CPU or use a
# proven wide RSP method. Apply scale once for each tile, not per weight.
~~~

**Instruction-level pitfalls [7]:**

- VMRG takes the **VS** lane when low VCC is true, otherwise **VT**; it is not a general-purpose 16-bit mask, and it does not itself produce predicates. VLT/VGE must establish VCC first.
- VADD and VSUB **clamp/saturate to signed 16 bits** and use VCO carry/borrow in (then clear it). Comparisons generally reset VCO; verify exact control-register behavior in the assembled sequence and avoid unintended VADDC/VSUBC carry propagation.
- VMRG writes an RSP accumulator low slice as well as the destination vector. Do not assume an unrelated multiword MAC accumulator remains intact after predicate/merge operations.
- Signed activations should be **[-127,+127]**, not accidentally -128, for the conservative partial-sum bound. At K_tile = 128, |partial_sum| <= 16256; at 256, <= 32512. Combine multiple tiles **outside** saturating int16 until a tested 32-bit accumulation method exists.
- The per-k loop above spends at least two comparisons, two merges, two saturating vector arithmetic operations, plus decode and activation broadcast. There is **no physical-cycle claim** here. Schedule hazards, vector/scalar dual issue, DMEM staging and SP-DMA queues are benchmark questions.
- Do not substitute VAND with a bitmask unless masks and 16-bit sign extension are proven correct. A select must zero inactive lanes, not merely clear one or two bits.

**Reference fixed-point accumulation:**

~~~python
def ternary_gemv_reference(packed_rows, x_int8, K, gamma_by_tile, K_tile=128):
    # Pseudocode: produce exact integer partials, then quantized-scale epilogue.
    M = len(packed_rows)
    y = [0.0] * M
    for row in range(M):
        w = unpack_row_exactly_K(packed_rows[row], K)
        for k0 in range(0, K, K_tile):
            k1 = min(K, k0 + K_tile)
            raw = sum(w[k] * int(x_int8[k]) for k in range(k0, k1))
            assert abs(raw) <= 127 * (k1 - k0)
            # s_x is the dequantization step for x_int8 (scalar per token,
            # or indexed by k0 if an explicitly different tile scheme).
            y[row] += raw * gamma_by_tile[row, k0 // K_tile]
    return y  # multiply by activation step s_x outside, then add bias if any
~~~

For a practical integer-only path, gamma and s_x can be approximated by fixed-point multipliers/shifts at the **tile** boundary. Record their rounding, saturation, and accumulation order as a separate numerical contract. If scales vary by tile, never concatenate raw dot products then apply a single global weight scale.

## 4. BitNet training and QAT

### Paper-level quantizers [1, 2]

**Weights (absmean, rather than absmax):** for the weight matrix W, let gamma = mean(abs(W)). Define:

    q_w = clip(round(W / (gamma + eps)), -1, +1)

BitNet b1.58 maintains full-precision master training parameters, quantizes in the forward path, and uses a **straight-through estimator (STE)** for round/quantization in backward propagation. Deployment packs integer ternary codes, plus whatever dequantization scale the trained numerical contract requires. The canonical paper expresses gamma at the weight-matrix level; **independently scaled 8-row or K-tile weights are a proposed Tensor64 modification**, not a claim that the 2024 paper used those tiles.

**Activations (absmax):** for each token input vector x, let a = max(abs(x)) and qmax = 127. A straightforward symmetric signed-INT8 realization is:

    q_x = clip(round(x * 127 / (a + eps)), -127, +127)
    s_x = a / 127
    x ≈ s_x * q_x

BitNet describes activation quantization separately from weight absmean; details surrounding nonlinear operations differ between original BitNet and b1.58. The 8-bit activation format is not included in the “1.58-bit weight” footprint.

**One possible explicit fake-quant QAT pseudocode** (model-design sketch; validate against the particular BitLinear implementation, normalization, and scale convention used in training):

~~~python
def ste_replace(master, rounded_reconstructed):
    # Forward: rounded_reconstructed. Backward: d(output)/d(master) ~= 1.
    return master + (rounded_reconstructed - master).detach()

def bitlinear_qat_forward(W_master, x, eps=1e-8):
    # For exact 2024-paper quantizer, gamma is measured on full W here.
    gamma = W_master.abs().mean().clamp_min(eps)  # absmean
    qw_int = (W_master / gamma).round().clamp(-1, 1)
    W_fake = ste_replace(W_master, gamma * qw_int)

    a = x.abs().amax(dim=-1, keepdim=True).clamp_min(eps)  # absmax
    qx_int = (x * (127.0 / a)).round().clamp(-127, 127)
    x_fake = ste_replace(x, (a / 127.0) * qx_int)

    return linear(x_fake, W_fake)  # adapt normalization/bias to trained model
~~~

The STE above deliberately passes a unit surrogate gradient through quantization; true derivatives of round and clipping differ. Do not treat it as an exact reimplementation of a particular authors' backward code, especially for scale gradients, clamping derivatives, or normalization. Other valid STE choices mask clipped gradients or let gamma receive gradients.

**QAT checklist:** train a model with BitLinear quantization in the forward pass; retain master FP weights and optimizer states off-console; train/evaluate with the exact expected activation scaling and any layer normalization; freeze and export integer ternary codes; measure quality at equivalent token budgets; pack and round-trip verify; test the **actual integer/fixed-point inference graph**, not just fake-quant FP training loss.

### Per-tile scales and absmax: important distinction

1. **Canonical weight absmean:** gamma_W = mean(abs(W)) (per matrix in the cited b1.58 description). Moving to per-tile absmean, gamma_{rowtile,Ktile}, offers smaller numeric ranges but increases scale metadata and alters training/inference. QAT must simulate that exact tiling.
2. **Canonical activation absmax:** a_x = max(abs(x)) per token/vector. Moving to per-**K-tile activation absmax** means each tile has its own s_x and separate scaled contribution. It is feasible but **not the 2024 default** and must be compared in QAT.
3. **Weight absmax is not BitNet's default:** using max(abs(W_tile)) as the ternary weight quantizer changes thresholds and often makes many weights zero. Do **not** conflate it with activation absmax. Test it only as an explicit ablation.
4. Example overhead: one 16-bit gamma for an 8-output × 128-input weight tile is 2 bytes for 1024 weights = **0.015625 bits/weight**; padding/alignment, activation scales, and output rounding add more. End-to-end block format and quantization error matter more than this idealized overhead alone.

## 5. QuIP# and AQLM at approximately 2 bits

**QuIP# [3]:** applies randomized Hadamard transforms to make a weight representation more incoherent, uses a Hessian-informed BlockLDLQ quantization pass and structured E8 lattice vector codebooks (not scalar ternary symbols), followed by fidelity-restoring fine-tuning. Its linear-layer inference includes an **input Hadamard transform**, codebook-based decompression/multiplication, and an **output Hadamard transform**. At 2 b/w, an eight-dimensional code vector conceptually carries a 16-bit code; the actual structured codebook representation/metadata matters. On the RSP, measure transform arithmetic, codebook footprint, cache locality, DMEM reuse, and output reconstruction. No assumption of VADD/VSUB-only dot products is justified.

**AQLM [4]:** approximates a group of g weights as a **sum of entries from several learned codebooks**:

    w_group ≈ C_1[index_1] + C_2[index_2] + ... + C_m[index_m]

With m codebooks and b-bit indices, nominal index payload is m*b/g bits/weight, **plus the shared codebook and scale overhead** (e.g., m=2, b=8, g=8 gives 2 b/w before overhead). It optimizes code assignments using activation-aware fitting and jointly adjusts codebooks across transformer blocks. Inference needs codebook gather/reconstruction, then vector dot products with generally **nonternary** entries. Codebook coefficients could be adapted to fixed point, but there is no generic sign-merge-only replacement. Group/codebook layout must be chosen against 4 KiB RSP DMEM.

**Research decision:** AQLM and QuIP# belong in a **quality-vs-bytes PTQ baseline** and may be worthwhile for parts of an architecture that cannot feasibly be trained ternary. Native BitNet belongs in a **training-aware architecture candidate** with its own kernels. Comparing paper accuracy across different pretrained models does not determine N64 suitability.

## 6. Tensor64 experiment plan and acceptance gates

1. **Host correctness baseline:** exhaustive 243-code encode/decode round trips; invalid 243..255 detection; short-row padding; signed zero/nonzero and all-negative examples. Verify packed GEMV against a simple Python int32/int64 oracle over random rows, K=1,5,8,40,128,256,512, and extrema.
2. **RSP arithmetic-only control:** feed already-unpacked ternary eight-lane vectors into the VLT/VMRG/VGE/VADD/VSUB loop, measure CP0-observed submit-to-drain timing (not intrinsic RSP cycle counts) with careful synchronization, include saturation canaries and VCC/VCO reset probes.
3. **Decoder isolation:** compare five-trit table decode, 2-bit signed unpack, and host-predecode for equal tensors at the same eight-output tile. Report decode instructions, DMEM and IMEM footprint, SP-DMA bytes, and per-command overhead.
4. **Composed physical path:** PI → RDRAM → SP DMA → RSP GEMV → partial-sum scale/output. Test contention, overlap and queue stalls on real SummerCart64 hardware, not Ares timing. Preserve raw evidence, numerical oracle output, and exact build/ROM hashes.
5. **Train/evaluate:** matched-budget b1.58 QAT versus INT2 PTQ and QuIP#/AQLM where practical, using the same small N64-native architecture/datasets/evals. Add tile absmean and tile activation-absmax as explicit ablations, not silent “BitNet defaults.”
6. **Promote only with evidence:** error/quality, bytes streamed, peak RAM/DMEM, throughput/token, measured implementation cost, and uncertainty must be captured together. No paper-level arithmetic speedup alone can approve an architecture.

**Existing repository caveat:** codesign/simulate_512mb_architectures.py currently declares **RSP_TICKS_PER_TERNARY_OP = 0.160** and a 512M ternary candidate. That number is a **modeling assumption**, not physical evidence supplied by this note. Do not treat its favorable ~2.8 tok/s claim as validated. The real limiting factors may be unpack, VCC masking, SP DMA, or PI throughput. Prefer a candidate-shaped measured probe before committing to that estimate.

## References

[1] **Ma, Shuming; Hongyu Wang; Lingxiao Ma; Lei Wang; Wenhui Wang; Shaohan Huang; Li Dong; Ruiping Wang; Jilong Xue; Furu Wei.** “The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.” arXiv:2402.17764, 2024. https://arxiv.org/abs/2402.17764

[2] **Wang, Hongyu; Shuming Ma; Li Dong; Shaohan Huang; Huaijie Wang; Lingxiao Ma; Fan Yang; Ruiping Wang; Yi Wu; Furu Wei.** “BitNet: Scaling 1-bit Transformers for Large Language Models.” arXiv:2310.11453, 2023. https://arxiv.org/abs/2310.11453 . Expanded peer-reviewed treatment: **Wang, Hongyu; Shuming Ma; Lingxiao Ma; Lei Wang; Wenhui Wang; Li Dong; Shaohan Huang; Huaijie Wang; Jilong Xue; Ruiping Wang; Yi Wu; Furu Wei.** “BitNet: 1-bit Pre-training for Large Language Models.” *Journal of Machine Learning Research* **26**(125):1–29, 2025. https://jmlr.org/papers/v26/24-2050.html

[3] **Tseng, Albert; Jerry Chee; Qingyao Sun; Volodymyr Kuleshov; Christopher De Sa.** “QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks.” *Proceedings of the 41st International Conference on Machine Learning*, *Proceedings of Machine Learning Research* **235**:48630–48656, 2024. arXiv:2402.04396. https://proceedings.mlr.press/v235/tseng24a.html ; https://arxiv.org/abs/2402.04396

[4] **Egiazarian, Vage; Andrei Panferov; Denis Kuznedelev; Elias Frantar; Artem Babenko; Dan Alistarh.** “Extreme Compression of Large Language Models via Additive Quantization.” *Proceedings of the 41st International Conference on Machine Learning*, *Proceedings of Machine Learning Research* **235**:12284–12303, 2024. arXiv:2401.06118. https://proceedings.mlr.press/v235/egiazarian24a.html ; https://arxiv.org/abs/2401.06118

[5] **Nielsen, Jacob; Peter Schneider-Kamp.** “BitNet b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks.” arXiv:2407.09527, 2024. Relevant caution against extrapolating large-model quality to very small N64 candidates. https://arxiv.org/abs/2407.09527

[6] **Wang, Jinheng; Hansong Zhou; Ting Song; Shaoguang Mao; Shuming Ma; Hongyu Wang; Yan Xia; Furu Wei.** “1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on CPUs.” arXiv:2410.16144, 2024. Demonstrates CPU kernel optimization but **not** RSP equivalence. https://arxiv.org/abs/2410.16144 ; reference implementation: https://github.com/microsoft/BitNet

[7] **Silicon Graphics Computer Systems, Inc.** *Nintendo Ultra64 RSP Programmer’s Guide*, Version 1.1 (1996), especially vector-register organization (chapter 2), VU add instructions (chapter 3, pp. 67–69), VU select/VMRG/VCC (chapter 3, pp. 70–73), and opcode details (appendix A). https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf

**Evidence note:** Academic descriptions above are literature conclusions; five-trit layout, output-lane interleaving, 128-input tiles, fixed-point staging, and kernel pseudocode are **Tensor64 proposals** pending emulator functional checks and physical N64 timing.

## Follow-up: native RSP decoder benchmark (2026-10-10)

A standalone eight-lane GEMV comparison, with five-trit base3 versus two-bit packed ternary, has been implemented and verified for integer correctness in Ares. See [the RSP decode probe and measured emulator-only baseline](2026-10-10_ternary_rsp_decode_probe.md). Its emulated costs are **not physical N64 measurements** and must not be used to calibrate production speed claims; hardware capture remains queued behind the project's serialized console validation work.
