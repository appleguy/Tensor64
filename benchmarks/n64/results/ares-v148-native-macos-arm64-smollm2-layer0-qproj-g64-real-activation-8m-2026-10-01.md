# SmolLM2 layer-0 Q projection probe — Ares v148

**Date:** 2026-10-01  
**Result:** the pinned groupwise INT4 layer-0 Q projection ran on the N64 under Ares and matched the MLX quantized-matmul reference within 0.01 for all 576 outputs.

This is a real-checkpoint component benchmark, not end-to-end generation. It verifies the groupwise weight format, groupwise INT4 unpacking, an existing RSP INT4 GEMV kernel, and affine reconstruction for one real layer-0 activation.

## Inputs and provenance

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
- Quantized checkpoint: MLX-LM affine INT4, group size 64; SHA-256 `01de5770f19a17f31283094994368e6a4d7c9e898dc703b2ba6e719afd2a34e4`.
- Projection tensors: layer-0 `self_attn.q_proj.weight` `[576,576]`, scales and biases `[576,9]`. U32 nibble codes are copied directly; BF16 scales and biases are expanded exactly to FP32.
- Input: the `input_layernorm` output for the final content token, ` Japan` (token 3085), from the official chat-formatted prompt `In 1945 Japan`, evaluated through pinned MLX-LM.
- N64 input encoding: symmetric INT16 with scale `2.6107631e-5`; round-to-nearest, ties-to-even. The exporter stores both the direct MLX quantized-matmul output for that encoded activation and the loaded BF16 model-module output for the original activation.
- Pack: 213,188 bytes; SHA-256 `e4440bcb14aa005b58d904032f14b7fa0f0fb316cef78042178ab75ae04722ff`.
- ROM: [`tensor64-smollm2-layer0-qproj-g64-real-activation-probe-2026-10-01.z64`](tensor64-smollm2-layer0-qproj-g64-real-activation-probe-2026-10-01.z64), SHA-256 `9ddfdb435a35830a920f1e3e042d4272bee72f0a912f3a5c4053f5acf09dceb7`.
- Emulator: Ares v148, macOS arm64, 46.875 MHz guest counter, 8 MiB RDRAM with Expansion Pak. Homebrew Mode/ISViewer captured the log.

The probe centers each affine code from unsigned `[0,15]` to signed `[-8,7]`. For each 64-element group it computes `scale * dot + (bias + 8 * scale) * sum(activation)`, then applies the activation scale.

## Measurements

| Stage | Guest ticks | Guest time |
|---|---:|---:|
| Read 213,124-byte payload | 1,925,138 | 41.07 ms |
| Unpack and group-major staging | 1,506,725 | 32.14 ms |
| Nine RSP GEMVs, one per 64-wide group | 1,916,773 | 40.89 ms |
| FP32 affine epilogue | 341,276 | 7.28 ms |
| **Read + unpack + projection** | **5,689,912** | **121.38 ms** |

The N64 output differs bitwise from direct MLX on 442 of 576 values, but the maximum absolute error rounds to **1 micro-unit** and RMSE rounds to **0 micro-units**; no output differs by more than 0.01. Separately, the exporter now isolates INT16 activation quantization by comparing FP32 direct MLX matmuls on the original and encoded activation: maximum absolute output difference is `0.000224114`, with RMSE `0.000050495`. This measures activation encoding for this vector and projection; it does not include N64 integer-kernel error.

Against the loaded model's BF16 Q-projection output on the original BF16 activation, the FP32 direct result has maximum absolute difference `0.032128`; the final N64 result has maximum absolute difference `0.032145` and RMSE `0.003188`. The larger BF16-module comparison includes differences from the loaded module's BF16 path and should not be attributed to INT16 activation quantization alone. The exporter manifest preserves all four comparisons and their exact hashes.

The probe's explicit data buffers total 403,204 bytes; this excludes RSP command blocks, allocator overhead, code, and the emulator/runtime baseline. The reported timing excludes initialization, allocation, command-block construction, validation, and console output. These are Ares guest-counter measurements, not physical N64 timings.

Raw log: [`ares-v148-native-macos-arm64-smollm2-layer0-qproj-g64-real-activation-8m-2026-10-01.log`](ares-v148-native-macos-arm64-smollm2-layer0-qproj-g64-real-activation-8m-2026-10-01.log), SHA-256 `4dcfc37f1538a05539bf49356ef0e5521c2314600b39bbbfec8c46b101686ea6`.

## What this establishes and next gate

The N64 RSP path can consume the pinned affine groupwise INT4 Q weights by splitting the 576-wide reduction into nine supported K=64 operations. It also demonstrates that the actual layer-0 RMSNorm activation can be represented in INT16 with small output error for this projection.

It does not run K/V projections, RoPE, grouped-query attention, the MLP, a full decoder layer, vocabulary selection, or token generation. The one-projection time cannot be multiplied directly into a full-model token estimate because other matrices have different shapes, reads, state, and reuse.

GPT-6.1 Sol at Low reasoning reviewed the trace plan and confirmed that the main generation-path gate should be the complete layer-0 output at prompt position 36, the final token of the 37-token official chat template. Position 30 from the earlier Q probe is the final content token and remains useful only as a regression fixture. The N64 should fetch actual embedding rows, compute input RMSNorm and K/V for positions 0–36, then Q for position 36, RoPE, GQA attention, O projection, the attention residual, post-attention RMSNorm, SwiGLU gate/up/down, and the final residual. Do not supply hidden activations, Q/K/V, attention output, residuals, or MLP intermediates from the host; keep those host values only as references for comparison. This trace may compute CPU-side normalization, RoPE, softmax, and SiLU, while using the RSP for groupwise INT4 projections.

The seven quantized matrices contain 3,538,944 weights: 1,769,472 packed INT4 bytes plus 442,368 bytes of FP32 scale/offset metadata, or 2,211,840 bytes total before embeddings, norm weights, alignment, code, and scratch. Layer-0 K/V state for 37 prefix positions is 56,832 bytes at FP32. This selected-position trace validates checkpoint plumbing and a complete causal block calculation, but it does not establish full prompt prefill, the other 29 layers, persistent decode caches, final norm/logits, token generation, or physical-console performance. A later layer needs full layer-0 outputs for every preceding prefix token. No higher reasoning or Astra review is indicated for this empirical step.
