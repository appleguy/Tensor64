# Pretrained-model performance benchmark — 2026-10-01

## Current status

The first candidate is **HuggingFaceTB/SmolLM2-135M-Instruct**, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Its native-Mac baseline and two INT4 quality diagnostics are captured below. A ROM-filesystem stream-only measurement covers a 60 MiB prefix of the groupwise INT4 file. Under Ares, full causal 37-position passes now cover layers 0–12, using real checkpoint matrices and genuine N64-produced inputs between layers. Same-input host max errors for layers 0–12 are 0.000838, 0.001740, 0.006226, 0.000392, 0.000450, 0.000518, 0.000477, 0.000755, 0.000569, 0.000885, 0.000954, 0.000630, and 0.000580; RMSEs are 0.0000858, 0.0000721, 0.0000610, 0.0000495, 0.0000487, 0.0000560, 0.0000799, 0.0000733, 0.0000643, 0.0001062, 0.0000805, 0.0000445, and 0.0000456. None has values over 0.01. Target-position maxima are 0.000533, 0.0000038, 0.000103, 0.000109, 0.000175, 0.000367, 0.000151, 0.000308, 0.000503, 0.000491, 0.00000763, 0, and 0.0000458. Each layer's instrumented stages total about 20.9 Ares guest-counter seconds; this is neither host elapsed time nor full-model/token latency. Host input-path comparisons for layers 2–8 retain two values above 0.01 at p25/c260 and p25/c507. At layer 9, one remains above 0.01. At layer 10, six values exceed 0.01; its max is 0.020348, lower than layer 9's 0.026917, but RMSE is higher (0.001496 vs 0.001274). At layer 11, host input-path max/RMSE rise to 0.701172/0.00507320, with 16 values above 0.01; layer 12 retains the same maximum at p0/c507 and has 22 values above 0.01 (RMSE 0.00510907). Same-input N64 error remains small through both layers; their target-position maxima are 0.006688 and 0.007506. The p0/c507 host outputs jump from about 14.18 at layer 10 to 26,141 at layer 11, then fall by about 9.754 at layer 12 while retaining the 0.70117 path difference. This localizes the large activation in the recorded host paths but does not explain it. These observations are not a causal numerical explanation or final-quality result. The layer-2 higher-precision replay recomputes INT16 values/scales and changes reduction order, so it does not isolate FP32 rounding alone. Targeted GPT-6.1 Sol Low reviews support these bounded interpretations. End-to-end N64/Ares inference remains unimplemented: the current Tensor64 decoder is fixed to a 128-wide, 6-layer, 8K-vocabulary miniature and loads its entire custom pack into RDRAM.

The second candidate is the official instruction-tuned `LiquidAI/LFM2.5-230M` checkpoint at the Stage 0 pinned revision `40cb2ad3b3044d5a41eee083a6103c8b523afa45`; it is deferred until one Smol path has run end-to-end. Do not confuse it with `LiquidAI/LFM2.5-230M-Base`. The LFM2.5 checkpoint is a convolution-plus-GQA architecture comparator, and its `lfm1.0` license needs separate review. No student/teacher training, distillation, or from-scratch training is part of this phase.

## Pinned model and host baseline

The official model card identifies this as a 135M instruction-tuned Llama-family model. The pinned checkpoint contains 134,515,008 BF16 parameters in 272 tensors; the token embedding is tied to the output head and is stored once. The local weight file SHA-256 is `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.

| Measurement | Result |
|---|---:|
| Native host | macOS 27.0.1, arm64, MLX Metal |
| Python / MLX-LM / MLX | 3.14.7 / 0.32.0 / 0.32.3 |
| Prompt suite | 9 openings of 3, 8, and 16 words; official chat template and a continuation instruction |
| Decode settings | top-k 40, temperature 0.8, max 100 new tokens, one fixed seed per prompt |
| Generated output | 765 tokens total; each prompt stopped at EOS or 100 tokens |
| Decode rate | 362.87 tokens/s mean; 364.96 median; 313.72–399.85 range |
| MLX-reported peak memory | 0.321 GB maximum |

These are native-Mac decode measurements. They omit a cold-load timing and should not be extrapolated to the N64. The complete outputs, token IDs, per-sample rates, checkpoint hashes, prompt hash, and settings are in the ignored NVM artifact `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/performance-v2-host.jsonl`.

Example output from the three-word opening `In 1945 Japan`:

> “On December 10 1945, Japan surrendered to the Allied forces in the Bay of Japan.”

That continuation is fluent in places but historically wrong. It is one sample, not a quality score. The full 9-prompt suite is `experiments/miniature/prompts/pretrained-instruct-benchmark-v1.jsonl`.

## INT4 feasibility and quality gates

### Symmetric rowwise INT4 export

The new NVM pack uses signed symmetric INT4 matrix values, one FP32 scale per output row, and FP32 normalization vectors. It contains 134,479,872 quantized matrix weights and has SHA-256 `3c3ceca419d52bfed02c3d65cfafafff33b0489b6d1b92be0b1fba9de1f693ae`.

| Component | Bytes |
|---|---:|
| Packed matrix codes | 67,239,936 |
| FP32 row scales | 818,688 |
| FP32 norm vectors | 140,544 |
| Header, tensor index, alignment | 43,584 |
| **Pack total** | **68,242,752 (65.081 MiB)** |

This is a staging format, not the current N64 runtime ABI. Its global matrix relative RMSE is 16.34%. More decisively, after dequantizing those exact packed weights back to BF16 for an MLX Metal diagnostic, next-token top-1 matched the original checkpoint on **0/9** fixed prompts; mean reference-to-quantized KL was **1.73**. Generated samples were garbled. Do not use this symmetric rowwise INT4 scheme for the first user-facing run.

### Official MLX-LM affine groupwise INT4 reference

MLX-LM's group-size-64 affine conversion produced a 75,790,438-byte model (reported as 4.503 effective bits per weight). On the same prompt set, BF16 next-token top-1 matched on 5/9 prompts and mean KL was 0.321. The output examples still showed repetition and invented details. This is a better quantization-quality reference than rowwise INT4. An experimental N64 RSP path now supports its per-group scale arithmetic on one real Q projection; it has not yet been validated across a complete decoder layer or full inference.

The conversion and outputs are under the same ignored NVM evaluation directory. Their rate, about 270 tokens/s mean on MLX Metal, is a separate host result and says nothing about an N64 implementation.

## N64 implementation constraints from the pinned config

Smol's config is `hidden_size=576`, `intermediate_size=1536`, 30 layers, 9 query heads, 3 KV heads, head dimension 64, vocabulary 49,152, RoPE theta 100,000, RMSNorm epsilon `1e-5`, and tied embeddings. The exact 272 tensor names/shapes were read from the pinned safetensors header.

- The INT4 pack is 65.081 MiB before tokenizer assets or ROM code. It cannot be resident in 8 MiB RDRAM; the full-rowwise INT8 representation is roughly twice that size. The decoder needs a bounded streaming path and must account for all bytes reread per generated token.
- At context 192, an FP16 KV cache is 4.219 MiB; FP32 would be 8.438 MiB before activations, stack, code, and I/O buffers. The current decoder uses FP32 KV and therefore cannot run this context in the 8 MiB map. The first 3/8/16-word prompt cases need up to roughly 161 input-plus-output tokens, so implement FP16 KV or justify a shorter context.
- The current RSP INT4 GEMV accepts input widths 64, 128, 256, or 512. Smol's projections use widths 576 and 1,536. The selected-token block probe applies the K=64 kernel repeatedly to cover the real layer-0 matrices and compares the output directly with a host oracle using the same affine INT4 weights and per-vector INT16 RNE activation encoding. Across this fixture, the final block output differs by max `5.33e-4` (RMSE `1.21e-4`); the larger difference from loaded MLX BF16 references remains a separate diagnostic because the single-query and full-prefill MLX references differ by up to `0.125` themselves. This validates one block at one final prompt position, not full prefill or generation. The current C decoder also hardcodes vocabulary, width, heads, layer count, tensor schema, and tokenizer asset to the miniature.
- The first Ares inference result must clearly state whether weights came from the emulated ROM filesystem or an external-storage model. Ares does not emulate an EverDrive X7 or SummerCart64 transfer path, so ROM-backed counters cannot establish SD-card throughput or physical-console speed.

### Causal block progression on Ares

All twelve probes use the pinned prompt `In 1945 Japan`, groupwise affine INT4 weights, 37 positions, and 576-wide FP32 output matrices. Layers 1–11 each start from the actual FP32 output captured from the preceding N64 layer. Same-input host comparisons separate target-layer arithmetic from input-path drift; host-chain comparisons preserve propagated input-path differences. Pairwise maximum/RMSE metrics are descriptive and must not be subtracted.

| Layer | Instrumented guest-stage total | Same-input max error | Same-input RMSE | Same-input values >0.01 | Target-position max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 20.867 s | 0.000838 | 0.0000858 | 0 | 0.000533 |
| 1 | 20.901 s | 0.001740 | 0.0000721 | 0 | 0.0000038 |
| 2 | 20.903 s | 0.006226 | 0.0000610 | 0 | 0.000103 |
| 3 | 20.902 s | 0.000392 | 0.0000495 | 0 | 0.000109 |
| 4 | 20.905 s | 0.000450 | 0.0000487 | 0 | 0.000175 |
| 5 | 20.907 s | 0.000518 | 0.0000560 | 0 | 0.000367 |
| 6 | 20.905 s | 0.000477 | 0.0000799 | 0 | 0.000151 |
| 7 | 20.906 s | 0.000755 | 0.0000733 | 0 | 0.000308 |
| 8 | 20.906 s | 0.000569 | 0.0000643 | 0 | 0.000503 |
| 9 | 20.907 s | 0.000885 | 0.0001062 | 0 | 0.000491 |
| 10 | 20.908 s | 0.000954 | 0.0000805 | 0 | 0.00000763 |
| 11 | 20.908 s | 0.000630 | 0.0000445 | 0 | 0 |

Layer 2's host-from-N64 versus host-chain comparison has max error 0.065125 and two values over 0.01 at position 25. A higher-precision host replay keeps the same input buffers and packed weights and recomputes INT16 quantization at the same boundaries; the path max is 0.069625 and RMSE 0.0006303. Because the FP64 replay changes quantization values/scales and reduction order, it does not isolate FP32 rounding alone. Layers 3–8 retain two host-path values above 0.01 at p25/c260 and p25/c507; the max decreases from 0.071381 at layer 3 to 0.065948 at layer 8. At layer 9, the host input-path max/RMSE is 0.026917/0.0012736, with one value over 0.01. At layer 10, it is 0.020348/0.0014963, with six values over 0.01; the combined N64-versus-host-chain path has max 0.020279 and five values over 0.01. The maximum is smaller than layer 9's, while RMSE and threshold count rise. GPT-6.1 Sol Low reviewed this as a changed distribution while keeping numerical sensitivity open. These measurements are not evidence of resolution, monotonic convergence, isolated FP32-rounding causation, or final-logit/model quality. See the [layer-2 precision replay](../benchmarks/n64/results/host-fp64-smol-layer2-input-sensitivity-2026-10-02.md), the per-layer reports, and the [layer-10 Ares report](../benchmarks/n64/results/ares-v148-smol-layer10-captured-input-g64-8m-2026-10-02.md).

### Ares ROM-filesystem stream-only measurement

Ares v148 streamed a 60 MiB prefix of the pinned groupwise INT4 file in **12.130 guest-counter seconds**, or **5.186 MB/s**, with 8 MiB RDRAM and Expansion Pak enabled. All prefix bytes were read, including a 64 KiB read near EOF. Extrapolating linearly to the complete 75,790,438-byte file gives about **14.6 seconds for one full pass**. This is only the ROM-filesystem transfer component; model tensor decoding, inference, and any physical cartridge behavior remain unmeasured. If every output token required a full pass, transfer alone would exceed the approximate 10-second/token goal. See the [stream-probe report](../benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-group64-rom-stream-prefix-60m-2026-10-01.md).

As a bandwidth-only lower bound, moving the 68,242,752-byte rowwise INT4 pack once per token within a 10-second token budget requires 6.82 MB/s before compute, staging, and filesystem overhead. The comparable INT8 requirement is roughly 13.5 MB/s. Neither rate has been measured on the N64 or emulated storage path.

## Artifacts and next gates

- Benchmark prompts: `experiments/miniature/prompts/pretrained-instruct-benchmark-v1.jsonl`
- Native-Mac sample harness: `experiments/miniature/generate_open_checkpoint_samples.py`
- Pinned-checkpoint INT4 exporter: `experiments/open_checkpoints/export_smol_n64_int4.py`
- Quantization/logit diagnostic: `experiments/open_checkpoints/benchmark_smol_int4_quality.py`
- Rowwise INT4 pack and manifest: NVM `eval_outputs/open_checkpoints/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/`

The full causal prefixes for layers 0–12 have now been computed. The layer-2 precision diagnostic and layers 3–12 same-input/host-chain splits are recorded. The pinned MLX path reproduces the large layer-11 p0/c507 value on both saved inputs; next capture layer-11 intermediates around attention and MLP, then continue with layer 13 from the genuine N64 layer-12 output. The seven groupwise INT4 matrices plus FP32 affine metadata total 2,211,840 bytes before embeddings, norms, and scratch. First-token logits still require all 30 blocks, final normalization, and the tied vocabulary head. The 14.6-second full-file estimate warns against naive full-file rereads but is not a rejection; actual layer access, reuse, and overlap remain unmeasured. Emulator results remain separate from physical-console performance.

See the [full-prefix layer-0 report](../benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-layer0-causal-prefill-g64-8m-2026-10-02.md), [layer-2 report](../benchmarks/n64/results/ares-v148-smol-layer2-captured-input-g64-8m-2026-10-02.md), and [FP64 layer-2 diagnostic](../benchmarks/n64/results/host-fp64-smol-layer2-input-sensitivity-2026-10-02.md). Per-layer reports for layers 3–9 are linked above; the [layer-10 report](../benchmarks/n64/results/ares-v148-smol-layer10-captured-input-g64-8m-2026-10-02.md), [layer-11 report](../benchmarks/n64/results/ares-v148-smol-layer11-captured-input-g64-8m-2026-10-02.md), and [layer-12 report](../benchmarks/n64/results/ares-v148-smol-layer12-captured-input-g64-8m-2026-10-02.md) record their measurements, hashes, timing, and memory caveats. The [pinned MLX layer-11 diagnostic](../benchmarks/n64/results/smol-layer11-mlx-path-diagnostic-2026-10-02.md) confirms the high activation in that implementation path too. Per-layer same-input versus host-chain comparison JSON files are in the ignored NVM `n64-layer-probe` directory. The earlier [selected-position block report](../benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.md) and [layer-0 Q-projection report](../benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-layer0-qproj-g64-real-activation-8m-2026-10-01.md) remain useful component results.

Official source: [SmolLM2-135M-Instruct at the pinned revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
