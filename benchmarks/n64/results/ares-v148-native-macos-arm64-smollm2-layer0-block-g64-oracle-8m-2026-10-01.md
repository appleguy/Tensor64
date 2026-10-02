# SmolLM2 layer-0 block and host-oracle comparison — 2026-10-01

## Result

The Ares ROM completed one full SmolLM2-135M-Instruct layer-0 block for the final position of the official 37-token chat-template prompt `In 1945 Japan`. It computed the embedding rows and input RMSNorm on N64, Q for position 36, K/V for positions 0–36, RoPE and causal GQA for position 36, output projection, residuals, post-attention RMSNorm, and the SwiGLU MLP. All outputs were finite.

The N64 arrays were compared directly against a host arithmetic oracle using the same packed affine INT4 weights and per-vector INT16 activation encoding. The final block output differed by at most **0.000533** (RMSE **0.000121**); no element in any compared stage differed by more than 0.01. This is close numerical agreement for this fixture, not a predeclared tolerance pass. The first noticeable differences occur in gate/up projections after a roughly 0.000001 post-norm difference; changes at activation-quantization boundaries are one plausible cause, but have not been isolated.

The block was timed at **122,485,720 guest ticks (2.613 seconds)** in the oracle-augmented validation run. An earlier run with the smaller BF16-reference-only pack took **120,021,557 ticks (2.560 seconds)**. The longer read time in the new run comes with the larger diagnostic pack. Neither number is an N64 full-token estimate: this measures only one selected block at one position, with validation data resident in the ROM pack.

## Numerical comparison

The table reports Ares output versus the host oracle. Values are rounded to micro-units by the ROM logger, so `0` means no difference at that reporting resolution, not a raw byte-equality proof. Stage IDs 16–31 in the raw log are oracle comparisons.

| Stage | Max absolute difference | RMSE |
|---|---:|---:|
| Embedding | 0 | 0 |
| Input RMSNorm | 0 | 0 |
| Q projection | 0 | 0 |
| Q RoPE | 0.000001 | <0.000001 |
| K RoPE, all 37 positions | 0.000026 | 0.000001 |
| V projection, all 37 positions | 0.000003 | <0.000001 |
| Causal attention context | 0 | 0 |
| O projection | 0.000002 | 0.000001 |
| Attention residual | 0.000002 | 0.000001 |
| Post-attention RMSNorm | 0.000001 | <0.000001 |
| Gate projection | 0.000077 | 0.000020 |
| Up projection | 0.000067 | 0.000020 |
| SwiGLU product | 0.000097 | 0.000004 |
| Down projection and final block output | **0.000533** | **0.000121** |

The host oracle is Python/NumPy with explicit FP32 stage rounding, FP64 RMS accumulation, and host-library transcendental functions. It sign-extends the packed projection nibbles as two's-complement INT4 and uses the same per-vector max-abs/32767 INT16 encoding with ties-to-even rounding as the N64 path. Its arithmetic contract closely mirrors the N64 implementation; it is independent execution, but it shares the same exported weight pack and does not independently validate every exporter/model convention. Host and target math libraries can differ slightly, especially for RoPE and other transcendental operations.

The original loaded MLX BF16 references remain in the augmented pack as a separate comparison. Against those references, the N64 final output differs by 0.057403 for the single-query reference and 0.108616 for the full-prefill reference. The two MLX reference paths themselves differ by up to 0.125, so those larger values cannot be attributed solely to N64 arithmetic or treated as the host-oracle error. The direct N64-to-oracle comparison above is the cleaner implementation check.

## Ares timing and memory

| Component | Guest ticks | Guest seconds |
|---|---:|---:|
| Read augmented validation pack | 25,001,481 | 0.5334 |
| Copy packed weights to runtime buffers | 4,115,182 | 0.0878 |
| Embedding and input RMSNorm | 1,584,202 | 0.0338 |
| Q/K/V projection, including quantization, setup, RSP, and epilogue | 61,000,390 | 1.3013 |
| RoPE and selected-position causal GQA | 3,874,008 | 0.0826 |
| O projection | 2,295,295 | 0.0490 |
| Residual and post-attention RMSNorm | 39,383 | 0.0008 |
| MLP projection, SwiGLU, and residual path | 24,575,779 | 0.5243 |
| **Total** | **122,485,720** | **2.6130** |

The RSP portion of Q/K/V projection was 49,359,623 ticks (1.0530 seconds). It remains the largest compute interval in this implementation. Each prefix vector currently waits after its nine K/V group commands; this fixed the earlier RSP syncpoint timeout but leaves batching as a future optimization.

The augmented validation pack is 2,764,096 bytes, including original MLX references and the additional host-oracle reference arrays. Seven packed INT4 matrices contain 1,769,472 code bytes plus 442,368 bytes of FP32 scales and biases, or 2,211,840 bytes of affine groupwise matrix data. The measured FP32 K/V state for one 37-token layer is 56,832 bytes. The ROM reports 4,836,832 bytes of explicit live buffers plus 301,032 bytes of projection scratch in an 8 MiB Expansion Pak map. These counts include validation data and omit allocator overhead, RSP command storage, runtime stack, code, and emulator/system allocations; they are not a production residency plan.

All timings are Ares v148 guest counters at 46.875 MHz with 8 MiB RDRAM. They measure neither the physical N64 nor EverDrive X7/SummerCart64 storage or transfer behavior. The model's groupwise INT4 weights do not fit in RDRAM; this block probe embeds one validation pack in ROM and is not a streamed full-model decoder.

## Scope and next gate

This selected-token block execution is not full prompt prefill: positions 0–35 have K/V for position 36, but their layer-0 outputs were not computed. It is also not an end-to-end token decode: the remaining 29 blocks, final normalization, tied vocabulary projection, token choice, and autoregressive loop are absent. The result does not yet show that the checkpoint emits coherent text on N64.

Next, compute genuine layer-0 outputs for all 37 prompt positions on N64. For each position `t`, restrict attention to keys/values at positions `0..t`, preserving its RoPE position. Compare every stage and all 37 outputs against the host oracle, retaining the N64-computed activations as layer 1 inputs. Investigate whether the small gate/up differences come from INT16 quantization boundaries by checking quantized activation vectors/scales before attributing them to matrix arithmetic. Then carry the full prefix through layer 1 before expanding to all 30 layers. Final end-to-end work still needs the tied vocabulary head, tokenizer/template handling, bounded weight movement, logits/token agreement, generated examples, and per-token latency/RDRAM reporting.

## Reproduction artifacts

- Ares ROM: [`tensor64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.z64`](tensor64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.z64)
- Raw log: [`ares-v148-native-macos-arm64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.log`](ares-v148-native-macos-arm64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.log)
- Oracle script: [`reference_smol_layer0_block.py`](../reference_smol_layer0_block.py)
- Augmented diagnostic pack and host references are in the ignored NVM evaluation directory under `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/`.
- Original checkpoint revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`; MLX-LM affine INT4 checkpoint SHA-256: `01de5770f19a17f31283094994368e6a4d7c9e898dc703b2ba6e719afd2a34e4`.
- Original block-pack SHA-256: `34c08ead1db14868019d7ba87df087fa8d162e6f49428df607bb22d15e543a6f`.
- Augmented validation pack SHA-256: `f8303e289acd291f67af30aff0ec12ef3ab59b4f071dc67dfd43cd31af7ff1c9`.
- Oracle-comparison ROM SHA-256: `11d576c7066eff3864047c39e638ef158ff20a096bbac5f04bfd7950ecf0f68a`.
- Oracle-comparison raw log SHA-256: `58c0c8b7933f75d4d24232746c213e12b7c7c433ecef739538972efbfb9975fd`.
