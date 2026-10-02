# SmolLM2 layer-0 causal prefill on Ares — 2026-10-02

## Result

Ares v148 completed a causal layer-0 pass over all 37 tokens in the pinned
SmolLM2-135M-Instruct chat-template fixture `In 1945 Japan`. For every query
position `t`, N64 computes RoPE and GQA attention using only the K/V prefix
`0..t`, then runs the output projection, residual, RMSNorm, and SwiGLU MLP.
The final output contains 37 × 576 FP32 values.

Compared with the independent host arithmetic oracle using the same packed
affine INT4 weights and per-vector INT16 encoding, all 21,312 values are finite;
maximum absolute difference is **0.000838**, RMSE is **0.000086**, and no value
differs by more than 0.01. The host oracle separately recomputed the final
position through the earlier one-query path; its result matches the full-prefix
target exactly at FP32 output resolution. These comparisons check implementation
consistency for this fixture; they do not independently establish the exporter
or every model convention.

## Corrected Ares timing

The corrected instrumented stages totaled **978,117,535 guest ticks**, or
**20.867 guest-counter seconds** at the Ares N64 counter rate of 46.875 MHz.
This is an accumulated stage counter, not host elapsed time; it omits some
surrounding validation, allocation, and logging work. The prior run's reported
1,857,565,010 ticks (39.63 seconds) double-counted projection work: its
quantization timer enclosed setup, RSP, and epilogue work that was separately
added to the total. The timer now measures per-vector quantization and group
sums only. Do not use the previous total for performance estimates.

| Measured component | Guest ticks | Guest-counter seconds |
| --- | ---: | ---: |
| Read validation pack | 25,771,747 | 0.550 |
| Copy packed matrix codes | 4,115,471 | 0.088 |
| Embedding and input RMSNorm | 1,581,492 | 0.034 |
| Q/K/V projection: quantization, setup, RSP, epilogue | 145,073,610 | 3.095 |
| RoPE and causal attention for the 37-query prefix | 25,488,196 | 0.544 |
| O projection | 85,693,108 | 1.828 |
| Residual and post-attention RMSNorm | 1,653,053 | 0.035 |
| MLP projections, SwiGLU, and residual | 688,740,858 | 14.693 |
| **Instrumented stages** | **978,117,535** | **20.867** |

The measured stages cover one layer's 37-position prefill, including pack
reading and weight-copy costs. This is not a prompt prefill or token latency for the complete
30-layer checkpoint. It cannot be multiplied into a full-model performance
claim without measuring the remaining blocks, output head, and decode path.

## Memory accounting

The run used 8 MiB Expansion Pak RDRAM and reports:

| Buffer category | Bytes |
| --- | ---: |
| Validation pack in RDRAM | 2,849,408 |
| Copied packed weights, including embeddings | 1,780,128 |
| FP32 activations | 852,480 |
| Explicit live bytes | 5,482,016 |
| Projection scratch | 58,564 |
| Tracked peak | 5,540,580 |
| RDRAM | 8,388,608 |

The tracked peak excludes allocator overhead, RSPQ command storage, code, stack,
and runtime allocations. The pack includes diagnostic references and is not the
production memory layout. This is therefore a lower-bound style accounting of
the explicit buffers used by this probe, not proof that a full decoder fits.

## Numerical and implementation notes

- The complete-prefix comparison is reference id 32 in the raw log: max error
  838 micro-units, RMSE 86 micro-units, zero values over 0.01, all finite.
- The target position 36 output also matches the separately recomputed host
  one-query path exactly. It differs from the loaded MLX BF16 references by a
  larger amount; the host oracle and MLX comparisons are distinct diagnostics.
- Causal attention uses `causal_len = target + 1`. The host path mirrors that
  prefix and preserves each token's original RoPE position.
- Projection scratch now holds one activation vector and its output at a time;
  an RSP wait completes before scratch is reused. The in-place O projection is
  same-width, with each vector staged before writing its output.
- Machine-wide CPU remained below the user's 70% sustained ceiling throughout
  this run. The existing prompt-demo Ares process was left running; only the
  Ares process started for this run was closed afterward.

## Reproduction artifacts

- ROM: [`tensor64-smollm2-layer0-causal-prefill-g64-2026-10-02.z64`](tensor64-smollm2-layer0-causal-prefill-g64-2026-10-02.z64)
- Raw Ares log: [`ares-v148-native-macos-arm64-smollm2-layer0-causal-prefill-g64-8m-2026-10-02.log`](ares-v148-native-macos-arm64-smollm2-layer0-causal-prefill-g64-8m-2026-10-02.log)
- Host oracle: [`reference_smol_layer0_block.py`](../reference_smol_layer0_block.py)
- N64 probe: [`smol_block_probe.c`](../smol_block_probe.c)
- Augmented NVM pack SHA-256: `67d011196873b38ecaa72febb2315cd6db8d0b106882945059bff08f83eac608`
- Host-oracle JSON SHA-256: `1770d90ab418f8a6daa233c604f853136cb9044f4012ee7bee63271f5c172737`
- ROM SHA-256: `e836c204fe4f49f641976aaf9e68554e6bebcb9678975789b9e356f6de8f54c5`
- Raw-log SHA-256: `a28639b827893c31620423bf185f566f6e015b5fb4d600720ecd6fe7dcc4166a`
- Pinned model revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`.

The probe embeds its augmented validation pack in the ROM filesystem. It does
not emulate SD-card or cartridge transfer behavior and is not an end-to-end
SmolLM2 decoder.

## Next gate

Capture all 37 × 576 FP32 outputs produced by this N64 run, feed those captured
values directly into a layer-1 probe, and compare layer 1 both with a chained
host-oracle pass and with a host calculation started from the captured N64
inputs. That separates error inherited from layer 0 from errors introduced in
layer 1. Keep the N64-produced K/V state genuine; do not label host-generated
activations as N64 output. Once layer 1 agrees, expand to the remaining blocks,
then add final normalization, the tied vocabulary head, token selection, and an
autoregressive decode with output examples and per-token RDRAM/latency reports.
