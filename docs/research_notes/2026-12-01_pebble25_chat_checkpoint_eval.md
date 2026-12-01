# Pebble-25M-Chat (published SFT) evaluated for Tensor64 — degraded under the published code

t64-lead, 2026-12-01. **Evidence class: HOST** (FP32 CPU reference `pebble_ref_sourcealign.PebbleRef`
and the guest C core, mac.local). The official `modeling_pebble.py` needs CUDA `mamba_ssm`, so it
was not run.

## What exists
- `basically-ai/Pebble-25M-Chat` @ `a0ab3a2ea0b8bc1b3fa9ea3bf113ae2f40d5b79e`, Apache-2.0: Pebble-25M
  plus SFT on ~250 M tokens of HuggingFaceTB/smol-smoltalk. `model.safetensors` SHA-256
  `7e3bee3637cdf4e77954d69e05e7d2092d6c1798e06491aa4426924de9c9c2a9` (matches the HF LFS SHA). The
  README chat format is `User: {q}\nAssistant: `, sampled at T 0.7, top-k 50, top-p 0.95, rep 1.2.
  `basically-ai/Pebble-10M-Chat` also exists (not evaluated).
- Same architecture as base. `modeling_pebble.py` and `configuration_pebble.py` are byte-identical
  to base, and config.json differs only in dtype/version metadata. The tokenizer is byte-identical.
  All 68 tensors have the same names, shapes and dtypes; `lm_head` is not stored (tied to `wte`, as the code does).
- Its own model card: chat scores at or near random on several tasks (ARC-Easy 26.68 % vs 25 %
  random, HellaSwag 25.63 % vs 25 %), against base 38.17 % / 27.62 %.

## Measurements
- Packs cleanly: the GPTQ λ=0.01 pack is 18,361,720 B quantized, SHA `7df4ec0d…`. Fidelity to its
  own FP32 is KL 0.01508 bits, 172/192 argmax. So quantization is not the problem.
- **FP32 itself is broken in our reference.** Greedy on `User: Why is the sky blue?\nAssistant: `
  gives "S, they theyue theueueue…". Plain text gives "the of the of the…". The `<|eos|>` BOS and
  trailing-space variants are equally broken. The C core on the GPTQ pack gives character soup.
- Cross-entropy on a fixed 40-token English passage: **base 2.307, chat 5.244**.
  - Swapping a single chat block into base: attention block 3 → 2.686, the other blocks
    2.30–2.43.
  - Swapping a single base block into chat: block 3 → 3.565, the other blocks 4.5–5.2.
  - The damage is spread across blocks and largest in attention block 3.
- Alternative `wqkv` packings in the attention blocks (q/k/v chunk permutations, head-interleaved,
  RoPE half/interleave swaps) are all worse than as-is (5.244 best). It is not a layout mismatch
  we can correct.

## Reading
Under the published code, the published Pebble-25M-Chat weights are a much worse language model than
base, consistent with the card's own near-random benchmarks. The untested alternative is that it
only behaves under CUDA `mamba_ssm`/SDPA kernels. A 2× loss gap from kernel numerics would be
unusual, but a run on a CUDA host would settle it. Until then, Tensor64 stays on the base checkpoint plus
the sampling decoder, and a chat register needs our own SFT or a verified alternative.

Artifacts: mac.local `~/T64-build/pebble-chat-20261201/` (snapshot, 69-tensor copy, GPTQ codes,
pack, `RESULT_chat_192.json`). `scripts/pebble_gptq_codes.py` and `scripts/pebble_rtn_vs_gptq_192.py`
gained `--sha` for non-base checkpoints.
