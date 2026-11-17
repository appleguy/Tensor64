# PleIAs Monad 57M host reference / INT4 oracle

## Checkpoint and geometry

- Hugging Face repo `PleIAs/Monad`, immutable revision `d8fce6b01ee5c5575bf00a74f6e6463ab5796112`; source snapshot in `/Volumes/NVM/Tensor64-Private/working/monad57m/` (the private root is Vault-backed).
- `checkpoint_files.sha256` records SHA-256 for all 12 files published at that revision, including docs and figures; `config.json` confirms `LlamaForCausalLM`, 64 layers, d=256, 4 query / 4 KV heads, head_dim=64, FFN=768, RoPE theta=10000, RMSNorm eps=1e-5, tied embeddings/head, vocab=8192, context=2048.
- Model weights are published BF16; `run_reference.py` loads the checkpoint as FP32 on CPU in `/Volumes/NVM/AI_Agent_Runtime/venvs/t64-monad-ref-20261116` (torch 2.15.0, transformers 4.51.3). It applies the published `chat_template.json` to the fixed user prompt `Who are you?`, and emits exactly 128 greedy tokens without EOS early-stop.
- `prompt_tokens.txt` is the reference tokenizer output; `fp32_expected.json` contains prompt and continuation IDs/text.

## Export and sampler

- `export_int4.py` writes the model pack outside Git to `/Volumes/NVM/Tensor64-Private/working/monad57m/monad57m-int4.bin`; manifest and SHA are alongside it. The 28,665,345-byte pack SHA-256 is `698838d4ead244dfc3d073a410ece221ad63d71a3a8547ecf6bc5ff8e9a5c604`.
- Matrix code/scale convention follows D640/G3: output-major 8x64 tiles; signed codes [-8,7] offset by +8; four low-to-high nibbles in each big-endian 16-bit word; unsigned Q0.15 BE scale per tile. A one-byte unsigned per-matrix exponent extends Q0.15 where scale > 1; effective scale is `(q15 / 32768) * 2^exponent`. 443 matrices use exponent 0 and 6 use exponent 1. Norm vectors are FP32 BE.
- `sampler.c` uses signed INT4 × dynamically quantized Q13 activations, exact integer Q6 group accumulation/floor, Q0.15 tile scaling, and float32 epilogue; RMSNorm, RoPE, softmax, SwiGLU and KV cache complete dense Llama decode. Tied embedding serves both lookup and full 8192-way head. CRC32 is over the 8192 IEEE-754 float32 logits serialized little-endian, before argmax.
- Optional `--kv-int8` stores each 64-value K/V head vector as symmetric signed INT8 (K after RoPE), scale `peak_abs/127` in FP32, ties-to-even quantization and clamp [-127,127]. At 28 prompt + 128 generated positions, KV storage is 5,431,296 B versus 20,447,232 B for FP32 cache; this is a separate arithmetic mode, not the primary oracle.
- Each decode touches 28,533,185 B of matrix code/scale/exponent data; the separate tied embedding lookup adds 136 B. At 51.37 ms/decimal-MB the lower bound is `floor(28,533,321 / 1e6 * 51.37) = 1465 ms/token` (weight traffic only; excludes activations, KV, norms, compute and I/O setup).
- `expected_c_int4.jsonl` is the 128-token console oracle (step, token ID, per-step logit CRC32), SHA-256 `4c6193a6f84a3a00d50bafd51d79da67f4c9a76334552ce8a4eab78c046996a5`. Host fixed-point INT4-vs-FP32 greedy IDs match 13/128; first divergence is generated token 4 (115 mismatches). `make -C benchmarks/n64/monad57m check` reruns twice and byte-compares both output and committed oracle.
- `expected_c_int4_kvint8.jsonl` is the optional Q8-cache oracle, SHA-256 `372bf4407513e2049f5ebce4fe03f40eb2215e1c0dfe028afd9b02e4b6fa6d22`; its IDs differ from the FP32-cache sampler at generated token 91 (104/128 IDs match each other). `make -C benchmarks/n64/monad57m check` also runs and compares this mode twice.

## D640/G3 kernel reuse and dense-Llama gaps

- Available primitives: CPU RMSNorm (`benchmarks/n64/kernels/norm_quant.c`, current helper eps=1e-6); RSP INT4 GEMV/Q6 (`g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S`, portable contract `kernels/gemv_i4.c`, Q0.15 8x64 tiles; RSP build configs are D512/D640); CPU split-half RoPE (`kernels/rope.c`, precomputed 128-position tables); CPU SwiGLU (`kernels/swiglu.c`, used by G3 FFN path).
- Missing/adaptation work: D256 RSP GEMV/build ABI and Monad's per-matrix exponent scale; configurable 1e-5 norm epsilon and RoPE tables through context 2048; 4Q/4KV attention/KV-cache geometry (G3 stream uses 8Q/2KV and ctx256); 64 serial dense layers / 768-wide gate-up-down instead of G3's 512/640 MoE groups; full tied 8192x256 embedding/logit head instead of G3 rank-128 16K head; trained Monad asset loader/export (current G3 stream builder emits synthetic assets). No console, cart or card access was performed.

## Reproduction

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-monad-ref-20261116/bin/python benchmarks/n64/monad57m/run_reference.py --tokens 128
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-monad-ref-20261116/bin/python benchmarks/n64/monad57m/export_int4.py
make -C benchmarks/n64/monad57m check
```
