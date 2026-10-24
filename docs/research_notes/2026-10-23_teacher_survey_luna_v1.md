# Open-weight teacher survey for Tensor64 KD

**Scope:** public text-capable HF checkpoints created 2026-01-23 through 2026-10-23, screened for raw-text causal scoring, legal student training/publication, owned-host ≤4-bit feasibility, and tokenizer availability. The private audit includes a 581-repo HF API discovery inventory across 25 publisher organizations, then family-level screening. No weights were downloaded and no model or GPU job was run.

## Candidate decision

The most useful bake-off is Qwen3.8-Flash-Next as the existing control, Qwen3.8-27B, and the Qwen3.5 base ladder: 0.8B, 2B, 4B, 9B, and 35B-A3B. Qwen3.5's base checkpoints were created in February 2026, inside the nine-month hard window but older than the preferred six-month window. The family shares one tokenizer. The 35B tokenizer file is 12.8 MB, with a 248,044-entry BPE vocabulary, NFC normalization, regex and ByteLevel pre-tokenization, and ByteLevel decoding. Its SHA-256 matches the Qwen3.8 teacher tokenizer recorded in the existing Tensor64 conditioning audit. That makes this family a particularly clean capacity comparison for projected logits.

Qwen3.8-Flash-Next remains valuable because Tensor64 already measured a usable prefill route. Its prior top-32 mass result came from piecewise token expansion, however, and should not be treated as canonical Qwen-tokenized mass. The replacement bake-off should use canonical raw-text tokenization, exact byte-aligned target positions, full-vocabulary logits, and report projectable mass separately from conditional top-k mass and tail.

## Other candidates and hard-gate findings

- **Ling-3.0-flash-base** and **NVIDIA Nemotron-3.5-Lightning-Base** have attractive base/MoE properties, but their ≤4-bit base scoring routes were not verified for owned hardware. Ling's base repository also lacked a readable LICENSE file; Nemotron's OpenMDW license allows output use without restriction but imposes notice retention and patent-litigation termination clauses.
- **Gemma 4** offers a shared tokenizer, small active variants, Q4 QAT checkpoints, and config-level final-logit softcapping. HF metadata says Apache-2.0, but the model repo has no LICENSE file, so it failed the survey's strict actual-license-file gate.
- **Granite 4.1 Base** has a 3B/8B/30B ladder and vLLM instructions; repositories likewise lacked an actual LICENSE file. Granite 4.2 is post-trained, not a substitute for the 4.1 bases.
- **DeepSeek-V4 Flash** has public base evaluation and an MIT license but no verified full-residency scoring path within Mac or 4090 limits.
- **Qwen3.6-27B** is Apache-2.0 and vLLM-compatible, but its HF card explicitly says the checkpoint is post-trained. **Apertus v1.5-8B Base** is a recent Apache-2.0 base with a 44 MB tokenizer and a custom vLLM path; its owned-host 4-bit route remains unverified.
- **GLM-5.3-Flash** has an actual MIT license and reports 320B/18B active, but its total weights exceed the owned-host memory limit at 4-bit. **Kimi-K3** has permissive derivative rights with conditional naming/MaaS clauses, but no tokenizer vocab file was found and its 2.8T weights exceed host memory.
- **Qwen3-Coder-Next-Base** is public and small-active, but its exact repo lacked a LICENSE file, and its code-skewed data makes it a secondary teacher.

## What remains uncertain

No public source reviewed supplied comparable raw FineWeb/Wikipedia perplexity or bits-per-byte, calibration/entropy, or owned-host prefill-plus-full-logit throughput for these base checkpoints. The five-model held-out bake-off is therefore the evidence that can change the order. Rank by scoring throughput, held-out bits/byte, projected student mass/tail, and measured quantization impact—not decode tokens per second or instruction benchmarks.

## Public sources

[Qwen3.5 35B-A3B Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base), [Qwen3.5 9B Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base), [Qwen3.5 4B Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [Ling-3.0-flash-base](https://huggingface.co/inclusionAI/Ling-3.0-flash-base), [Nemotron-3.5 Lightning Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16), [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B).
