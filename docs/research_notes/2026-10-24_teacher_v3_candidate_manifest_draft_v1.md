# v3 teacher candidate manifest draft v1

- **Fetched:** 1:13 PM PDT, 2026-10-24
- **Scope:** Public Hugging Face metadata only. No model weights were downloaded.

The paired [JSON manifest](2026-10-24_teacher_v3_candidate_manifest_draft_v1.json) contains the full 40-character main revision observed for each model, API timestamps, license metadata, card stage and parameter claims, architecture classes, full tokenizer/config SHA-256 values, safetensors file names and byte sizes from the pinned API tree, source URLs for each field group, and linked official quant artifacts. Unknown values are recorded as MISSING.

## Candidates

| Hugging Face model | Stage | Config architecture class | Card parameter claims | Safetensors |
|---|---|---|---|---:|
| [Qwen/Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422) | base | qwen3_5_moe · Qwen3_5MoeForConditionalGeneration | 35B total / 3B active | 14 shards |
| [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16/tree/434456c9a6753f29d24e23c95d622aaf17111b3b) | base | nemotron_h · NemotronHForCausalLM | 30B total / 3B active | 14 shards |
| [google/gemma-4-26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B/tree/24548b62aa021d562695c04aaf7758a1ea47990b) | base | gemma4 · Gemma4ForConditionalGeneration | 25.2B total / 3.8B active | 2 shards |
| [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | it | gemma4 · Gemma4ForConditionalGeneration | 25.2B total / 3.8B active | 2 shards |
| [LiquidAI/LFM2.5-8B-A1B-Base](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base/tree/6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8) | base | lfm2_moe · Lfm2MoeForCausalLM | 8.3B total / 1.5B active | 1 shard |
| [allenai/Olmo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-7B/tree/4f1cc566f9fdf3ce68da2ab6a788a83d89896dcf) | base | olmo_hybrid · OlmoHybridForCausalLM | total / active: MISSING; card title says “7B” | 1 shard |
| [Qwen/Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base/tree/68c46c4b3498877f3ef123c856ecfde50c39f404) | base | qwen3_5 · Qwen3_5ForConditionalGeneration | 9B total / active: MISSING | 4 shards |

The JSON stores full revisions, dates, and hashes. It also records each card’s architecture description, exact license card link, all safetensors shard sizes, and source URLs. Qwen 9B’s card says “pre-trained-only” in its repository note but also lists “Pre-training & Post-training” in the Model Overview; that wording conflict is retained on its row. For Olmo, “7B” is preserved as the card’s nominal title label while the exact total and active counts remain MISSING.

## Quant artifacts and revision check

- Nemotron’s card links the official [NVFP4 optimized-inference repository](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4).
- LFM2.5’s card links the official [GGUF repository](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF).
- No GGUF/quant files were found in the seven pinned repo trees. Olmo’s card includes a bitsandbytes 8-bit loading example; it does not list a separate quantized model repository.
- Nemotron’s main commit-history API returned seven commits and includes full revision 434456c9a6753f29d24e23c95d622aaf17111b3b, matching the requested 434456c9… prefix.

## Method and sources

For each candidate, the Hugging Face model-info API was queried at main; the returned SHA was used to fetch the card, config.json, tokenizer file, and recursive repo tree. The JSON provides source URLs by field group, including the API endpoints, pinned raw files, and pinned tree. The official [Hugging Face Hub API reference](https://huggingface.co/docs/hub/en/api) describes the model-info, tree, and commit-list endpoints used here.

Only tokenizer.json was selected for each row and hashed with zhash; config.json was hashed separately. Safetensors files were not downloaded or hashed. The linked GGUF/NVFP4 repositories were recorded from the candidate cards; their files were not fetched.
