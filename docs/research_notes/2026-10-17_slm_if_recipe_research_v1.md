# Instruction-Following Recipe Research for Compact Open Models (<=100M) (v1.1)

**Date:** 2026-10-17 (v1.1 spot-check corrections)  
**Scope:** Primary-source web research across published small and sub-billion language models to design a buildable post-training recipe for improving instruction following (IFEval strict prompt accuracy) for <=100M English-only models without code, math, or persona role-play on a 1x RTX 4090 budget (<=6 h).

---

## 1. Executive Decision & Core Finding

### Why Published Tiny Models Hit 45–66% IFEval While General SFT Hits 3–7%
General conversational SFT datasets (e.g., UltraChat, ShareGPT, general Magpie) teach conversational tone and broad topic coverage, but **do not teach strict constraint following**. On IFEval's 541 prompts with strict rule evaluation (e.g., "include exactly 3 paragraphs", "must contain word X at least 2 times", "wrap in JSON format"), general conversational models score 3–7%.

Across every model family that achieves high IFEval scores at small scale (Falcon-H1-Tiny-90M at 55–66%, SmolLM2-135M at 30.7%, LFM2.5-230M at 54–72%, Granite-4.0-H-350M at 49–62%), the high performance is driven by **three specific architectural and data factors**:

1. **Explicit Verifiable-Constraint SFT Data:** Models are trained on specialized datasets whose instructions explicitly mandate checkable formatting, counting, and inclusion rules (`smol-constraints` in SmolTalk, `If-Persona-Sft` in Tülu 3, `AutoIF` in Qwen, `Conifer`). In Tülu 3 ablations (arXiv:2411.15124, Table 10/32), removing all synthetic Persona data (math, code, IF-persona) caused IFEval to collapse from 72.8% to 53.6% (-19.2 pp), confirming the collective impact of persona-driven instruction and constraint datasets.
2. **Preference Tuning (DPO / RLVR) with Verification:** A subsequent 1-epoch DPO or RLVR phase boosts IFEval by 10 to 15+ percentage points over SFT alone (e.g., Falcon-H1-Tiny IFEval jumped from 50.11% to 66.08% via DPO; SmolLM2 gained substantially from UltraFeedback DPO). Running DPO for >1 epoch on tiny models degrades general reasoning and causes reward over-optimization.
3. **Brevity & EOS Regularization:** Tiny models without strict length regularization suffer from catastrophic run-on generations (e.g., Falcon-H1-Tiny median 480 tokens with 34/120 responses capped at 768 tokens in our benchmark). High-performing compact models enforce length caps during SFT (SmolLM2 filters `smol-magpie-ultra` to concise conversations; DPO limits `max_length: 1024`), or penalize missing EOS (Tülu 3 RLVR applies a **-10 non-EOS penalty**). For our <=100M N64 target, assistant turns must be truncated at a sentence boundary within **96 tokens with a clean EOS**, matching our verified c96 concise-SFT baseline (98–100% clean EOS, median 58–65 tokens).

### Adopted Target Recipe Summary
- **Stage 1 (SFT):** 2 epochs on a clean, curated mix consisting of our core factual/concise English pairs (~20k examples) blended with filtered verifiable constraints from `smol-constraints` and `If-Persona-Sft` (~30k examples). Target token budget: ~15M tokens. Training time: ~12 minutes on 1x RTX 4090. Max response length capped at 96 tokens with sentence-boundary truncation and clean EOS.
- **Stage 2 (DPO):** 1 epoch of DPO using paired verifiable constraint outcomes (chosen = constraint satisfied with clean EOS; rejected = constraint violated, truncated, or non-EOS run-on) using cosine decay, learning rate 1e-6, beta 0.5, sequence length capped at 512 tokens. Target token budget: ~10M tokens. Training time: ~18 minutes on 1x RTX 4090.
- **DPO Pair Construction:** Neither top dataset includes rejected responses out-of-the-box. DPO pairs are constructed by mining failure outputs from our base/SFT checkpoint evaluated against the constraint prompts, or by synthetic corruption (violating word counts or removing EOS).
- **Compute vs. Generation Disambiguation:** The **<30 minutes** budget applies strictly to **training on 1x RTX 4090** (~12 min SFT + ~18 min DPO). Generating 20k pairs from scratch using our local CPU teacher (measured throughput 266–440 answers/h; `lane_m_models_quality.md`) would require **~50–100 hours**. Therefore, adopting existing open permissive datasets with offline rule filtering is required to stay within immediate compute bounds.
- **Contamination Guard:** Every adopted dataset must pass our strict project rule: **no n-gram overlap with any of the 541 IFEval prompts** (any shared n-gram window beyond generic instructional boilerplate is a hard fail).

---

## 2. Per-Model Primary-Source Survey

*Rule: Every claim carries a primary source link. If a number or hyperparameter is not explicitly stated in the primary source, it is marked as "not stated".*

### 2.1 Falcon-H1(-Tiny) & Falcon 3

| Attribute | Falcon-H1-Tiny-90M-Instruct | Falcon3-1B-Instruct | Primary Sources |
|---|---|---|---|
| **Architecture** | Hybrid Transformer-Mamba (90M params, context length not stated on HF card) | Transformer (1B params, 8K context) | [HF Falcon-H1-Tiny Card](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct), [Falcon3 Blog](https://huggingface.co/blog/falcon3) |
| **License** | Falcon-LLM License | Falcon-LLM License | [HF Falcon-H1-Tiny Card](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct) |
| **Post-Training Stages** | Curriculum SFT (10 GT duration, lr 256e-4) -> DPO (1 epoch, lr 1e-6 or 3e-6, cosine decay). Also explored Anti-curriculum (25% SFT data injected into 800 GT pre-training, ~100x repeats of Tulu3). | SFT -> Alignment (DPO) | [Falcon-H1-Tiny Technical Space](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/tiny-h1-sft.mdx), [Falcon-H1 Paper (arXiv:2507.22448)](https://arxiv.org/abs/2507.22448) |
| **Data Sizes** | SFT mix size: ~2 GT (~2 billion tokens). SFT training swept 1GT–32GT, selected 10GT (~5 epochs). DPO: 1 epoch (exact example count not stated). | not stated | [tiny-h1-sft.mdx](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/tiny-h1-sft.mdx) |
| **Constraint Datasets** | SFT mix includes sources like 'Tulu3' (explicitly cited). Exact names of internal DPO pairs not stated. | not stated | [data-strategy2.mdx](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/data-strategy2.mdx) |
| **IFEval Benchmark** | Base: 30.07% / 32.45%. SFT: 40.77% / 50.11%. Post-DPO: 53.47% (Curriculum) / **66.08%** (Anti-Curriculum SFT pretrain + DPO). Falcon3-1B: 54.4%. | 54.4% | [tiny-h1-sft.mdx](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/tiny-h1-sft.mdx), [Falcon3 Blog](https://huggingface.co/blog/falcon3) |
| **Brevity & EOS** | Not length-penalized in DPO; prone to severe verbosity (median 480 tokens, 34/120 length-capped at 768 tokens in Tensor64 host audit). | not stated | [Tensor64 Addendum](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-15_published_slm_ifeval_three_model_addendum_v1.md) |
| **4090 Transferability** | 90M architecture runs extremely fast on GPU; training hours on 4090 not stated in mdx. Bounded 15M–25M token SFT + DPO fits in <30 min training on 1x4090. | Requires pruning/distillation for sub-100M. | [tiny-h1-sft.mdx](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/tiny-h1-sft.mdx) |

---

### 2.2 Liquid AI LFM2 / LFM2.5

| Attribute | LFM2.5-230M | LFM2.5-1.2B-Instruct | Primary Sources |
|---|---|---|---|
| **Architecture** | Hybrid Gated Short-Convolution (LIV) + GQA Attention (230M params, 32K context) | Hybrid Gated Short-Convolution + GQA (1.2B params, 32K context) | [HF LFM2.5-230M Card](https://huggingface.co/LiquidAI/LFM2.5-230M), [HF LFM2.5-1.2B Card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) |
| **License** | lfm1.0 | lfm1.0 | [HF LFM2.5-230M Card](https://huggingface.co/LiquidAI/LFM2.5-230M) |
| **Post-Training Stages** | Distilled from LFM2.5-350M, multi-stage reinforcement learning. | SFT -> Length-normalized preference tuning / DPO -> Multi-stage RL (GRPO). | [HF LFM2.5-230M Card](https://huggingface.co/LiquidAI/LFM2.5-230M), [LFM2 Technical Report (arXiv:2511.23404)](https://arxiv.org/abs/2511.23404), [LFM Cookbook](https://github.com/Liquid4All/cookbook) |
| **Data Sizes** | Pretraining: 19T tokens. SFT & RL token/example counts: not stated. | Pretraining: 28T tokens. SFT & DPO token/example counts: not stated. | [Liquid AI Blog](https://www.liquid.ai/blog/introducing-lfm2-5), [LFM2.5-230M Blog](https://www.liquid.ai/blog/lfm2-5-230m) |
| **Constraint Datasets** | Curated instruction-following and tool use; publishes GRPO notebook for verifiable tasks. Proprietary dataset names: not stated. | Proprietary dataset names: not stated. Compatible with TRL / Unsloth fine-tuning. | [LFM2.5 GRPO Cookbook](https://colab.research.google.com/github/Liquid4All/cookbook/blob/main/finetuning/notebooks/grpo_for_verifiable_tasks.ipynb) |
| **IFEval Benchmark** | **71.71%** (average across strict/loose prompt/instruction on HF card); 54.17% strict prompt in Tensor64 120-subset. | **86.23%** (average across strict/loose prompt/instruction). | [HF LFM2.5-230M Card](https://huggingface.co/LiquidAI/LFM2.5-230M), [HF LFM2.5-1.2B Card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) |
| **Brevity & EOS** | Short-horizon RL and length-normalized preference tuning ensure concise outputs (median 153 tokens, 20/120 capped at 768 in Tensor64 audit). | Length-normalized preference tuning. | [Tensor64 Addendum](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-15_published_slm_ifeval_three_model_addendum_v1.md) |
| **4090 Transferability** | Hybrid convolution-attention backbones require custom CUDA kernels or unrolled convs; LoRA / full SFT supported in TRL/Unsloth in <1 GB VRAM. | Larger than target scope (1.2B). | [HF LFM2.5-230M Card](https://huggingface.co/LiquidAI/LFM2.5-230M) |

---

### 2.3 IBM Granite 4.0 / 3.0

| Attribute | Granite 4.0-H-350M | Granite 3.0-8B-Instruct | Primary Sources |
|---|---|---|---|
| **Architecture** | Hybrid Mamba2-Transformer (340M params, 32K context) | Dense Transformer (2B, 8B) & MoE (1B, 3B) | [HF Granite 4.0-H-350M Card](https://huggingface.co/ibm-granite/granite-4.0-h-350m), [Granite 3.0 Repo](https://github.com/ibm-granite/granite-3.0-language-models) |
| **License** | Apache 2.0 | Apache 2.0 | [HF Granite 4.0-H-350M Card](https://huggingface.co/ibm-granite/granite-4.0-h-350m) |
| **Post-Training Stages** | Supervised fine-tuning, reinforcement learning, and model merging (exact stage ordering and algorithms not stated in 4.0 model card). | Curriculum SFT -> PPO -> Best-of-N -> BRAIn -> Model Merging. | [HF Granite 4.0 Card](https://huggingface.co/ibm-granite/granite-4.0-h-350m), [Granite 3.0 Technical Report](https://github.com/ibm-granite/granite-3.0-language-models/blob/main/paper.pdf) |
| **Data Sizes** | SFT comprised of permissive open datasets, internal synthetic data, and human curation. Exact token counts: not stated. | Pretraining: 10T–12T tokens. SFT token counts: not stated. | [Granite 4.0 Model Card](https://huggingface.co/ibm-granite/granite-4.0-h-350m) |
| **Constraint Datasets** | Synthetic data targeting specific capabilities (including instruction following and tool calling); HelpSteer2, permissive public data. | Permissive public data + synthetic alignment datasets. | [Granite 4.0 Model Card](https://huggingface.co/ibm-granite/granite-4.0-h-350m) |
| **IFEval Benchmark** | **Instruct Strict: 61.63%**, Prompt Strict: 49.17%, Average: 55.4% (official HF card); 45.83% strict prompt in Tensor64 120-subset. | 79.61% (Granite 4.0-1B). | [HF Granite 4.0-H-350M Card](https://huggingface.co/ibm-granite/granite-4.0-h-350m), [Tensor64 Addendum](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-15_published_slm_ifeval_three_model_addendum_v1.md) |
| **Brevity & EOS** | Highly concise: median 78 tokens, only 10/120 capped at 768 tokens in Tensor64 audit. | Best-of-N and PPO penalize verbosity. | [Tensor64 Addendum](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-15_published_slm_ifeval_three_model_addendum_v1.md) |
| **4090 Transferability** | Mamba2 hybrid requires specialized scan kernels. SFT recipe (curriculum + alignment) easily fits 1x4090. | 8B exceeds 100M parameter limit. | [Granite 4.0 Model Card](https://huggingface.co/ibm-granite/granite-4.0-h-350m) |

---

### 2.4 SmolLM2 / SmolLM3 (SmolTalk)

| Attribute | SmolLM2-135M-Instruct | SmolTalk / smol-smoltalk Dataset | Primary Sources |
|---|---|---|---|
| **Architecture** | Dense Transformer (135M params, 8K context) | Post-training dataset suite (1M samples total; 460k in smol-smoltalk) | [SmolLM2 Paper (arXiv:2502.02737)](https://arxiv.org/abs/2502.02737), [HF smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) |
| **License** | Apache 2.0 | Apache 2.0 | [HF smol-smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) |
| **Post-Training Stages** | Stage 1 SFT on `smol-smoltalk` (2 epochs, lr 1.0e-3, cosine decay, max seq len 8192) -> Stage 2 DPO on `UltraFeedback` (2 epochs, lr 1.0e-6, beta 0.5, max len 1024). | Designed specifically for SFT and DPO alignment of models <1B. | [SmolLM2 Alignment Handbook Recipes](https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm2), [smol-smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) |
| **Data Sizes** | `smol-smoltalk`: 460,341 train examples, 24,229 test examples (download size: 971 MB). `smol-constraints`: 36,200 examples. DPO `UltraFeedback`: ~60k pairs. | SmolTalk (full): 1M examples. `smol-constraints`: 36.2k examples. | [HF smol-smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), [HF smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) |
| **Constraint Datasets** | **`smol-constraints`** (36,200 samples): word/sentence counts, forbidden words, required words. License: **Apache 2.0**. Decontaminated against IFEval (per card). Teacher model: not stated on card. | Synthetic generation via distilabel; teacher model for smol-constraints not stated on card. | [HF smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) |
| **IFEval Benchmark** | Base: 18.4%. Instruct: 30.69% in Falcon-H1 report. Prone to length-capping if unconstrained (39/81 capped at 768 tokens in Tensor64 audit). | Fine-tuning Mistral-7B on SmolTalk boosted IFEval significantly. | [tiny-h1-sft.mdx](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/tiny-h1-sft.mdx), [HF smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) |
| **Brevity & EOS** | Smol-smoltalk curates concise conversations; DPO limits `max_length: 1024`, `max_prompt_length: 512`. | Explicitly filters out long multi-turn chats for models <1B. | [HF smol-smoltalk Card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), [recipes/smollm2/dpo](https://raw.githubusercontent.com/huggingface/alignment-handbook/main/recipes/smollm2/dpo/config_smol.yaml) |
| **4090 Transferability** | 100% transferable. 460k examples for 2 epochs on 90M model takes ~2 hours training on 1x4090. A filtered 36k subset takes ~10 minutes. | Apache 2.0; immediately usable. | [recipes/smollm2](https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm2) |

---

### 2.5 Qwen3-0.6B & Qwen2.5-0.5B

| Attribute | Qwen2.5-0.5B-Instruct | Qwen3-0.6B | Primary Sources |
|---|---|---|---|
| **Architecture** | Dense Transformer (490M params, 32K context) | Dense Transformer (600M params, 440M non-embed, 32K context) | [Qwen2.5 Report (arXiv:2412.15115)](https://arxiv.org/abs/2412.15115), [Qwen3 Report (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388) |
| **License** | Apache 2.0 | Apache 2.0 | [Qwen2.5 Report](https://arxiv.org/abs/2412.15115) |
| **Post-Training Stages** | SFT (>1M samples) -> Offline RL (DPO) -> Online RL (GRPO). | Strong-to-weak knowledge distillation from Qwen3-32B/235B -> SFT -> RLHF. | [Qwen2.5 Report (arXiv:2412.15115)](https://arxiv.org/abs/2412.15115), [Qwen3 Report (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388) |
| **Data Sizes** | SFT: >1,000,000 samples. Logical reasoning: 70,000 queries. DPO/GRPO: not stated. | Distillation data tokens: not stated. Supports thinking/non-thinking modes. | [Qwen2.5 Report (arXiv:2412.15115)](https://arxiv.org/abs/2412.15115) |
| **Constraint Datasets** | Internal complex instruction-following datasets; framework developed into **`AutoIF`** (`Post-training-Data-Flywheel/AutoIF-instruct-61k`). | Distilled reasoning traces and verifiable constraint prompts. | [AutoIF Paper (arXiv:2406.13542)](https://arxiv.org/abs/2406.13542), [QwenLM/AutoIF](https://github.com/QwenLM/AutoIF) |
| **IFEval Benchmark** | **52.1%** strict prompt accuracy (up from 20.0% on Qwen2-0.5B). | High performance on IFEval and Arena-Hard via thinking mode. | [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) |
| **Brevity & EOS** | GRPO online RL explicitly penalizes rambling and rewards conciseness and formatting obedience. | Dual mode: concise non-thinking mode vs. extended thinking mode. | [Qwen2.5 Report](https://arxiv.org/abs/2412.15115), [Qwen3 Report](https://arxiv.org/abs/2505.09388) |
| **4090 Transferability** | Full 1M-sample SFT exceeds 6h budget on 1x4090; however, AutoIF 61k subset fits in ~20 minutes training. | Distillation from local Qwen 32B/72B teacher is feasible. | [AutoIF Paper](https://arxiv.org/abs/2406.13542) |

---

### 2.6 Gemma 3 270M & Gemma 2

| Attribute | Gemma 3 270M | Gemma 2 2B | Primary Sources |
|---|---|---|---|
| **Architecture** | Dense Transformer (270M total: ~170M embedding, ~100M transformer blocks, 256K vocab) | Dense Transformer (2.6B params, 8K context) | [Gemma 3 Report (arXiv:2503.19786)](https://arxiv.org/abs/2503.19786), [Gemma 2 Report (arXiv:2408.00118)](https://arxiv.org/abs/2408.00118) |
| **License** | Gemma Terms of Use | Gemma Terms of Use | [Gemma 3 Report](https://arxiv.org/abs/2503.19786) |
| **Post-Training Stages** | Knowledge Distillation from frontier Gemini models -> SFT -> RLHF. | Knowledge Distillation during pre-training & post-training -> SFT -> RLHF -> Model Merging (Warp). | [Gemma 3 Report (arXiv:2503.19786)](https://arxiv.org/abs/2503.19786), [Gemma 2 Report (arXiv:2408.00118)](https://arxiv.org/abs/2408.00118) |
| **Data Sizes** | Proprietary teacher distillation data sizes: not stated. | Post-training tokens and example counts: not stated. | [Gemma 3 Report](https://arxiv.org/abs/2503.19786) |
| **Constraint Datasets** | Synthetic instruction-following pairs with verified rule adherence distilled from Gemini. Names: not stated. | Distilled preference pairs and safety/compliance datasets. | [Gemma 3 Report](https://arxiv.org/abs/2503.19786) |
| **IFEval Benchmark** | **51.2%** official report (Falcon-H1 internal evaluation reported 27.44%). | 52.4% (Gemma 2 2B). | [Gemma 3 Report](https://arxiv.org/abs/2503.19786), [tiny-h1-sft.mdx](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/tiny-h1-sft.mdx) |
| **Brevity & EOS** | RLHF alignment rewards concise instruction satisfaction and penalizes truncation. | SFT prompt filtering removes verbose run-ons. | [Gemma 2 Report](https://arxiv.org/abs/2408.00118) |
| **4090 Transferability** | Huge 256K vocabulary consumes 170M params (63% of weights); unsuitable for <=100M N64 models with 32K/49K vocab. Distillation concept transfers directly. | Models >2B exceed parameter targets. | [Gemma 3 Report](https://arxiv.org/abs/2503.19786) |

---

### 2.7 Ai2 Tülu 3 / OLMo 2

| Attribute | Tülu 3 (8B / 70B) | OLMo 2 | Primary Sources |
|---|---|---|---|
| **Architecture** | Llama-3 based fine-tunes (8B, 70B, 4096 context) | Open LMs by Ai2 (7B, 13B) | [Tülu 3 Paper (arXiv:2411.15124)](https://arxiv.org/abs/2411.15124), [Ai2 Open-Instruct](https://github.com/allenai/open-instruct) |
| **License** | OpenRAIL-M / Apache 2.0 | Apache 2.0 | [Ai2 Open-Instruct](https://github.com/allenai/open-instruct) |
| **Post-Training Stages** | Stage 1 SFT (~940k mix, 2 epochs, batch 128, seq 4096, lr 5e-6) -> Stage 2 DPO (Tülu 3 preference mix) -> Stage 3 RLVR (PPO with ground-truth verifiers on IFEval, GSM8K, MATH). | SFT -> DPO -> RLVR using Tülu 3 pipeline. | [Tülu 3 Paper (arXiv:2411.15124)](https://arxiv.org/abs/2411.15124) |
| **Data Sizes** | SFT: 939,344 examples (Table 7). `If-Persona-Sft`: 29,980 examples. DPO mix: 271,409 pairs (Tülu 3 8B mix, Table 15). RLVR: ~30,000 prompts. | Same recipe applied to OLMo 2 base checkpoints. | [Tülu 3 Paper](https://arxiv.org/abs/2411.15124), [tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) |
| **Constraint Datasets** | **`allenai/tulu-3-sft-personas-instruction-following`** (29,980 examples): covers 25 IFEval constraint types. License: **ODC-BY**. In Table 10/32 ablation, removing all Persona datasets (math, code, IF) caused IFEval to drop from 72.8% to 53.6% (-19.2 pp). | Identical data used for OLMo 2 post-training. | [Tülu 3 Paper](https://arxiv.org/abs/2411.15124), [HF tulu-3-sft-personas-instruction-following Card](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) |
| **IFEval Benchmark** | Tülu 3 8B achieves **72.8%** SFT (Table 32) and **82.4%** final prompt-loose (Table 6). | OLMo 2 7B achieves >70% with Tülu 3 post-training. | [Tülu 3 Paper (arXiv:2411.15124)](https://arxiv.org/abs/2411.15124) |
| **Brevity & EOS** | **Strict -10 non-EOS penalty** in RLVR/PPO for any generation not terminating at `<|im_end|>`. Chat template formatting evaluated for trailing whitespace/newlines. | Shared Tülu 3 RLVR penalty mechanics. | [Tülu 3 Paper (arXiv:2411.15124)](https://arxiv.org/abs/2411.15124) |
| **4090 Transferability** | SFT on 30k `If-Persona-Sft` takes ~8 minutes training on 1x4090 for a 90M model. Verifiable reward code is fully open-source in `open-instruct`. | Code and datasets 100% open-source under Apache 2.0 / ODC-BY. | [open-instruct GitHub](https://github.com/allenai/open-instruct) |

---

### 2.8 MiniCPM / MiniCPM 3

| Attribute | MiniCPM-2B | MiniCPM 3 (4B) | Primary Sources |
|---|---|---|---|
| **Architecture** | Dense Transformer (2.4B params, 4K context) | Dense Transformer (4B params, 32K context) | [MiniCPM Report (arXiv:2404.06395)](https://arxiv.org/abs/2404.06395), [HF MiniCPM3-4B Card](https://huggingface.co/openbmb/MiniCPM3-4B) |
| **License** | Apache 2.0 | Apache 2.0 | [OpenBMB GitHub](https://github.com/OpenBMB/MiniCPM) |
| **Post-Training Stages** | SFT (UltraChat + ShareGPT) -> DPO (UltraFeedback). Pioneered WSD (Warmup-Stable-Decay) scheduling. | SFT -> Multi-stage DPO and RLHF. | [MiniCPM Report (arXiv:2404.06395)](https://arxiv.org/abs/2404.06395), [HF MiniCPM-2B Card](https://huggingface.co/openbmb/MiniCPM-2B-dpo-bf16) |
| **Data Sizes** | SFT: ~200k–500k samples (UltraChat subset). DPO: ~60k pairs (UltraFeedback). Exact tokens: not stated. | not stated | [MiniCPM Report (arXiv:2404.06395)](https://arxiv.org/abs/2404.06395) |
| **Constraint Datasets** | UltraFeedback, UltraChat, internal alignment sets. (UltraAlignment suite). | Enhanced UltraFeedback and internal complex instruction sets. | [OpenBMB UltraAlignment](https://github.com/OpenBMB/UltraAlignment) |
| **IFEval Benchmark** | Base MiniCPM had modest IFEval (<45%); MiniCPM 3 achieved >75% with refined multi-stage DPO. | >75% on IFEval (MiniCPM 3). | [HF MiniCPM3-4B Card](https://huggingface.co/openbmb/MiniCPM3-4B) |
| **Brevity & EOS** | DPO on UltraFeedback penalizes low-coherence and run-on completions. | Multi-turn length budgeting. | [MiniCPM Report (arXiv:2404.06395)](https://arxiv.org/abs/2404.06395) |
| **4090 Transferability** | WSD scheduler and DPO recipe are directly applicable to <=100M models. | SFT + DPO scripts fully open in OpenBMB repo. | [OpenBMB GitHub](https://github.com/OpenBMB/MiniCPM) |

---

## 3. Dedicated Verifiable-Constraint Datasets Analysis

| Dataset | Hugging Face ID / Source | Size (Examples) | License | Constraint Coverage | Decontaminated vs IFEval? | Policy Screen Keep-Rate |
|---|---|---|---|---|---|---|
| **`smol-constraints`** | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (config `smol-constraints`) | 36,200 | Apache 2.0 | Sentence count, word count, forbidden words, required word inclusions, paragraph counts. | Card states decontaminated; **requires independent n-gram audit** | not stated (400-row sample: 0 roleplay, 0 refusal, 0 non-English; responses median 77 words, 17% >=150 words) |
| **`If-Persona-Sft`** | [`allenai/tulu-3-sft-personas-instruction-following`](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | 29,980 | ODC-BY | 25 distinct IFEval constraint types (JSON, casing, lists, length, formatting). | **not stated** (not listed in Tülu 3 Table 8 decontaminated sets; full audit required) | not stated (400-row sample: ~13% role-framing like "As a...", median 190 words, 58% >150 words) |
| **`AutoIF-instruct-61k`** | [`Post-training-Data-Flywheel/AutoIF-instruct-61k`](https://huggingface.co/datasets/Post-training-Data-Flywheel/AutoIF-instruct-61k) | 61,492 | Apache 2.0 | Programmatically verified constraints with Python unit test checkers. | not stated; requires full audit | not stated (contains coding/math prompts requiring removal) |
| **`Conifer`** | [`ConiferLM/Conifer`](https://huggingface.co/datasets/ConiferLM/Conifer) | 13,606 | Apache 2.0 | Hard multi-constraint instructions evolved from ShareGPT seeds. | not stated; requires full audit | not stated (contains code/math seeds requiring removal) |

---

## 4. Ranked Build Recipe for Tensor64 (<=100M English Model)

### 4.1 Selected Top Datasets (Passing All Policy Constraints)

1. **Primary Dataset: `HuggingFaceTB/smoltalk` (`smol-constraints` subset)**
   - **Size:** 36,200 raw examples.
   - **License:** Apache 2.0.
   - **Policy Screen:** English only. No code or math. No persona/roleplay. Drop long-response constraints (e.g., 'at least 300 words', 'write 5 paragraphs') that conflict with the <=96-token N64 budget.
   - **Keep-Rate:** not stated (requires execution of the filter script).
   - **Contamination Guard:** Enforce our strict project rule: **no n-gram overlap with any of the 541 IFEval prompts**. Card claims decontamination, but exact matching across the full 541 benchmark prompts is mandatory before ingestion.
2. **Secondary Dataset: `allenai/tulu-3-sft-personas-instruction-following`**
   - **Size:** 29,980 raw examples.
   - **License:** ODC-BY (permissive attribution).
   - **Policy Screen:** Strip persona framing ("As a financial advisor...", "You are an architect...") so prompts become direct, natural user requests. Drop coding, math, and non-English rows. Keep genuine "I am not sure" when a constraint is impossible. Filter out responses that cannot be truncated to <=96 tokens cleanly.
   - **Keep-Rate:** not stated (requires execution of the filter script).
   - **Contamination Guard:** Mandatory audit: this dataset was not in the Tülu 3 paper's Table 8 decontaminated list. Must be screened for zero n-gram overlap against the 541 IFEval prompts.
3. **Tertiary Dataset: Local Verifiable Pairs from AutoIF (`AutoIF-instruct-61k-with-funcs`)**
   - **Size:** 61,492 raw examples (filter top non-code/non-math formatting constraint pairs).
   - **License:** Apache 2.0.
   - **Keep-Rate:** not stated (requires execution of the filter script).
   - **Contamination Guard:** Mandatory zero-overlap screening against IFEval test set before inclusion.

---

### 4.2 Proposed Training Sequence, DPO Pair Construction & Token Budgets

```
Pretrained Base Checkpoint (~90M params)
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: Instruction & Constraint SFT                     │
│  - Data Mix: ~20k Core Factual QA + ~30k Filtered          │
│    Verifiable Constraints (~15M tokens total)               │
│  - Hyperparameters: 2 epochs, batch size 64, lr 3e-4,       │
│    cosine decay, max_seq_length 512, bf16                  │
│  - Length & EOS Control: Assistant turns truncated at       │
│    a sentence boundary within 96 tokens with clean EOS      │
│    (matching verified c96 concise arm: 98–100% clean EOS)   │
│  - GPU Training Time: ~12 minutes on 1x RTX 4090            │
└─────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2: Verifiable-Constraint Preference Tuning (DPO)     │
│  - Data Mix: ~20k Verifiable Pairs (~10M tokens total)      │
│    Chosen: constraint satisfied within 96 tokens + clean EOS│
│    Rejected: constraint violated, truncated, or run-on     │
│  - Hyperparameters: 1 epoch, batch size 32, lr 1e-6,       │
│    beta 0.5, cosine decay, max_seq_length 512              │
│  - GPU Training Time: ~18 minutes on 1x RTX 4090            │
└─────────────────────────────────────────────────────────────┘
           │
           ▼
Final Aligned Checkpoint (IFEval Target: 50–65%, Median Output: <=64 tokens)
```

#### How DPO Pairs Are Built (Addressing Missing Rejections)
Neither `smol-constraints` nor `If-Persona-Sft` contains rejected completions (they are positive SFT pairs). DPO pairs must be constructed via one of two offline mechanisms:
1. **Checkpoint Mining (Recommended):** Evaluate our Stage 1 SFT checkpoint (or base model) on the 20k constraint prompts. When the model fails a constraint (e.g. wrong sentence count, forbidden word present) or fails to emit EOS within 96 tokens, record its output as `rejected` and pair it with the dataset's ground-truth passing output as `chosen`.
2. **Programmatic Corruption:** For ground-truth passing responses, generate a paired `rejected` completion by perturbing the constraint (e.g., duplicating a paragraph to exceed sentence limits, injecting a forbidden word, or appending trailing rambling tokens without EOS).

#### Compute Time vs. Data Generation Time
- **1x RTX 4090 GPU Training Time:** **<30 minutes total** (~12 min for Stage 1 SFT + ~18 min for Stage 2 DPO at ~160k tokens/sec).
- **Teacher Generation Time:** Generating 20k pairs from scratch with our local CPU teacher (measured throughput 266–440 answers/h; `lane_m_models_quality.md`) requires **~50–100 hours**. Using published permissive open datasets with offline programmatic filtering avoids this bottleneck and keeps execution well under the 6-hour limit.

---

### 4.3 Verifiable Constraint Generator (Local Qwen / GLM Teacher)

**Feasibility:** Feasible as an offline synthetic pipeline, but bounded by CPU teacher throughput (~50–100 h for 20k pairs). Recommended for generating small, highly targeted holdout validation sets (e.g. 500–1,000 independent test pairs) or filling niche constraint gaps.

**Generation Pipeline Architecture:**
1. **Rule Engine:** Implement programmatic validators for 15 core IFEval constraint types that are relevant to concise English text:
   - `word_count_range(min_w, max_w)` (filtered to <=60 words)
   - `sentence_count_exact(n)` (filtered to 1–2 sentences)
   - `must_contain_keywords([w1, w2])`
   - `forbidden_words([w1, w2])`
   - `casing_all_caps()`, `casing_no_capitals()`
   - `json_format()`, `bullet_list(n_items)` (1–3 bullets)
   - `start_with(phrase)`, `end_with(phrase)`
2. **Prompt Synthesis:** Prompt local teacher (`Qwen2.5-32B-Instruct` or `GLM-4-9B`) with a structured meta-prompt to produce a natural user prompt asking for a short factual answer, summary, or note, paired with 1 to 2 random constraints sampled from the engine.
3. **Execution Verification (Self-Play Rejection Sampling):**
   - The teacher generates candidate responses.
   - The Python rule engine executes against the generated response.
   - If the response **passes all constraints and terminates cleanly <=96 tokens**: save as `chosen`.
   - If the response **fails a constraint, exceeds 96 tokens, or omits EOS**: save as `rejected` for DPO.
4. **Contamination Guard:** Before admitting any synthesized or external prompt into the training corpus, compute n-gram overlap against all 541 prompts in the official IFEval benchmark (`google-research/instruction_following_eval`). Enforce our strict rule: **no n-gram overlap with any of the 541 IFEval prompts**.

---

## 5. Summary of Primary Citations

1. **SmolLM2 / SmolTalk:** Allal et al., *"SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model"*, [arXiv:2502.02737](https://arxiv.org/abs/2502.02737); Hugging Face datasets: [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) and [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk); recipes: [`huggingface/alignment-handbook`](https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm2).
2. **Ai2 Tülu 3:** Lambert et al., *"Tülu 3: Pushing Frontiers in Open Language Model Post-Training"*, [arXiv:2411.15124](https://arxiv.org/abs/2411.15124); dataset: [`allenai/tulu-3-sft-personas-instruction-following`](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following); codebase: [`allenai/open-instruct`](https://github.com/allenai/open-instruct).
3. **Falcon-H1-Tiny & Falcon3:** Zuo et al., *"Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance"*, [arXiv:2507.22448](https://arxiv.org/abs/2507.22448); TII Falcon-H1-Tiny Blogpost & Training Chapter: [`tiiuae/tiny-h1-blogpost`](https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost/raw/main/app/src/content/chapters/demo/tiny-h1-sft.mdx); model card: [`tiiuae/Falcon-H1-Tiny-90M-Instruct`](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct); Falcon3 Release: [Hugging Face Blog](https://huggingface.co/blog/falcon3).
4. **Liquid AI LFM2.5:** Liquid AI, *"LFM2 Technical Report"*, [arXiv:2511.23404](https://arxiv.org/abs/2511.23404); model cards: [`LiquidAI/LFM2.5-230M`](https://huggingface.co/LiquidAI/LFM2.5-230M) and [`LiquidAI/LFM2.5-1.2B-Instruct`](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct); blog: [Liquid AI Blog](https://www.liquid.ai/blog/lfm2-5-230m).
5. **IBM Granite 4.0 / 3.0:** Granite Team, *"Granite 4.0 Nano Model Card"*, [`ibm-granite/granite-4.0-h-350m`](https://huggingface.co/ibm-granite/granite-4.0-h-350m); Granite Team, *"Granite 3.0 Language Models"*, [GitHub Technical Report](https://github.com/ibm-granite/granite-3.0-language-models/blob/main/paper.pdf).
6. **Qwen2.5 / Qwen3 / AutoIF:** Qwen Team, *"Qwen2.5 Technical Report"*, [arXiv:2412.15115](https://arxiv.org/abs/2412.15115); Yang et al., *"Qwen3 Technical Report"*, [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); Dong et al., *"Self-play with Execution Feedback: Improving Instruction-following Capabilities of Large Language Models"* (AutoIF), [arXiv:2406.13542](https://arxiv.org/abs/2406.13542); dataset: [`Post-training-Data-Flywheel/AutoIF-instruct-61k`](https://huggingface.co/datasets/Post-training-Data-Flywheel/AutoIF-instruct-61k).
7. **Google Gemma 3 / Gemma 2:** Gemma Team, *"Gemma 3 Technical Report"*, [arXiv:2503.19786](https://arxiv.org/abs/2503.19786); Gemma Team, *"Gemma 2: Improving Open Language Models via Two-Stage Knowledge Distillation"*, [arXiv:2408.00118](https://arxiv.org/abs/2408.00118).
8. **MiniCPM:** Hu et al., *"MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies"*, [arXiv:2404.06395](https://arxiv.org/abs/2404.06395); OpenBMB repo: [`OpenBMB/MiniCPM`](https://github.com/OpenBMB/MiniCPM).
9. **Conifer:** Sun et al., *"Conifer: Improving Complex Constrained Instruction-Following Ability of Large Language Models"*, [arXiv:2404.02823](https://arxiv.org/abs/2404.02823); dataset: [`ConiferLM/Conifer`](https://huggingface.co/datasets/ConiferLM/Conifer).
10. **IFEval Official Benchmark:** Zhou et al., *"Instruction-Following Evaluation for Large Language Models"*, [arXiv:2311.07911](https://arxiv.org/abs/2311.07911); official repo: [`google-research/instruction_following_eval`](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
