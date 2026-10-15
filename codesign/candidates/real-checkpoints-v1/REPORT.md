# Published checkpoint simulation: initial transfer rooflines (2026-10-15)

All parameter counts originate in the published checkpoint's Hugging Face safetensors metadata, with commit SHA and config snapshot pinned.
Model checkpoint parameters are real; G64 packed sizes are **hypothetical quantizations** of those checkpoints, NOT validated INT4/INT2 conversions.
No weights are downloaded or trained by this script. Local Falcon pack and SmolLM2 safetensors exist separately.
Times below are **PI-transfer-only conditional lower bounds** for loading all per-token weights using a single streaming pass.
They are NOT full-token latency, not scheduler output and not proof of numerical viability. CPU, RSP, KV, Mamba, conv, gating, head,
prefill, unmeasured dispatch, DMA access behavior, cartridge bank switching and real weight quantization can all raise latency.
Source checkpoint architecture may allow different residency/weight reuse. Restricted config or MoE must not get a false point estimate.

| Published checkpoint | Params | Type | INT4 G64 pack MiB* | Flat 64 MiB? | Full-stream PI floor at 14.763 MB/s | Status |
|---|---:|---|---:|:---:|---:|---|
| [tiiuae/Falcon-H1-Tiny-90M-Instruct](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/tree/e6389502a0b12cd8da894b395ba5bf7436873b16) | 91.1M | falcon_h1 | 48.9 | yes | 3.47 s | checkpoint_config_screened |
| [EleutherAI/pythia-70m](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) | 95.6M | gpt_neox | 51.3 | yes | 2.66 s | checkpoint_config_screened |
| [state-spaces/mamba-130m-hf](https://huggingface.co/state-spaces/mamba-130m-hf/tree/1e76775f628fbf1350fbe4dbb3d971ba64af25a1) | 129.1M | mamba | 69.3 | no | 4.92 s | checkpoint_config_screened |
| [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | 134.5M | llama | 72.2 | no | 5.12 s | checkpoint_config_screened |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | 134.5M | llama | 72.2 | no | 5.12 s | checkpoint_config_screened |
| [facebook/MobileLLM-R1.5-140M](https://huggingface.co/facebook/MobileLLM-R1.5-140M/tree/b3fcd0d55336c709a0a68142fa35905bda79af94) | 140.2M | restricted_config | 75.2 | no | n/a | pinned_metadata_only_no_per_token_prediction |
| [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m/tree/50f5173d932e8e61f858120bcb800b97af589f46) | 212.7M | gpt_neox | 114.1 | no | 6.63 s | checkpoint_config_screened |
| [LiquidAI/LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45) | 229.7M | lfm2 | 123.2 | no | 8.75 s | checkpoint_config_screened |
| [LiquidAI/LFM2.5-230M-Base](https://huggingface.co/LiquidAI/LFM2.5-230M-Base/tree/9d2be5519834990d30996f878b6771cccbd24f2c) | 229.7M | lfm2 | 123.2 | no | 8.75 s | checkpoint_config_screened |
| [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m/tree/9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1) | 268.1M | restricted_config | 143.8 | no | n/a | pinned_metadata_only_no_per_token_prediction |
| [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it/tree/ac82b4e820549b854eebf28ce6dedaf9fdfa17b3) | 268.1M | restricted_config | 143.8 | no | n/a | pinned_metadata_only_no_per_token_prediction |
| [apple/OpenELM-270M](https://huggingface.co/apple/OpenELM-270M/tree/e2b9003235d55a404567faf06e74883081c65e65) | 271.5M | openelm | 145.7 | no | 10.35 s | checkpoint_config_screened |
| [ibm-granite/granite-4.0-h-350m](https://huggingface.co/ibm-granite/granite-4.0-h-350m/tree/3b17b717b8f2f5d305b0a92c1491e239aeda19c8) | 340.3M | granitemoehybrid | 182.6 | no | 12.97 s | checkpoint_config_screened |
| [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2) | 352.4M | granitemoehybrid | 189.0 | no | 13.43 s | checkpoint_config_screened |
| [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9e6c6ccf47cd318696e137d381a7ded8fe4df09f) | 354.5M | lfm2 | 190.2 | no | 13.51 s | checkpoint_config_screened |
| [LiquidAI/LFM2.5-350M-Base](https://huggingface.co/LiquidAI/LFM2.5-350M-Base/tree/9960764e30892e01f29a6dc23df2533fcd8bd5ae) | 354.5M | lfm2 | 190.2 | no | 13.51 s | checkpoint_config_screened |
| [facebook/MobileLLM-R1.5-360M](https://huggingface.co/facebook/MobileLLM-R1.5-360M/tree/b8a298b98305a657651dc2d9f5899fd18b86abd3) | 359.4M | restricted_config | 192.8 | no | n/a | pinned_metadata_only_no_per_token_prediction |
| [facebook/MobileMoE-S-QAT](https://huggingface.co/facebook/MobileMoE-S-QAT/tree/afda132cad380ac47da5ef055f186884d1c12f65) | 671.6M | restricted_config | 360.3 | no | n/a | unresolved_sparse_experts |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | 751.6M | qwen3 | 403.2 | no | 28.64 s | checkpoint_config_screened |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 873.4M | qwen3_5 | 468.5 | no | 33.28 s | checkpoint_config_screened |
| [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) | 873.4M | qwen3_5 | 468.5 | no | 33.28 s | checkpoint_config_screened |
| [facebook/MobileMoE-S-Base](https://huggingface.co/facebook/MobileMoE-S-Base/tree/23b6f610d688b3448705d2027ae716da0bb40d72) | 1263.4M | restricted_config | 677.7 | no | n/a | unresolved_sparse_experts |
| [facebook/MobileMoE-S-SFT](https://huggingface.co/facebook/MobileMoE-S-SFT/tree/4decae01abfeaf46046b8774fdc4404b3e33a3a4) | 1263.4M | restricted_config | 677.7 | no | n/a | unresolved_sparse_experts |

*INT4 affine G64 assumes 32 code bytes plus 2 BF16 scale and 2 BF16 bias bytes per 64 weights. Conversion and padded shapes can increase bytes.
The 4MiB-residency optimistic counterfactual and INT2 scenarios are retained in results.json; neither is presented as tested.

## Actual Falcon reference, separate from model-agnostic estimates

Historical Falcon-H1 90M packed file from this repository is 52,104,960 bytes (if present).
The October 3 Ares K=21 scenario logged 47,999,008 issued bytes/token at step 10; this is a guest-model observation
and is not an independent physical N64 throughput measurement.
If an identical 47,999,008 bytes were transferred by the physical SC64 at 14.763 decimal MB/s,
the PI-only floor would be 3.25 s, or 4.01 s at the older rate.
No independent full-Falcon physical decode time or validated whole-model prediction is asserted.

## What remains to turn these into real decoder simulations

1. Map pinned safetensors tensor names, shapes, tied-head and active-vs-inactive tensors to Tensor64 operations; verify the exact packed weight bytes.
2. Lower to existing model_candidate manifest / Timeloop / Chakra representation, tracking unsupported ops and missing kernels explicitly.
3. Measure the real Falcon H1 Mamba, attention, epilogue and streaming schedule on hardware, then freeze a timing prediction for a second published checkpoint.
4. Compare physical-vs-predicted stage latency; do not transfer the +2.9% synthetic-decoder result to published models.
