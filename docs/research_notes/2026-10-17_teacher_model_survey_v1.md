# Teacher model survey for concise English SFT and sequence KD

**Survey date:** 2026-10-17
**Scope:** local teacher candidates for short, source-grounded English answers and rewriting existing SFT rows. Target outputs should be concise, normally no more than 96 tokens under the student tokenizer, should preserve the requested task format, and should avoid code, math, refusals, and safety moralizing. Honest uncertainty is acceptable.

## Recommendation

Use a small/large pair for the first matched pilot, with a third checkpoint as the quality-speed fallback:

| Rank and role | Exact Hugging Face checkpoint | Quantization and placement | Evidence and throughput basis | 100M output-token time |
|---|---|---|---|---|
| 1. Throughput teacher | Qwen/Qwen3.5-4B | BF16; one RTX 4090 (Ada) | A dated vLLM 0.17.0 RTX 4090 run measured 635 tok/s at concurrency 8, 1,150 at 16, 1,955 at 32, and 2,954 at 64. It used a 16-token prompt and 128-token output. Qwen reports IFEval 89.8 for the 4B model. [S5, S15] | Plan on **24–56 hours** at an effective 500–1,150 output tok/s. The short-prompt benchmark converts to 24.2 hours at concurrency 16 and 9.4 hours at its concurrency-64 peak; real prompts, filtering, and retries reduce effective throughput. |
| 2. Quality teacher / judge | Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 | Official GPTQ INT4 / WNA16; two NVLink-connected RTX 3090s (Ampere), TP=2 | The underlying 35B MoE has 3B active parameters. Qwen reports IFEval 91.9, IFBench 70.2, and MultiChallenge 60.0. An independent April 2026 run reports 156.3 generation tok/s for Qwen3.5-35B-A3B with vLLM GPTQ-Marlin on 2×3090; its batch shape is not specified. [S7, S8, S16] | Use **about 180 hours** at the reported 156 tok/s. For capacity planning, allow **93–232 hours** at an estimated 120–300 aggregate tok/s; the upper rate is an unverified batching projection, not a measurement on this exact checkpoint. |
| 3. Alternate balanced teacher | Qwen/Qwen3.5-9B | BF16; one RTX 4090 (Ada), low context | An independent vLLM 0.17.0 run measured 217 tok/s at concurrency 8, 402 at 16, and 838 at 32, but needed enforce-eager and a 2,048-token context. Qwen reports IFEval 91.5. [S6, S15] | Plan on **46–111 hours** at 250–600 effective tok/s. The measured short-prompt rates convert to 69 hours at concurrency 16 and 33 hours at 32. |

For Qwen3.5, thinking is on by default. Pass `chat_template_kwargs: {"enable_thinking": false}` on each chat request and enforce the student-token cap after retokenizing generated text. A teacher-token cap is not the same as a 96-token cap under the student tokenizer. Qwen’s published non-thinking defaults are temperature 0.7 and top-p 0.8. [S6]

The quality model is the only recommendation whose exact two-GPU setup is an extrapolation: Qwen’s serving example uses TP=4, while its GPTQ checkpoint is documented as vLLM-compatible and the independent 2×3090 benchmark provides a same-model-family hardware datapoint. Use the two-3090 launch below as a reviewable candidate, not as a claim that this exact checkpoint/TP setting has been tested on WRX80. If it does not initialize cleanly in a future authorized pilot, use the 9B alternate for the quality arm. No weights were downloaded and no GPU job was run for this survey.

### Launch sketches

These are command sketches only. They are deliberately capped to a short context because the workload is short-answer text generation. Qwen3.5 cards currently ask for the current vLLM main/nightly line; pin a tested release when a later pilot is authorized. [S6, S8, S12]

Throughput teacher, one RTX 4090:

    CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3.5-4B \
      --tensor-parallel-size 1 --language-model-only \
      --max-model-len 8192 --max-num-seqs 16 --gpu-memory-utilization 0.90 \
      --reasoning-parser qwen3

Quality teacher / judge, NVLink pair of RTX 3090s:

    CUDA_VISIBLE_DEVICES=2,3 vllm serve Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
      --tensor-parallel-size 2 --quantization moe_wna16 --language-model-only \
      --max-model-len 8192 --max-num-seqs 8 --gpu-memory-utilization 0.85 \
      --reasoning-parser qwen3

Alternate, one RTX 4090:

    CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3.5-9B \
      --tensor-parallel-size 1 --language-model-only --enforce-eager \
      --max-model-len 2048 --max-num-seqs 16 --gpu-memory-utilization 0.95 \
      --reasoning-parser qwen3

For the 100M estimates, the equation is 100,000,000 / sustained output tok/s / 3,600. These are decode-time estimates only. They omit input prefill, prompt preparation, quality checks, rejected generations, retokenization, restarts, and any manual review. The short RTX 4090 measurements are not a promise of job throughput with longer source passages.

## Candidate comparison

Memory values below are approximate weight footprints, not full serving allocations. The 24 GB label refers to the installed consumer cards. KV cache, framework buffers, multimodal towers, context length, and batch size need additional memory. For sparse models, all experts still need to reside in memory: active parameters influence per-token compute, not the full weight footprint. Where an exact checkpoint size is not published below, INT4/FP8 values are order-of-magnitude estimates from parameter count, not evidence that a compatible quantized artifact exists.

| Candidate | Parameters and 1×24 GB / 2×24 GB fit | vLLM on RTX 3090 / RTX 4090 | Quality, refusal, license, decision |
|---|---|---|---|
| Qwen3-30B-A3B | 30B total / about 3B active. BF16 about 60 GB, so neither. FP8 about 30 GB: two cards, Ada for W8A8. INT4 roughly 16–20 GB: one card is possible at short context; two is comfortable. | Qwen architecture supported; AWQ/GPTQ weight-only works on Ampere and Ada. FP8 W8A8 is Ada/Hopper, not Ampere. | Apache 2.0. Strong 2025 MoE baseline, but Qwen3.5 improves the reported instruction-following scores. Safety-card over-refusal rate not found. Keep as a lower-cost family baseline, not a top pick. [S1, S2, S12, S13] |
| Qwen3.5-4B | 4B dense. BF16 measured at 8.6 GiB on one 4090; fits either setup without quantization. FP8 is roughly 4–5 GB; INT4 roughly 2.5–3 GB. | Supported Qwen3.5 path on both generations; BF16 is the simplest cross-generation format. GPTQ/AWQ can run on both; FP8 compute is Ada-only. | Apache 2.0. IFEval 89.8; fast measured 4090 batched generation. Card has no published benign over-refusal rate. Top throughput choice. [S5, S15, S12, S13] |
| Qwen3.5-9B | 9B dense. BF16 measured at 17.7 GiB on one 4090 with 2K context and eager mode; fits 1×24 only with a short context. Two cards fit more easily. FP8 about 9–10 GB; INT4 about 5–6 GB. | Supported on Ampere and Ada. Use BF16 on either; FP8 W8A8 is Ada-only. | Apache 2.0. IFEval 91.5 and IFBench 64.5. No published benign over-refusal rate. Strong fallback if 4B output quality misses the pilot threshold. [S6, S15, S12, S13] |
| Qwen3.5-35B-A3B | 35B total / 3B active. The official GPTQ-Int4 repository is 24.5 GB on disk: not a safe 1×24 fit with runtime/KV, but fits across 2×24. FP8 about 35 GB: two 4090s only; not the Ampere pair. BF16 about 70 GB: neither. | Official checkpoint card provides a vLLM recipe with WNA16 and TP=4. Generic GPTQ and Marlin support both Ampere and Ada. TP=2 on the 3090 pair is a hardware-fit extrapolation; verify exact sharding before a future job. | Apache 2.0. IFEval 91.9, IFBench 70.2, MultiChallenge 60.0. No public benign over-refusal score. Highest quality shortlist option, with greater startup and runtime risk than the 4B/9B pair. [S7, S8, S12, S13, S16] |
| Qwen3.8-27B | 27B dense. BF16 is 55.6 GB. Official INT4 artifact is 19.5 GB on disk and needs at least 24 GB by the recipe; weight-only fit is nominally possible on one card and easier across two. FP8 is about 28.7 GiB; two Ada cards only. | vLLM recipe lists H100/H200/Blackwell and RTX 5090 variants, not RTX 3090 or 4090. Its generic quantization footprint is not enough to claim support on this workstation. | Apache 2.0. Stronger newer 27B model, but reject for this exact GPU pool until the recipe adds validated support. [S9, S10, S13] |
| Qwen3.8-Flash-Next | 125B main model plus a reported 51B n-gram table; active-parameter count does not make the stored model small. Does not fit either 24/48 GB allocation. | No relevant local vLLM fit. | Qwen community license rather than the plain Apache 2.0 path; not suited to this hardware survey’s shortlist. Existing CPU rewrite pilot was too slow and had task-form drift; do not revive it for this task. [S11, S45] |
| Gemma 3 27B | 27B dense: BF16 about 54 GB, FP8 about 27 GB, INT4 roughly 15–18 GB. One 24 GB card can fit a short-context INT4 artifact; two cards give more context/batching room. | Gemma architecture and GPTQ/AWQ formats are supported on Ampere and Ada; FP8 W8A8 favors Ada. | Permissive Gemma license as published for that release; check exact model card before use. Strong model family but older than Gemma 4. No directly comparable benign over-refusal rate found. [S22, S12, S13] |
| Gemma 4 E4B / 12B / 26B-A4B / 31B | Official estimated weight+load memory (BF16 / FP8 / Q4_0): E4B 17.9 / 8.9 / 4.5 GB; 12B 26.7 / 13.4 / 6.7 GB; 26B-A4B 57.7 / 28.8 / 14.4 GB; 31B 69.9 / 34.9 / 17.5 GB. Q4_0 fits one card by weights; BF16 26B/31B exceed two cards. | Gemma4 architecture is supported; Q4_0 is not the same as AWQ/GPTQ and the exact vLLM-compatible artifact must be pinned. Generic AWQ/GPTQ works on both; FP8 W8A8 is Ada-only. A reported E4B vLLM 0.19.0 RTX 4090 fallback was only about 9 tok/s; treat as a kernel/version warning, not a family-wide speed claim. | Gemma 4 model card states Apache 2.0 and reports MMLU-Pro 82.6 / 85.2 for 26B-A4B / 31B, but no IFEval/Arena-Hard comparison in the cited table. Responsible-AI post-training is documented; benign over-refusal is not quantified. Good compact non-Qwen challenger, not selected pending a matching serving profile. [S17–S21, S12, S13] |
| Ministral 3 14B Instruct | 14B dense. Official instruction checkpoint is FP8; Mistral says it fits within 24 GB. One RTX 4090 is the intended slot; BF16 is about 28 GB, while INT4 is roughly 8–9 GB. Two cards also fit the FP8/INT4 formats. | Mistral3 architecture is supported on both. Official FP8 is a natural Ada choice; use BF16 or an Ampere-supported GPTQ/AWQ artifact on RTX 3090. | Apache 2.0. Official results include Arena Hard 0.551 and WildBench 68.5, above the cited similarly sized Qwen3-14B and Gemma3-12B Arena Hard values. No public benign over-refusal score found. Best cross-family challenger; 4090 vLLM batched throughput lacks a matched published run, so keep it outside the ranked three. [S28, S29, S12, S13] |
| Mistral Small 4 119B-A6.5B | 119B total / 6.5B active. Official NVFP4 checkpoint is 70.8 GB; neither 1×24 nor 2×24 fits. | vLLM support exists, but memory excludes this pool. | Apache 2.0. Reject on physical fit despite low active-parameter count. [S24–S27] |
| Mistral Medium 3.5 128B | 128B dense. BF16 about 256 GB, FP8 about 128 GB, INT4 about 64 GB: no fit even across two cards. | vLLM model support does not overcome the memory limit. | Modified MIT license; review its additional terms before using outputs. Reject on fit and license review cost. Medium 3.1 is deprecated in favor of 3.5. [S30, S31] |
| Llama 3.3 70B / Llama 4 Scout | 70B BF16 about 140 GB; FP8 about 70 GB; INT4 roughly 35–42 GB, possible only across two cards with little room for KV. Llama 4 Scout is 109B total / 17B active; even a 4-bit weight estimate exceeds 48 GB. Maverick is much larger. | Model architectures and GPTQ/AWQ are supported on Ampere/Ada, but Llama 4’s multimodal modules further reduce margin. | Llama 3.3’s Community License requires “Llama” at the beginning of a distributed model’s name if its outputs/results are used to create, train, fine-tune, or improve that model. That naming condition is a poor fit for Tensor64. Llama 4 is also out of memory. [S32–S34, S12, S13] |
| gpt-oss-20B / 120B | 20B checkpoint is 21B total / 3.6B active and native MXFP4 fits within 16 GB: 20B fits on one or two cards. 120B is about 117B total / 5.1B active and requires an 80 GB-class card; no fit. | vLLM supports GPT-OSS. Current Marlin MXFP4 is supported on Ampere and Ada; 3090 and 4090 both meet that generation range. | Apache 2.0 plus OpenAI’s usage policy. OpenAI documents deliberate alignment and refusal training; this is the highest explicit risk here for benign over-caution or lengthy reasoning. The official card does not give a simple benign false-refusal rate. Keep as a possible separate judge only after a benign prompt-set screen; not a first SFT writer. [S35–S38, S12, S13] |
| Phi-4 mini Instruct / Phi-4 14B | Mini is 3.8B BF16, about 7.6 GB, and fits one card; 14B BF16 is about 28 GB, while INT4 is roughly 7–9 GB. | Phi family support is available; generic GPTQ/AWQ works on both generations. BF16 works on both. | Phi-4 mini is MIT. Microsoft reports Arena Hard 32.8 and includes IFEval in its evaluation suite, but the card notes factual-knowledge limits at this size and documents safety post-training. Phi-4 14B report emphasizes reasoning-focused synthetic data. These are viable small baselines, but not top picks against the Qwen3.5 evidence. [S39–S41, S12, S13] |
| OLMo 3 / OLMo 3.1 32B Instruct | OLMo 3.1 32B BF16 about 64 GB; FP8 about 32 GB could fit two Ada cards but not one; INT4 roughly 16–20 GB can fit one by weight estimate. OLMo 3 7B BF16 about 14 GB fits one. | Current vLLM lists OLMo3, and generic GPTQ/AWQ works on both; exact quantized checkpoint must be selected. | Apache 2.0; Ai2 publishes weights, training code/data flow, and reports IFEval/IFBench gains for its extended Think 32B checkpoint. No matched current 24 GB GPU throughput result found. Good transparency alternative, but larger and less directly measured for this task. [S42–S44, S12, S13] |

The official Gemma 4 memory table explicitly includes 20% load overhead but excludes KV cache. Its E4B “effective” size is not the full resident weight footprint, and the 26B-A4B model still needs all 26B weights loaded even though it activates about 4B per token. [S18, S19]

## Refusal, style, and rights checks

1. None of the top three has a published benign over-refusal percentage in the cited model cards. Do not infer “no refusals” from benchmark scores. For an authorized pilot, include benign prompts that contain words near safety boundaries and score false refusals separately from factual correctness.
2. Prompt for the requested answer format explicitly, retain list/plan/checklist structure, and reject a rewrite that changes the task form. The prior Qwen3.8-Flash-Next pilot found 5/31 manually reviewed early rewrites lost their task form; the v1.1 form filter later had 0/30 losses but only 453 clean rewrites overall, below matched-arm scale. This is a quality-control reason to start with a bounded pilot rather than bulk generation. [S45]
3. For the top three, Qwen’s Apache 2.0 license is the clearest output-training path among the evaluated options. Apache 2.0 model-weight licensing does not establish rights in training inputs or every generated answer; keep source provenance and review the training corpus separately. Llama 3.3’s naming condition is explicit. gpt-oss’s Apache 2.0 license is accompanied by the OpenAI usage policy. Mistral Medium 3.5 has modified MIT terms. [S7, S8, S29, S31, S33, S36]
4. Do not use the default thinking mode for bulk short-answer generation on Qwen3.5. It creates extra tokens, increases generation cost, and makes concise style harder to control. Keep a fixed prompt and sampling template across all teacher arms.

## Throughput interpretation

The output-token measurements are from third-party primary runs, not the WRX80 machine. Qwen3.5-4B and 9B runs use one RTX 4090 and vLLM 0.17.0; the 9B run used only 2K context and eager mode. The 35B-A3B measurement used the two-3090 class but does not expose a matching concurrency sweep in the result summary. vLLM’s own benchmark tools separate online-serving and offline-throughput workloads; a future pilot should use the actual prompt-length distribution and report output tok/s at concurrency 1, 8, 16, and the chosen production batch size. [S12, S14–S16]

## Sources

Dates below are publication/release dates where the source states them; current documentation pages without a publication date were checked on 2026-10-17. The list contains more than 30 distinct primary sources. “Primary benchmark” means the author reports their own run and setup; it is not a vendor guarantee.

1. **2025-04-29** — [Qwen3: Think Deeper, Act Faster](https://qwenlm.github.io/blog/qwen3/), Qwen Team. Release, Apache 2.0 family, dense and MoE sizes.
2. **2025-05-14** — [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), Qwen Team. Model family and training/evaluation details.
3. **2026-02-15** — [Qwen3.5: Towards Native Multimodal Agents](https://qwen.ai/blog?id=qwen3.5), Qwen Team. Release and family benchmarks.
4. **2026-02 through 2026-08** — [QwenLM/Qwen3.8 release history](https://github.com/QwenLM/Qwen3.8), Qwen Team. Dated 3.5/3.6/3.8 family releases, including small, dense, and MoE variants.
5. **2026-03-02 release line** — [Qwen/Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B), Qwen Team. License and model usage.
6. **2026-03-02 release line** — [Qwen/Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B), Qwen Team. IFEval and non-thinking API parameters.
7. **2026-02-24 release line** — [Qwen/Qwen3.5-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), Qwen Team. 35B/3B parameter counts and benchmark table.
8. **Current; checked 2026-10-17** — [Qwen/Qwen3.5-35B-A3B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4), Qwen Team. Official quantized checkpoint, disk size, vLLM WNA16 recipe.
9. **2026-08-14 release line** — [Qwen/Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B), Qwen Team. Dense model parameters and benchmark results.
10. **Updated 2026-10-08** — [vLLM recipe for Qwen3.8-27B](https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen3.8-27B.yaml), vLLM Project. Model-size artifacts and explicitly supported hardware list.
11. **2026-08-26** — [QwenLM/Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next), Qwen Team. Large MoE and n-gram table design.
12. **Current; checked 2026-10-17** — [vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models/), vLLM Project. Architecture support for Qwen3.5, Gemma4, Llama4, Mistral3, OLMo3, and others.
13. **Updated 2026-09-14** — [vLLM quantization and supported hardware](https://docs.vllm.ai/en/stable/features/quantization/index.html), vLLM Project. AWQ/GPTQ/Marlin/FP8 hardware matrix.
14. **Current; checked 2026-10-17** — [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/cli/bench/serve.html), vLLM Project. Serving throughput measurement procedure.
15. **2026-03-10** — [RTX 4090 vLLM inference benchmark](https://github.com/aaronzhfeng/gpu-inference/blob/main/benchmarks/rtx-4090.md), primary benchmark. Qwen3.5-4B/9B speed, context, concurrency, and memory.
16. **2026-04-16** — [Qwen3.5 local inference cross-platform results](https://baem1n.dev/en/posts/llm-bench-03-results-tables/), primary benchmark. 35B-A3B vLLM GPTQ-Marlin result on RTX 3090×2.
17. **Current release ledger; checked 2026-10-17** — [Gemma releases](https://ai.google.dev/gemma/docs/releases?hl=en), Google. Gemma4 E2B/E4B/31B/26B-A4B and 12B release dates.
18. **Updated 2026-07-30** — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4), Google DeepMind. License, safety evaluation, capabilities, and benchmark results.
19. **Current; checked 2026-10-17** — [Gemma 4 overview and inference-memory table](https://ai.google.dev/gemma/docs/core.md), Google. BF16/FP8/Q4_0 memory estimates and effective-parameter caveats.
20. **2026-06-05** — [Quantization-aware training for Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/), Google. Q4_0 checkpoint release.
21. **2026-06-03** — [Introducing Gemma 4 12B](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12B/), Google. 12B Unified release.
22. **2025-03-12** — [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3), Google. Prior-family baseline and safety/benchmark methods.
23. **2025-01-30** — [Mistral Small 3](https://mistral.ai/news/mistral-small-3/), Mistral AI. 24B Apache 2.0 baseline and serving claim.
24. **2026-03-16** — [Mistral Small 4 model documentation](https://docs.mistral.ai/models/mistral-small-4-0-26-03), Mistral AI. 119B total / 6.5B active and Apache 2.0.
25. **2026-03-16** — [Mistral Small 4 release announcement](https://mistral.ai/news/mistral-small-4/), Mistral AI. Release and vendor performance claims.
26. **2026-03 release** — [mistralai/Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603), Mistral AI. vLLM usage and model card.
27. **2026-03 release** — [Mistral Small 4 NVFP4 checkpoint](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4), Mistral AI. Quantized artifact size.
28. **2026-01-13** — [Ministral 3 Technical Report](https://arxiv.org/abs/2601.08584), Mistral AI. 3B/8B/14B edge family.
29. **2025-12-02 release** — [Ministral-3-14B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512), Mistral AI. FP8 checkpoint, Arena Hard/WildBench results, license, vLLM command.
30. **2026-04-28** — [Mistral Medium 3.5 model documentation](https://docs.mistral.ai/models/mistral-medium-3-5-26-04), Mistral AI. Release and Modified MIT license.
31. **2026-04 release** — [mistralai/Mistral-Medium-3.5-128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B), Mistral AI. Model weights and model card.
32. **2024-12-06** — [Llama 3.3 release roundup](https://ai.meta.com/blog/future-of-ai-built-with-llama/), Meta. 70B release and vendor benchmark positioning.
33. **2024-12-06 license** — [Llama 3.3 Community License](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/main/LICENSE), Meta. Output-training naming condition.
34. **2025-04-05** — [The Llama 4 herd](https://ai.meta.com/blog/llama-4-multimodal-intelligence/), Meta. Scout/Maverick sizes and release claims.
35. **2025-08-05** — [Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/), OpenAI. Local memory targets and release.
36. **2025-08-05** — [gpt-oss-120b & gpt-oss-20b model card](https://deploymentsafety.openai.com/gpt-oss), OpenAI. Capability and safety evaluations.
37. **2025-08-05 release repository** — [openai/gpt-oss](https://github.com/openai/gpt-oss), OpenAI. 21B/3.6B-active model, native MXFP4, vLLM instructions, Apache 2.0.
38. **2025-08-05** — [Estimating worst-case frontier risks of open-weight LLMs](https://openai.com/index/estimating-worst-case-frontier-risks-of-open-weight-llms/), OpenAI. Safety/fine-tuning risk study.
39. **2025-02 release** — [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct), Microsoft. 3.8B, Arena Hard, MIT license, safety and limitation disclosures.
40. **2025-03-03** — [Phi-4-Mini Technical Report](https://www.microsoft.com/en-us/research/?p=1148880), Microsoft Research. Model size and training design.
41. **2024-12** — [Phi-4 Technical Report](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/12/P4TechReport.pdf), Microsoft Research. 14B model and synthetic-data/post-training context.
42. **2025-11-20; updated 2025-12-12** — [Olmo 3 and Olmo 3.1](https://allenai.org/blog/olmo3), Ai2. 7B/32B release and IFEval/IFBench update.
43. **2025-12 release** — [allenai/Olmo-3.1-32B-Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct), Ai2. Apache 2.0, 32B weight card, vLLM support.
44. **2025-12** — [Olmo 3 Technical Report](https://arxiv.org/abs/2512.13961), Ai2. Training flow and evaluation details.
45. **2026-10-16** — [Tensor64 teacher-rewrite pilot notes](2026-10-16_lane_m_models_quality.md), repository-local observation. Existing Qwen3.8-Flash-Next pilot quality/throughput; not external evidence.
