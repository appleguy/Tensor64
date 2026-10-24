# Public facts on teacher candidates

**Access date for every linked public source: 2026-10-24.** `REPORTED` = vendor/model-card/paper claim; `MEASURED` = local result; `ANALYTIC` = arithmetic or protocol estimate; `HYPOTHESIS` = recommendation awaiting a fair local comparison. HF dates below are repository creation dates unless noted.

## Candidate facts and published scores (REPORTED)

| Candidate · release source | Size, architecture, context | Stage · license · tokenizer | Official requested scores (protocol as published) | Accessed |
|---|---|---|---|---|
| Qwen3.5 Base: [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) Feb 28, 2026; [2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) Feb 28, 2026; [4B](https://huggingface.co/Qwen/Qwen3.5-4B-Base) Feb 27, 2026; [9B](https://huggingface.co/Qwen/Qwen3.5-9B-Base) Feb 26, 2026; [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) Feb 24, 2026 | Causal LM + vision encoder; 0.8/2/4/9B dense, 35B total/3B active MoE; Gated DeltaNet/attention hybrid; 262K native (~1.01M extended) | Apache-2.0; Qwen ByteLevel BPE. Stage conflict: repo note says “pre-trained only”; overview lists “Pre-training & Post-training” for 0.8/2/4/9B, while 35B says “Pre-training.” | Requested scores: **not found** in Base cards. | 2026-10-24 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), Aug 24, 2026 | Causal LM + vision encoder; 125B core + 51B n-gram + 4B MTP; 6B active core; 512 experts, 10 routed + 1 shared; hybrid DeltaNet/sparse attention; 262K native, YaRN-extendable to 1M | Post-trained release; Qwen Community License 1.0; Qwen ByteLevel BPE | GPQA Diamond 91.7; IFBench 81.3; shots unstated. Other requested scores: **not found**. | 2026-10-24 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Aug 5, 2026 | Causal LM + vision encoder; 27B dense, Gated DeltaNet/attention + MTP; 262K native, extension to 1M | Post-trained; Apache-2.0; Qwen ByteLevel BPE | GPQA Diamond 89.2; IFBench 79.5; shots unstated. Other requested scores: **not found**. | 2026-10-24 |
| [Nemotron-3.5-Lightning-30B-A3B-Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16), Aug 5, 2026 (card release Aug 11) | 30B total/3B active; Mamba-2 + MoE + attention, MTP; 262K native (up to 1M claimed) | Base checkpoint; OpenMDW License Agreement v1.1 (OpenMDW-1.1; HF metadata field `other`); ByteLevel BPE | Family table: MMLU 78.59 (shots unstated); MMLU-Pro 67.94 (5-shot); GSM8K 91.28 (8-shot CoT); HumanEval 77.44 (shots unstated); Minerva Math 82.78 (4-shot, **not MATH**). **Table does not identify Base vs tuned checkpoint.** Other requested scores not found. | 2026-10-24 |
| [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B), Mar 12, 2026 | 25.2B total/3.8B active; image-capable MoE with hybrid local/global attention + vision encoder; 128 experts + shared, 8 active; 256K | Base/pre-trained repo (the [IT repo](https://huggingface.co/google/gemma-4-26B-A4B-it) metadata names it as `base_model`); Apache-2.0; 262,144 BPE, SentencePiece-like normalization/byte fallback. | IT-table scores: MMLU-Pro 82.6; GPQA Diamond 82.3; MATH-Vision 82.4 (**not MATH**); shots unstated. Other requested scores not found. | 2026-10-24 |
| [Ling-3.0-flash-base](https://huggingface.co/inclusionAI/Ling-3.0-flash-base), Aug 11, 2026 | 124B total/5.1B active non-embedding; 35 KDA + 7 Gated MLA layers; 8/512 routed experts + shared; 262K | Base; MIT; ByteLevel BPE 156,891 actual (157,184 padded) | MMLU-Pro 67.74 (5-shot EM). HumanEval-Plus 81.10 (0-shot pass@1) and MATH500 79.00 (4-shot) are **not** HumanEval/MATH. Other requested scores: not found. | 2026-10-24 |
| [Apertus v1.5 8B Base](https://huggingface.co/swiss-ai/Apertus-v1.5-8B-base), Sep 23, 2026 | 8B multilingual multimodal LM; image/audio input, 262,144 context; detailed block architecture not found | Base/pretraining, no chat template; Apache-2.0; vocab/tokenizer **not found** on visible card, files gated | MMLU-CoT 62.9 (not plain MMLU); MMLU-Pro 38.5; GSM8K 66.2; HumanEval 81.8; Minerva 29.6 (not MATH); shots/protocol unstated. GPQA, IFEval and chat scores not found. | 2026-10-24 |
| Granite 4.1 Base: [3B](https://huggingface.co/ibm-granite/granite-4.1-3b-base), [8B](https://huggingface.co/ibm-granite/granite-4.1-8b-base), [30B](https://huggingface.co/ibm-granite/granite-4.1-30b-base), Apr 6, 2026 | Dense decoder-only; 3/8/30B; 131,072 context | Base; Apache-2.0; shared ByteLevel BPE, 100,352 entries | In size order: MMLU (5-shot) 66.47/73.60/78.44; MMLU-Pro (5-shot + CoT) 37.16/44.58/49.51; GSM8K (8-shot) 72.93/73.54/83.78. HumanEval pass@1, shots unstated: 59.76/68.29/67.68; StarCoder prompt: 76.19/79.24/81.52. Minerva Math (4-shot): 38.00/43.42/45.66 (**not MATH**). GPQA, exact MATH, IFEval/chat scores not found. | 2026-10-24 |

**REPORTED.** Vendor/card numbers, not local runs. Compare Granite only within like rows; protocols/stages differ. `MATH-Vision`, `Minerva Math`, `MATH500`, and `HumanEval-Plus` are not silently substituted for MATH/HumanEval. Requested chat scores were not found on these candidate cards.

## Eight other recent candidates to consider

Rank is a **HYPOTHESIS** balancing Base status and practicality. Q4 floor is **ANALYTIC** `total parameters × 0.5 GB`, before overhead/KV; active MoE parameters do not shrink stored weights. Routes are unmeasured.

| Rank · candidate · release | Size / 24 GB Q4 route | Tokenizer family | Why it is on the shortlist |
|---|---|---|---|
| 1 · [OLMo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-7B), Jan 28 2026 | 7B Base; ~3.5 GB Q4; **fits** | ByteLevel BPE, 100,278 | Open Base/training lineage; practical control. Accessed 2026-10-24. |
| 2 · [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B), Apr 21, 2026 | 27B post-trained; ~13.5 GB; **plausible** at 8–16K, unverified | Qwen ByteLevel BPE, 248,044 | Same-family comparison; not Base. Accessed 2026-10-24. |
| 3 · [Nemotron-3-Nano-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16), Mar 7, 2026 | 4B post-trained; ~2 GB; **fits** | ByteLevel BPE, 131,072 | Cheap assistant control, not raw Base. Accessed 2026-10-24. |
| 4 · [Qwen3-Coder-Next-Base](https://huggingface.co/Qwen/Qwen3-Coder-Next-Base), Feb 1, 2026 | 80B/3B active; ~40 GB; **no** | Qwen BPE, 151,643 | Base, code-skewed; requires offload. Accessed 2026-10-24. |
| 5 · [Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1-BF16), Oct 2, 2026 | 78B/3.46B active; ~39 GB; **no** | ByteLevel BPE, 127,900 | German/English; tuned and too large. Accessed 2026-10-24. |
| 6 · [DeepSeek-V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base), Apr 22, 2026 | 284B/13B active; ~142 GB; **no** | Custom ByteLevel BPE, 128K | Broad Base; experts still occupy weight storage. Accessed 2026-10-24. |
| 7 · [Mistral Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603), public Mar 16, 2026 (HF repo Jan 23, 2026) | 119B; ~59.5 GB; **no** | ByteLevel BPE, 131,072 | Post-trained MoE; active count differs: vendor 6B (8B incl. I/O), HF 6.5B. Accessed 2026-10-24. |
| 8 · [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), Aug 25, 2026 | 320B/18B active; ~160 GB; **no** | ByteLevel BPE, 154,820 | Tuned MoE; not Base, needs offload. Accessed 2026-10-24. |

## Public assistant and long-context evaluations (REPORTED designs; ANALYTIC workload)

`ANALYTIC` output budgets use example caps. Parenthetical time is output-only normalized to 100 generated tokens/s; scale by `100 / actual tok/s`, then add prefill. Closest project proxy is **MEASURED** 49–62 tok/s for 35B/26B NF4 runs with paged BF16 experts ([local plan §8](2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md)); it is not a clean resident 30B Q4 route, and no such rate is measured. Q4 weights alone need ~15 GB; KV fit is unknown. Local generation has $0 cloud spend on an owned GPU; API judges/search may cost or need credentials.

| Suite | What it measures; indicative local work | Canonical cost / fit for a Base teacher |
|---|---|---|
| [IFEval](https://arxiv.org/html/2311.07911) | 541 prompts/25 types; ~69K output at 128 cap (~11.5 min) | Deterministic; instruction framing; compliance. |
| [MT-Bench](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) | 80 two-turn Qs; 160 answers, ~41K at 256 cap (~6.8 min) | GPT-4 API judge; chat harness, weak Base proxy. |
| [AlpacaEval 2 LC](https://github.com/tatsu-lab/alpaca_eval) | 805 instructions; ~206K at 256 cap (~34 min) | LLM judge (reported <$10); chat-only proxy. |
| [Arena-Hard Auto](https://github.com/lmarena/arena-hard-auto) | 500 hard + 250 creative; ~384K at 512 cap (~64 min) | GPT-4.1/Gemini API judge; chat framing. |
| [MixEval](https://arxiv.org/html/2406.06565) | Dynamic mix; Base 5-shot/chat 0-shot; no fixed output budget | Paper uses GPT-3.5 parser (API bill not stated) and 4/8 A100s; site claims 6% of MMLU time/cost in its setup, not a 30B/24GB estimate. |
| [LiveBench](https://github.com/LiveBench/LiveBench) | 18 tasks/6 categories, monthly; output budget varies | Ground-truth scoring; no LLM judge; harness. |
| [IFBench](https://arxiv.org/html/2507.02833) | 58 constraints; ~30K at 512 cap (~5 min) | Deterministic; instruction framing; compliance. |
| [BFCL V4](https://gorilla.cs.berkeley.edu/leaderboard.html) | Tool/multi-turn/agentic; 100-question web-search subset; output variable | Requires schema + DuckDuckGo search/retrieval; full suite size/cost unknown. |
| [RULER](https://github.com/NVIDIA/RULER) | 13 tasks; 4K–128K input sweep; prefill-heavy, output variable | Local objective scoring; context, not assistant behavior. |

## Tokenizer family and fit for an 8K–16K student

Public `tokenizer.json` vocabulary counts and HF API LFS SHA-256 values below were retrieved from official model metadata on 2026-10-24. Granite exposes only a Git blob SHA-1 in that API response, not a tokenizer SHA-256; Apertus model files remained gated.

| Candidate family | Tokenizer and public identity |
|---|---|
| Qwen3.5 0.8/2/4/9/35B | ByteLevel BPE, 248,044 vocab / 247,587 merges; the five repos share SHA-256 `fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927`. [HF API](https://huggingface.co/api/models/Qwen/Qwen3.5-9B-Base?blobs=true) |
| Qwen3.8 Flash + 27B | ByteLevel BPE, 248,044 vocab (248,320 padded); the pair shares SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`. Differs from Qwen3.5; [local comparison §2](2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md) reports same core vocab/merges/pretokenizer plus 11 special tokens. [HF API](https://huggingface.co/api/models/Qwen/Qwen3.8-27B?blobs=true) |
| Nemotron-3.5 | ByteLevel BPE, 131,072; SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`. [HF API](https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16?blobs=true) |
| Gemma 4 | BPE, 262,144; SentencePiece-like normalization/byte fallback; SHA-256 `12bac982b793c44b03d52a250a9f0d0b666813da566b910c24a6da0695fd11e6`. [HF API](https://huggingface.co/api/models/google/gemma-4-26B-A4B?blobs=true) |
| Ling 3.0 | ByteLevel BPE, 156,891 actual / 157,184 padded; SHA-256 `69b270ecab6ec613830ac2ca66e020af842ea1a81a97e4e2bf47142c911c68d8`. [HF API](https://huggingface.co/api/models/inclusionAI/Ling-3.0-flash-base?blobs=true) |
| Granite 4.1 | ByteLevel BPE, 100,352; only Git blob ID `d7e1714703eb97dcef3435aa50eb1de1cf241d62` surfaced, not SHA-256. [HF API](https://huggingface.co/api/models/ibm-granite/granite-4.1-8b-base?blobs=true) |
| Apertus 1.5 | Not found because card files require gated access. |

**MEASURED; [local plan §§8, 15](2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md).** §8 compares the current 8K student with a Qwen-derived 16K student across teacher tokenizers: Qwen .816→.914; Nemotron .812→.902; Granite .804→.890; Gemma .806→.887. §15 builds from each teacher: at 16K Qwen .9127 excerpts/.9024 held-out vs Nemotron .9013/.8927; Gemma builder unsupported, free-segmentation bound .8976 excerpts. Qwen is the best supported buildable fit (~1 point over Nemotron), not a quality result. Keep metrics distinct.

## Recommendations, changes, and open questions

- **HYPOTHESIS:** keep the Qwen-derived tokenizer for the 16K design; use Qwen3.5-9B as current teacher of record and add OLMo-Hybrid-7B as a public Base control. The 9B card’s stage conflict remains a caveat. Select on the shared web-text scorer and actual one-GPU route.
- **2025–26 change (REPORTED):** [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) (2025) says 8.2B/32K standard Transformer; [Qwen3.5 cards](https://huggingface.co/Qwen/Qwen3.5-9B-Base) add vision encoder + hybrid Gated DeltaNet/attention and 262K. [Gemma3 card/terms](https://ai.google.dev/gemma/terms/) gave way to [Gemma4 Apache-2.0](https://gemma.ai/models/gemma-4/model-card/). New hybrid/MoE designs show active count ≠ stored size.
- **Do not:** compare unlike protocols, substitute near-named tasks, estimate MoE storage from active parameters, equate tuned scores with Base teaching quality, or call MixEval no-spend with its GPT-3.5 parser.
- **Open:** clarify Qwen3.5 stage fields and Nemotron score checkpoint; find Apertus tokenizer vocab/hash without entering its files gate; measure same-corpus teacher quality/speed on a clean 24GB route and 30B Q4 KV fit; test rank-128 16K head quality.

<details>
<summary>Primary-source audit and search log (42 official sources opened; all accessed 2026-10-24)</summary>

This log records the primary page and the inspected locator. Model facts use HF cards/API metadata; test descriptions use paper bodies or official suite repositories/leaderboards. It is an audit list, not additional evidence from local model runs.

| ID | Official source opened | Locator inspected |
|---|---|---|
| S01 | [Qwen3.5-0.8B Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | Model Overview lines 255–263 vs repo note: stage conflict, type, parameters, context |
| S02 | [Qwen3.5-2B Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) | Model Overview lines 255–263: stage conflict and architecture |
| S03 | [Qwen3.5-4B Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) | Model Overview lines 255–263: stage conflict and architecture |
| S04 | [Qwen3.5-9B Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | Model Overview lines 255–263: stage conflict and architecture |
| S05 | [Qwen3.5-35B-A3B Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) | Model Overview lines 254–261: vision encoder, pretraining, 35B/3B active layout |
| S06 | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Overview lines 260–288; benchmark table lines 291–310 |
| S07 | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Overview lines 258–277; IFBench/GPQA lines 293–294 |
| S08 | [Nemotron-3.5 Lightning Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16) | Base/architecture lines 202–205; license and family table lines 213–228 |
| S09 | [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B) | Family stage lines 190–191; MoE lines 225–238; scores lines 239–257 |
| S10 | [Ling-3.0-flash-base](https://huggingface.co/inclusionAI/Ling-3.0-flash-base) | Base eval table lines 108–135; license lines 162–164 |
| S11 | [Apertus v1.5 8B Base](https://huggingface.co/swiss-ai/Apertus-v1.5-8B-base) | Base/context/usage lines 175–187; scores lines 220–276; license lines 283–285; model files remain gated |
| S12 | [Granite 4.1 3B Base](https://huggingface.co/ibm-granite/granite-4.1-3b-base) | Model Overview and evaluation table |
| S13 | [Granite 4.1 8B Base](https://huggingface.co/ibm-granite/granite-4.1-8b-base) | Model Overview and evaluation table |
| S14 | [Granite 4.1 30B Base](https://huggingface.co/ibm-granite/granite-4.1-30b-base) | Model Overview and evaluation table |
| S15 | [OLMo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-7B) | Model card: size, stage and architecture |
| S16 | [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | Model card: stage, size and tokenizer |
| S17 | [Nemotron-3-Nano-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | Architecture, model lineage, license, evaluation table |
| S18 | [Qwen3-Coder-Next-Base](https://huggingface.co/Qwen/Qwen3-Coder-Next-Base) | Model card: parameters and tokenizer |
| S19 | [Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1-BF16) | Model card: parameters and tokenizer |
| S20 | [DeepSeek-V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) | Model card: parameters, stage and tokenizer |
| S21 | [Mistral Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) | Model card: size, active count and context |
| S22 | [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | Model card: parameters, stage and tokenizer |
| S23 | [IFEval full paper](https://arxiv.org/html/2311.07911) | 25 instruction types/541 prompts at lines 49 onward |
| S24 | [MT-Bench official judge repository](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) | 80 questions/two turns and GPT-4 judge sections |
| S25 | [AlpacaEval official repository](https://github.com/tatsu-lab/alpaca_eval) | <$10 claim lines 221–228; 805 examples lines 539–546 |
| S26 | [Arena-Hard Auto repository](https://github.com/lmarena/arena-hard-auto) | V2.0 query counts and judges at line 221 |
| S27 | [MixEval full paper](https://arxiv.org/html/2406.06565) | Base/chat shot protocol and GPT-3.5 parser at lines 228–229; 4/8 A100s |
| S28 | [MixEval official site](https://mixeval.github.io/) | 6%-of-MMLU time/cost claim at line 27 |
| S29 | [LiveBench official repository](https://github.com/LiveBench/LiveBench) | Monthly/objective scoring, 18 tasks/6 categories at lines 239–241 |
| S30 | [IFBench full paper](https://arxiv.org/html/2507.02833) | 58 out-of-domain constraints at lines 58, 74, 93 |
| S31 | [BFCL V4 official leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) | Version and full-suite leaderboard categories |
| S32 | [BFCL V4 official web-search method](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html) | 100 questions and search method lines 72–84; scoring section |
| S33 | [RULER official repository](https://github.com/NVIDIA/RULER) | 13 tasks and configurable lengths at line 203 onward |
| S34 | [RULER full paper](https://arxiv.org/html/2404.06654) | Task categories and sequence-length evaluation |
| S35 | [Qwen3-8B-Base 2025 raw card](https://huggingface.co/Qwen/Qwen3-8B-Base/raw/main/README.md) | Stage, size, context and architecture |
| S36 | [Gemma3-27B-IT](https://huggingface.co/google/gemma-3-27b-it) | 2025 model card and license tag |
| S37 | [Google Gemma Terms](https://ai.google.dev/gemma/terms/) | Terms applying to prior Gemma releases |
| S38 | [Official Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/) | Architecture, size, context and vocabulary |
| S39 | [Mistral Small 4 official release](https://mistral.ai/news/mistral-small-4/) | Release date, license, total/active parameter wording |
| S40 | [OLMo-Hybrid training recipe](https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo-hybrid/README.md) | Base-model lineage, hybrid structure and context |
| S41 | [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | IT checkpoint's `base_model` metadata names the plain 26B-A4B repo; published family table is instruction-tuned |
| S42 | [Gemma 4 26B-A4B-it HF API metadata](https://huggingface.co/api/models/google/gemma-4-26B-A4B-it) | `base_model` field identifies `google/gemma-4-26B-A4B` |

Additional tokenizer identities were read from the linked official HF API endpoints above (`?blobs=true`); `tokenizer.json` was streamed through `jq`, not saved as a model artifact. No weights, gated files, account, paid API, pod, or benchmark run were used; every fetched metadata/tokenizer object was well under 1 GB.
</details>
