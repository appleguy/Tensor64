# Tensor64 teacher selection v3: fresh evaluation, public evidence, and distillation economics

**Published:** 2026-10-24 PDT
**Decision owner:** Tensor64 / lane M (Models & Quality)
**Status:** PROPOSAL AND RESEARCH REPORT; **not** a newly frozen benchmark or authorization to resume paused KD jobs
**Repository:** https://github.com/appleguy/Tensor64
**Related frozen protocol:** [teacher benchmark v2](2026-10-24_teacher_benchmark_v2_spec.md), [v2 statistical refinement](2026-10-24_teacher_eval_design_v2_refine.md)
**Owner correction (2026-10-24):** The Qwen3.5-9B-Base is **not** the default teacher, baseline, control, or mandatory comparator. Select a new teacher from a fresh, unprivileged field. Its old data is retained as historical evidence only.

> **Answer first.** Do not pick by Artificial Analysis Intelligence Index, 48-window BPB, parameter count, or decode speed alone. First establish a correctly scored, resident, quantized 24 GB route for the three large base-model challengers (Qwen3.5-35B-A3B-Base, Nemotron-3.5-Lightning-30B-A3B-Base, Gemma 4 26B-A4B); independently benchmark two fast/small base candidates (LFM2.5-8B-A1B-Base and OLMo-Hybrid-7B). Use a **fresh CE-only student** as the causal control, matched data, tokens, architecture and seeds. Select the teacher by improvement of that student **per actual end-to-end GPU hour**, constrained by acceptable on-console quality/latency/memory. An apparent top-tier BPB tie should not trigger tens of thousands of additional documents if the transfer experiment resolves the practical choice.

## 0. Evidence convention and limitations

- **OUR MEASUREMENT**: prior Tensor64 records, not rerun by this report; checkpoint/hash, backend, data and run provenance must be checked before reusing.
- **PUBLIC MEASUREMENT**: independently published benchmark; distinguish tester-run from controlled, standardized audits. Community runs are labeled **PUBLIC MEASUREMENT (community)**.
- **VENDOR-REPORTED**: official card or developer's benchmark; may not apply to the exact Base checkpoint.
- **ESTIMATE**: arithmetic, memory floor, time extrapolation, engineering capacity projection; not throughput evidence.
- **HYPOTHESIS**: proposed candidate priority, expected transfer, or acceptance policy without a controlled student outcome.
- **MISSING**: not verified, rather than zero. Benchmarks under incompatible protocols **are never averaged or pooled**.

All 20 checkpoint IDs below were queried against the public Hugging Face model metadata endpoint on 2026-10-24. The date column is **HF repository createdAt**, which is a provenance proxy, **not proof of general availability or the vendor's release announcement**. Snapshot commit prefixes were retrieved; freeze full revision hashes during local experiments. Entries outside 2026-01-24 through 2026-10-24 were excluded. In particular, **Zyphra/ZAYA1-reasoning-base** was proposed previously but has a 2025-11-19 HF creation date and is **ineligible** under the strict nine-month window.

Sources: [HF model API](https://huggingface.co/docs/hub/api), internal [public-facts survey](2026-10-24_teacher_public_facts_luna_v1.md), [local speed survey](2026-10-24_teacher_speed_wide_luna_v1.md), [earlier candidate summary](2026-10-24_teacher_candidates_report_v1.md). References to internal materials do not turn their contents into independently verified results. Publication of this Markdown does not make any private corpus public.

## 1. Decision changes from the existing v2 policy

| Item | Historical v2 rule | Proposed v3 replacement | Why |
|---|---|---|---|
| Control | Better than 9B teacher-of-record | **Identical CE-only student**; choose teacher adversarially and fairly | Transfer must be causal, not anchored to an arbitrary incumbent |
| Ranking | One lowest pooled BPB, if paired CI clears 9B | Paired domain-aware BPB for screening; **student-level gain is decisive** | Base quality and transfer quality are different |
| 481 scored tok/s | Hard exclusion | Pre-registered **end-to-end GPU-hour/quality Pareto**; 481 remains a reference-rate planning threshold | A slower teacher may be economically worthwhile if much better |
| Top-32 mass >=0.90 | Hard exclusion | Measure conditional coverage at k=16/32/64/128, projected support and tail; choose k by student ablation | Low coverage can mean a richer distribution, not a bad teacher |
| Fit | Nominal weights/quant + 1.5 GB | **Measured peak VRAM** with full weights, all experts, recurrent/KV state, top-k path, batch and 8K/16K contexts; >=1.5 GiB reserve | Quantized GGUF file size alone is not residency proof |
| Base vs tuned | Separate likelihood ranks | Keep **distinct base/text-likelihood and post-trained/behavior tracks**, then let transfer decide | Post-training can hurt raw NLL while helping chat behavior |
| Tokenizer | Qwen projection convenience prioritized | Correct byte/sequence alignment, quantified non-projectable mass; same student vocab across teacher arms | Convenience is a cost, not a correctness exemption |
| Data | Legacy broad seven-domain aggregate | **Two panels:** reproduce frozen v2 as evidence, separately preregister target-domain v3 and untouched student evaluation | Do not tune on a reused test set or let code/math dominate conversational teacher choice |
| Stability | Two-seed 50M KD arm | Pilot 3 paired seeds; finalist >=5 paired seeds if variance warrants; sequential trial registered before unblinding | Stronger evidence than one apparent run winner |

**Governance:** v2 was frozen and owner-paused in the local [v2 refinement](2026-10-24_teacher_eval_design_v2_refine.md). **Do not silently rewrite past preregistration or reuse its confirmation set as fresh v3 confirmation.** v3 is a superseding *proposal* reflecting the owner's new instructions; the training lead should adopt and freeze a new manifest before scoring. No GPU tasks, downloads of model weights, or training jobs were launched in preparing this report.

## 2. Twenty recent open-weight checkpoints: practical research ranking

**HYPOTHESIS ranking** for English conversational Tensor64 teacher research, not a statistically validated model-quality order. `B/A` means total/approximately active parameters; blanks mean not established from the inspected official materials. Dates are HF repo creation dates, not first public release. `Fit` = **ESTIMATE** at suitable Q4-ish weight quantization and short context, unless separately backed by exact measured card/quant. Qwen 9B is an optional contestant, **not** a default control. Actual license terms must be checked before redistributing weights or derived training data.

| # | Exact checkpoint / publisher | HF created | Stage; size | Fit 24GB | Research role |
|---:|---|---|---|---|---|
| **1** | [Qwen/Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) | Feb 24 | Base; 35B/~3B MoE hybrid; Apache-2.0 | Plausible; verify | Strong 48-window BPB, Qwen tokenizer compatibility |
| **2** | [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16) | Aug 05 | Base; ~30B/~3B Mamba/MoE/attention; OpenMDW-1.1 | Plausible Q4 | Comparable BPB, sparse/hybrid compute; special license |
| **3** | [google/gemma-4-26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B) | Mar 12 | Base; ~25B/~4B MoE; Apache-2.0 | Plausible Q4 | Independent tokenizer/training family |
| **4** | [LiquidAI/LFM2.5-8B-A1B-Base](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base) | May 28 | Base; 8.3B/1.5B hybrid MoE; LFM 1.0 | Likely | Strong low-compute alternative; validate license/route |
| **5** | [allenai/Olmo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-7B) | Jan 28 | Base; 7B hybrid DeltaNet; Apache-2.0 | Likely | Open training/evaluation recipe and architectural diversity |
| 6 | [JetBrains/Mellum2-12B-A2.5B-Base](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Base) | May 26 | Base; 12B/2.5B MoE; Apache-2.0 | Likely | English base strength; vendor MMLU-Pro 59.3 (protocol-specific) |
| 7 | [google/gemma-4-12B](https://huggingface.co/google/gemma-4-12B) | May 23 | Base; 12B dense; Apache-2.0 | Likely | Dense-model control without MoE kernels |
| 8 | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Apr 15 | Post-trained; ~35B/3B MoE; Apache-2.0 | Plausible | Transfer of answer style / post-training |
| 9 | [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | Feb 24 | Post-trained; 35B/3B MoE; Apache-2.0 | Plausible | Matched-family base versus tuned experiment |
| 10 | [ibm-granite/granite-4.1-8b-base](https://huggingface.co/ibm-granite/granite-4.1-8b-base) | Apr 06 | Base; 8B dense; Apache-2.0 | Likely | Conventional, relatively small comparison |
| 11 | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | Apr 21 | Post-trained; 27B; Apache-2.0 | Plausible Q4 | Assistant variant in common tokenizer family |
| 12 | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Aug 05 | Post-trained; 27B; Apache-2.0 | Plausible Q4 | High public reasoning rank; denser scoring cost |
| 13 | [Qwen/Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | Feb 26 | Base; 9B dense/hybrid; Apache-2.0 | Likely | Historical data; may compete in small-teacher tier, **no special status** |
| 14 | [Qwen/Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) | Feb 27 | Base; 4B; Apache-2.0 | Likely | Cheap size/capacity gap diagnostic |
| 15 | [LiquidAI/LFM2.5-2.6B-Base](https://huggingface.co/LiquidAI/LFM2.5-2.6B-Base) | Aug 01 | Base; ~2.7B hybrid; LFM 1.0 | Likely | Low-cost teacher-to-student capacity diagnostic |
| 16 | [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | Mar 07 | Post-trained small hybrid; OpenMDW family | Likely | Cheap instruction-behavior challenger |
| 17 | [google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B) | Mar 12 | Base; 31B dense; Apache-2.0 | Borderline | Rich dense baseline; slower scoring likely |
| 18 | [XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) | Sep 21 | SFT/distilled; ~9B; MIT | Likely | Behavior-specialist comparison, code/agent data skew |
| 19 | [IFM/K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B) | Sep 01 | Post-trained; ~7B; Apache-2.0 | Likely | Recent small assistant comparator |
| 20 | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Aug 24 | Post-trained; ~180B total/~6B active; Qwen Community License | **No** | Quality/reference only: full weights do not fit |

**Important corrections.** (1) The `google/gemma-4-26B-A4B` repo is the **base** lineage; [the separate `-it` repo](https://huggingface.co/google/gemma-4-26B-A4B-it) is instruction-tuned. An earlier local summary called the unsuffixed repo instruction-tuned; resolve actual checkpoint SHA of the previous measured file before attributing its BPB to either stage. (2) ZAYA1-reasoning-base is disqualified by date. (3) The 180B-class Qwen Flash model's **active** size does not make its **stored** weights fit a 24GB card. (4) The top five here are **a first local shortlist**, not final winners.

For architecture/license cross-checks see [Gemma 4 base card](https://huggingface.co/google/gemma-4-26B-A4B), [Nemotron Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16), [LFM2.5 base card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base), [OLMo Hybrid card](https://huggingface.co/allenai/Olmo-Hybrid-7B), [Mellum2 base card](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Base), [MiMo distill card](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B). Developer benchmarks on these pages are **VENDOR-REPORTED** unless another independent run is cited.

## 3. Public rankings: valuable priors, not teacher probabilities

**PUBLIC MEASUREMENT (Artificial Analysis)**: [Intelligence Index v4.3 announcement/methodology](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v4-3), Sept 7 2026; category weights: agents 30%, coding 20%, scientific reasoning 20%, general 30%. Current model pages show Index v4.3.2. This evaluates **served reasoning/assistant variants**, not the precise Base checkpoint and not per-position next-token likelihood. Hosted output speed measures provider streaming generation, not RTX 3090/4090 prefill or teacher cache extraction.

| AA model (hosted assistant/reasoning variant) | Intelligence Index | Hosted output t/s | Exact public source | How to use |
|---|---:|---:|---|---|
| Qwen3.8-Flash-Next | 40 | 51.6 | [AA model](https://artificialanalysis.ai/models/qwen3-8-flash-next) | Upper-bound behavior/reference only; 24GB nonresident |
| Qwen3.8-27B xhigh | 34 | ~43.5 | [AA model](https://artificialanalysis.ai/models/qwen3-8-27b) | Post-trained behavior prior |
| Qwen3.5-35B-A3B | 19* | ~147 | [AA model](https://artificialanalysis.ai/models/qwen3-5-35b-a3b) | **Not** the Base score |
| Qwen3.6-35B-A3B | 18 | ~136 | [AA model](https://artificialanalysis.ai/models/qwen3-6-35b-a3b) | Post-trained prior |
| Gemma 4 26B-A4B | 17* | ~81 | [AA model](https://artificialanalysis.ai/models/gemma-4-26b-a4b) | **Not** the Base score |
| Gemma 4 12B | 14* | ~120 | [AA model](https://artificialanalysis.ai/models/gemma-4-12b) | Check selected hosted variant |
| Nemotron 3.5 Lightning | 13 | 287.8 | [AA model](https://artificialanalysis.ai/models/nemotron-3-5-lightning) | **Not** the Base score |
| Qwen3.5-9B | 11 | ~58.8 | [AA model](https://artificialanalysis.ai/models/qwen3-5-9b) | Historical reference, not the standard of success |

`*` = score estimated by AA on its model page; inspect dynamic page version/date before reuse. These are source-page readings as of 2026-10-24, **not an identical local evaluation**. The [AA comparison](https://artificialanalysis.ai/models/comparisons/gemma-4-26b-a4b-vs-qwen3-5-35b-a3b) illustrates why hosted rankings are useful but not synonymous with raw Base distribution quality.

Other sources and correct interpretation: [LMArena](https://lmarena.ai/leaderboard) measures pairwise human preference for served assistants; [LiveBench](https://github.com/LiveBench/LiveBench) emphasizes objective evolving tasks; [EleutherAI harness](https://github.com/EleutherAI/lm-evaluation-harness) is a configurable *runner*, not a universal single leaderboard; [OpenCompass](https://github.com/open-compass/opencompass) hosts a changing evaluation suite; [SemiAnalysis InferenceX](https://semianalysis.com/) informs datacenter serving economics but does not establish single-24GB-card top-k throughput. Keep exact checkpoint, protocol, tokenizer, template, shots, reasoning budget and tools with any published score.

## 4. What Tensor64 has actually measured

**OUR MEASUREMENT (historical, 48 held-out windows, not confirmed statistically)**, provided in owner prompt and mirrored in [local report](2026-10-24_teacher_candidates_report_v1.md):

| Route/checkpoint label in existing experiment | BPB (lower better) | Interpretation |
|---|---:|---|
| Qwen3.5-9B-Base | 0.7952 | Incumbent historical result, **not** the control |
| Qwen3.5-35B-A3B-Base | 0.6698 | Previous route had paging; later Q4_K_M reported 0.6705 on same 48 windows |
| Nemotron-3.5-Lightning-30B-A3B-Base | 0.6679 | Mac BF16 route; verify tokenizer and checkpoint |
| Gemma 4 26B-A4B | 0.6704 | Previous quantized/paged route; confirm `-it` versus Base model SHA |
| Qwen3.8-Flash-Next | 0.6581 | Mac 4-bit path, nonresident on one 24GB GPU |

The ~0.0019 BPB Qwen-vs-Nemotron gap and 0.0025 BPB Nemotron-vs-Gemma gap are **not decided** by 48 windows. The historical 9B gap is larger, but it is not a new decision gate. Some published community GGUF speed numbers are for **non-Base** variants; don't merge with this BPB table.

The repository's [v2 evaluation refinement](2026-10-24_teacher_eval_design_v2_refine.md) already states there are 1,848 frozen windows with only **48 eligible Wikipedia windows** and **no verified post-cutoff recent-text windows**, plus an outstanding student-train/locked-eval disjointness gate. Do not describe that corpus as complete or contamination-free. Its preliminary paired SD ~0.106 BPB came from 48 windows and is uncertain.

## 5. RTX 3090 and RTX 4090: measured speed, memory and the missing cache rate

**PUBLIC MEASUREMENT (independent/community)**: [Atomic RTX 3090](https://atomic.chat/blog/guides/best-local-llms-for-rtx-3090) and [Atomic RTX 4090](https://atomic.chat/blog/guides/best-local-llms-for-rtx-4090), published 2026-09-21. Single-card Ubuntu 24.04, llama.cpp b10988 CUDA, one slot, full GPU offload, FP16 KV; prompt-processing `pp4096` and autoregressive `tg128`. Peak VRAM figures below are **separate 32K context allocation tests**, not speed tests at 32K. Stage/quant files tested by Atomic are not confirmed as exact Base checkpoints. See [community-speed source table](2026-10-24_teacher_speed_wide_luna_v1.md) for additional versions and qualifications.

| Tested family/quant | 3090 PP / decode tok/s | 4090 PP / decode tok/s | 4090 VRAM at 32K | Source qualifier |
|---|---:|---:|---:|---|
| Nemotron 3.5 Lightning, AD-IQ4_NL | 4,239 / 193.7 | **9,613 / 224.7** | 18,484 MiB | [Atomic 3090](https://atomic.chat/blog/guides/best-local-llms-for-rtx-3090), [4090](https://atomic.chat/blog/guides/best-local-llms-for-rtx-4090) |
| Gemma 4 26B-A4B, Q4_K_M | 4,506 / 159.8 | **9,970 / 194.1** | 17,572 MiB | Same source/conditions |
| Qwen3.8-27B, Q4_K_M | 1,296 / 41.8 | **3,004 / 48.5** | 18,222 MiB | Same; post-trained |
| Gemma 4 12B Instruct, Q4_K_M | 2,991 / 83.7 | **7,028 / 99.7** | 8,628 MiB | Same; Instruct, **not Base** |
| Gemma 4 31B Instruct, IQ4_XS | MISSING | **3,165 / 48.7** | 20,380 MiB | Same; Instruct, **not Base** |
| Qwen3.5-35B-A3B family, MXFP4_MOE | **2,310 / 98.45** (1K) | MISSING matched single-4090 | 16,609 MiB on 3090 at reported profile | [llama.cpp #19902](https://github.com/ggml-org/llama.cpp/issues/19902), Feb 25, CUDA 13.0, b8155; different protocol |

**All these throughputs measure PP or decode, never full per-position top-k probability-cache creation.** Decoder output speed can be orders of magnitude below batched teacher forcing. Conversely, PP without forced logits transfer/softmax/top-k, document resets, host-disk writes and quant calibration is an optimistic speed prior, not the cache rate. Speculative decoding, MTP, system RAM expert offload, partial GPU layers and prefix reuse must each be recorded and cannot quietly qualify a nonresident route. [Experimental Flash-Next CPU expert offload](https://github.com/ggml-org/llama.cpp) is explicitly disallowed under a strict full-residency policy.

**ESTIMATE — weight-only Q4 capacity floor, before scales, embeddings, state, activation scratch and backend overhead:**

| Checkpoint group | Nominal Q4 raw weights | 24GB prediction | Correct verification |
|---|---:|---|---|
| 2.6B–12B Base models | ~1.3–6.0 GB | Likely | Peak `nvidia-smi` with specified batch/context/logits |
| Gemma 26B / Qwen 27B | ~13–13.5 GB | Plausible | Distinguish Base versus Instruct GGUF, quant & 8/16K |
| Nemotron 30B / Gemma 31B | ~15–15.5 GB | Plausible | Resident experts/state; quant overhead |
| Qwen 35B-A3B | ~17.5 GB | Plausible but tighter | Prove no CPU expert layers/paging, >=1.5 GiB free |
| Qwen3.8-Flash-Next ~180B total | ~90 GB | **No** | Reference-only; active 6B does not change resident stored weights |

Do not infer actual VRAM from parameter count, and do not extrapolate the published tested Instruct/Reasoning quant's peak to the Base file without checking tensor shapes and runtime route.

## 6. Why neither 481 tok/s nor median top-32 mass is a sensible universal rejection gate

**ESTIMATE:** For (N) scored positions and a **measured sustained end-to-end cache rate** (r), elapsed GPU hours = (N/(3600r)).

| Measured cache rate (hypothetical) | 41.6M positions | 650M positions |
|---:|---:|---:|
| 250/s | 46.2 hours | 722.2 hours / 30.1 days |
| 481/s | 24.0 hours | 375.4 hours / 15.6 days |
| 1,000/s | 11.6 hours | 180.6 hours / 7.5 days |
| 2,000/s | 5.8 hours | 90.3 hours / 3.8 days |
| 4,000/s | 2.9 hours | 45.1 hours / 1.9 days |

**No candidate-specific actual cache rate was verified in this report**, so attaching those numbers to a particular teacher would be fictitious. One optimistic (and unjustified as an equality) lower-bound projection from 4090 PP: 41.6M/9,613=1.20h for Nemotron and /9,970=1.16h for Gemma; cache extraction and I/O can push both much higher. Measure the real path before estimating 650M scheduling.

**ESTIMATE:** Simple top-32 payload storing uint32 token ID + fp16 log probability = (32\times(4+2)=192) bytes/position, or **7.99 GB** for 41.6M and **124.8 GB** for 650M positions, before masks, offsets, residual tail, hashes, indexing, compression, error detection and duplicate contexts. If student/teacher tokenizers differ, cache structures may become substantially more complex; a top-32 list of teacher token IDs is **not automatically** a valid top-32 list of student token IDs.

Measure top-k coverage distributions by domain and beginning/middle/end-of-context strata: k=16,32,64,128; **projectable support mass**, **conditional retained top-k mass**, **unprojectable mass**, and **stored residual tail** separately. Use KL/logit-matching ablations to choose k based on student gain per storage and compute, not on arbitrary median >=0.9. A global median can hide very poor early-position coverage.

## 7. v3: two-stage teacher evaluation, data-blind statistics, target tasks

**PROPOSED, not executed.** Keep the existing v2 sample intact as a reproducibility/replication panel, never as a fresh untouched v3 confirmation corpus.

**Stage A, cheap screening**: 512 **independent source documents**, stratified by proposed target-domain weights, one held-out excerpt per document, same UTF-8 string for all teachers, no loss on padded context. Allow no early stopping based on interim peeks unless specified in the frozen manifest. Produce per-doc negative log2 likelihood, byte counts, tokenizer and checkpoint SHA, runtime and quant, quantization sensitivity, per-position top-k diagnostics, and memory/speed telemetry. Eliminate only plainly dominated choices on quality/cost or those failing *verified* residency. Quant/coverage low numbers are diagnostic, not immediate exclusion.

**Stage B, fresh confirmation**: ≥2,500 distinct held-out documents, ≥500 in each of five target-relevant domains **if the independent source inventory supports it**; otherwise report missing domain, freeze a revised preregistration before collecting, or do not claim confirmatory result. Suggested target weights (HYPOTHESIS; domain sample counts need not equal weights):
- 40% ordinary multi-turn **English conversation** (brief answers, grounded dialog, refusals, natural interaction)
- 20% **narrative, prose, reading**
- 15% **everyday English knowledge/facts**
- 15% **short instruction following and constrained responses**
- 10% **continuity, contradiction avoidance, short-context memory**

Freeze domain weights, task templates, example IDs, source rights, and metrics **before** candidate unblinding. Preserve the v2 seven-domain generic panel as secondary, including code/math, but **do not reward advanced code, multilingual or difficult math in the Tensor64 primary score** if they are not shipping goals. Do not fabricate a post-cutoff domain: the v2 contemporary-text slice was missing as of Oct 24. New post-cutoff material must be source-verified and disjoint from student training/evaluation.

**BPB scoring:** For exact raw text bytes (b), native teacher tokens (t_1..t_m), use (\mathrm{BPB}= -\sum_i\log_2 p(t_i\mid t_{<i})/|b|_{UTF8}). Fix encoding/Unicode normalization; strip no characters silently; verify round-trip for each tokenizer; log doc prefix/BOS/EOS, scored token offsets, model-native tokenization, context and truncation. Byte normalization greatly improves comparison across tokenizers but **does not make tokenization or probability parameterization disappear**. Use identical decoded text and domain-weighted results, not raw token perplexities and not one averaged token-level PPL.

**Statistics:** Recompute the paired document-level variance from Stage A; bootstrap **whole source documents** within domain (10,000 seeded resamples), cluster at author/site/source collection where correlated, and compute paired differences with multiplicity-aware simultaneous intervals or a held-out final choice. Report both an explicitly weighted target-domain BPB and each domain, including 95% CIs, counts, bytes, checkpoint revision, and effect sizes. Use sequential testing only if preregistered. Avoid conflating a 95% CI with evidence of a *practically meaningful* effect. A .0019 BPB near-tie could require roughly tens of thousands of independent comparable documents (illustrative SD .106 from just 48 windows); **treat as tie** if extra data is not cost-effective, then use student transfer/cost.

**Complementary diagnostics, each with fixed harness revision:**
- Base-friendly likelihood (not composite): [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) MMLU-Pro 5-shot, ARC-Challenge 25-shot acc_norm, LAMBADA; MMLU, HellaSwag/PIQA/WinoGrande as secondary/saturation-prone. Pin task YAML, few-shot exemplars, datasets and source revisions. Do **not** merge different shot counts or CoT with plain likelihood.
- Instruction/post-trained: objective IFEval and IFBench constraints, fixed short-answer QA, response format, contradiction, repetitiveness, no external LLM judge; separately label prompt templates/reasoning budget/tools. Track extra reasoning tokens as *cost* and as possibly inappropriate answer style for a tiny student.
- Calibration: next-event log loss, top-1 correctness reliability bins (where target token/event clearly defined), entropy, Brier scores for common binary events; evaluate quantization drift vs higher precision on an auditable subset.
- Cross-tokenizer alignment: verify segmentation maps, **byte-span and context identity**, projectable mass and residual unaligned mass. Where exact marginalization over teacher token sequences is too expensive, label approximation and test against hard-label and byte-level alternatives; never compute KL between mismatched token IDs.
- Capacity compatibility: measure gradient/student prediction agreement, whether teacher entropy is too low/high at Tensor64 capacity, top-k and temperature sweeps, teacher-logit precision, loss spikes, training stability, and domain transfer, rather than assuming bigger is better.
- Evaluation leakage: source/author/document disjointness, exact and near-duplicate shingles, n-gram overlap with student train and locked eval, proof of model publication/cutoff where known, documented unknown teacher exposure, no redistributed restricted source text.

Relevant methods: [Paloma](https://arxiv.org/html/2312.10523) (domain-aware BPB and contamination discipline), [cross-tokenizer likelihood scoring, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html), [Byte-Level Distillation, ACL 2026](https://aclanthology.org/2026.customnlp4u-1.9/), [IFBench](https://arxiv.org/abs/2507.02833), [LiveBench](https://github.com/LiveBench/LiveBench), and the local [KD conditioning audit](2026-10-23_kd_teacher_conditioning_v1.md). Research papers are **PUBLIC MEASUREMENT** for their own experiments, **not** Tensor64 measurements.

## 8. Frozen candidate/evaluation manifest required for a reproducible comparison

For each candidate record:
1. `hf_id`, full `revision_sha`, `created_at`, vendor release note, stage, license URI, tokenizer/config SHA, model architecture, total/active weights, weight format and exact quant artifact checksums.
2. `runtime`: Windows-native CUDA backend, build commit, CUDA/driver, quant path, flash attention, recurrent/GDN/Mamba kernels, expert residency, offload switches, KV/recurrent-state storage, deterministic flags.
3. `experiment`: `dataset_manifest_sha`, one ID/hash per source document, train/eval/selection disjointness receipts, domain, bytes, token offsets, BOS/EOS, context, batch/ubatch, fixed prompts/few-shot IDs, scoring code SHA and logit extraction configuration.
4. `performance`: warmup/repetitions, measured resident/allocation peak, no offload/paging proof, PP (prefix/prefill) separate from autoregressive TG separate from *per-position logits+top-k+cache-write*, peak host RAM, median/p10/p90 throughput and failure rate.
5. `outputs`: per-doc bits/bytes/loss, per-position entropy and mass stratification, quant drift, calibrated outcomes, full cache schema, per-seed student outputs and eval scores with confidence intervals.
6. `cost`: GPU-hours of quant validation, initial scoring, cache, student CE training, KD training, retries/recovery and wall-clock; compute/storage/power should be separated, not paid API cost.

**No download of full weights or inference job is part of report publication.** This manifest is the acceptance interface to existing t64-training / wrx-lead routes, not a request to interrupt other work.

## 9. End-to-end teacher scoring and soft-label cache pipeline

**HYPOTHESIS / implementation recommendation**; reuse the existing [teacher cache writer](2026-10-23_teacher_cache_writer_v1.md) and [KD conditioning audit](2026-10-23_kd_teacher_conditioning_v1.md), not a parallel ad hoc cache.

1. **Freeze and fingerprint** dataset manifest, rights, disjointness receipts, tokenizer files, byte source, per-document context policy and teacher revision. Calculate a content-addressed ID that includes native teacher context and conditioning; prevent accidental cache reuse across changed tokenizers/prompts.
2. **Route+quant validation** on each candidate before huge caches: measured BF16/native or best available high-precision reference on a small fixed sample; compare Q4, better Q4-family, Q5 and (when available) FP8/NVFP4 on paired BPB and probability divergence, under *resident* local inference. Quant labels are not accuracy guarantees.
3. **Measure exact work** in a Windows-native single RTX 4090 process with no CPU experts/offloaded layers; pin CUDA backend and counter configuration. Timers: input preprocess, host-to-device, model forward, logsumexp/softmax, full logit materialization, top-k, device-to-host, compression, disk write, recovery. Record warm steady-state mean and p10/p90 across sample contexts, sequence lengths and batch/ubatch. Keep GPU monitoring and disk telemetry.
4. **Score native teacher strings**: teacher-force on teacher-native tokens, correctly account for BOS, window reset, special tokens, padding, recurrent hidden state and repeated prefixes. Sum true next-token log probabilities to obtain per-document BPB. Never use decode-token/s as if it were scoring throughput.
5. **Produce probability cache**: `(doc_hash, byte_span/context_hash, teacher_id_sha, teacher_tokenizer_sha, logZ/normalization, topk token_ids/logprobs, projectable_mass, residual_tail_mass, quant_tag, checksum)`. Store lossless context mapping separately from potentially compressed probabilities. Validate normalization and reconstruction error; failed records are retried idempotently.
6. **Student mapping**: where a teacher token boundary matches a student byte boundary and distributions can be validly projected, compute correctly normalized aligned target mass. Where boundaries differ, use an explicit sequence-probability or byte-level marginal approximation, and report the approximation error and missing mass. A simple teacher-token-ID to student-token-ID substitution is invalid.
7. **KD alternatives**: (a) CE-only student on the same licensed training text; (b) teacher sampled/hard-target synthetic continuation, trained using *student* tokenizer; (c) exact/approx student-token soft labels with top-k/tail correction; (d) hybrid CE+KD with predeclared alpha, temperature and distillation schedule. Compare on the same student, same source texts and same optimization budget.
8. **Integrity and resume**: shards with content-addressed manifests, exact-once record keys, atomically finalized writes, serializable checkpoint/progress ledger, checksum audit, and failure counts. Never silently pad missing logits or allow a cache to change after freeze. Keep sensitive/rights-restricted raw training data outside public Git.

**Critical correctness gates:** source bytes round-trip; no target leakage across held-out/training; teacher version SHA pinned; all weights/expert tensors on GPU; logits at every scored position correspond to the correct *preceding context*; probability mass (top-k + residual + excluded) sums consistently; precision/reference drift bounded by a preregistered tolerance; cache reload reproduces reference loss on a held-out shard within numerical tolerance. Tokenizer-bridging ablations get their own run IDs.

## 10. A causal student-level bake-off, with no special incumbent

**The actual default control is a fresh CE-only Tensor64 student**. Do not make 9B KD the reference treatment.

**Phase 0 (data/manifest freeze; no inference before GPU admission):** choose a single candidate-faithful student architecture and tokenizer (e.g. current 8K *or* a vetted Q16 configuration); a second student geometry is a separate block/experiment. Freeze training texts, random seed list, optimizer schedule, checkpoint init, response decoding settings, context length, evaluation suite and on-console constraints. For every seed start all arms from the *same initialized student* and shuffle order of teacher conditions across seed/job schedule to reduce temporal bias.

**Phase 1 (very cheap transfer feasibility):** five teacher candidates from §2 plus CE only if approved by resource owner; small cached subset (e.g. 1–2M scored positions), one seed for **debugging only**, no model winner declared. Validate loss scaling, projected mass, KL/CE objective, student output validity, cache accuracy, actual throughput and no spurious apparent quality regression.

**Phase 2 (controlled pilot):** compare a practical shortlist of **at most three** teacher sources selected by Stage A independent screen (do not silently select only highest BPB), plus CE-only. Use 41.6M or the predeclared 50M *training* tokens, with enough scored teacher positions for the chosen loss; **3 paired seeds**. Hold teacher architecture, tokenizer (student side), student geometry, optimizer, initialization, data and loss-weight schedule constant. For fair matching, publish TWO experiment families:
- **Equal training data and student steps**: isolates teacher/source quality at fixed exposure, counts all GPU-time after the fact.
- **Equal total GPU-hour budget including teacher-cache construction**: operational efficiency question; may allow smaller teachers more scored examples, or extra student training steps. Never confuse this treatment with the equal-steps causal comparison.

**Phase 3 (confirmation):** preregister the leading two teacher candidates against CE (and each other) on a **new, untouched student-test set**, with ≥5 paired training seeds if pilot variance shows it necessary. Verify behavior with deterministic public-safe scoring: English grammar/coherence, correct short facts, instruction compliance, response length, repetition, contradiction, short-turn memory and refusal appropriateness. Report failure cases with raw generated samples and source hashes where redistribution is permitted. Keep any objective assistant behavior separately from likelihood BPB. A free offline model judge, if used, must be disjoint from candidates and independently validated; do not use a paid/hosted judge.

**N64 relevance:** for every qualifying student checkpoint, show final ROM size and cartridge packaging, RDRAM/KV peak, actual on-hardware generated text, warm and cold tok/s distribution, per-turn latency and correctness regressions. A teacher improving held-out BPB while causing an unacceptable answer-length, ROM, memory, or N64 latency regression is **not a practical winner**.

**Primary causal endpoint** (pre-register with a unit and direction): document-paired *held-out student BPB* difference (\Delta=\mathrm{BPB}_{KD}-\mathrm{BPB}_{CE}), lower better; report seed-blocked variance and 95% CI. Treat conversational pass rates and target-hardware feasibility as important co-primary constraints rather than stuffing all outcomes into a hand-tuned index. Include difference against each other KD arm, not only against CE.

**Practical improvement threshold:** use the pre-selection CE repeated-seed variance and a predeclared minimum meaningful gain; a *tentative planning value* is ≥0.01 absolute BPB improvement without ≥3 percentage-point loss on core objective dialog tests, **not** an established threshold and not to be adopted after opening test results. Require family-wise or sequentially controlled comparisons in confirmation. Three or even five seeds may remain underpowered; publish intervals and uncertainty rather than a spurious winner.

**Failure analysis:** wrong tokenizer projection, unnormalized teacher logits, collapsed tails, length/reference-copy leakage, overconfident quantized distributions, recurrence conditioning mismatch, student optimizer interaction, teacher prompt style mismatch, domain imbalance, teacher activation/expert offload, cache/IO bottleneck and seed instability. Negative KD outcomes are results, not reasons to retune tests on the confirmation set.

**Secondary evaluation**: track student BPB improvement per GPU hour (teacher conversion + cache + training + QA runs), student objective pass-rate Pareto, and sample efficiency curves at 5M/20M/41.6M training positions. Plot quality versus cumulative actual GPU hours, not only final efficiency ratios, to avoid comparing different endpoints. Favor a small model only if it produces useful improvements, not because it is fast.

## 11. GPU time, storage and economics: per-candidate planning without invented speeds

The table below is deliberately honest: **no teacher has a verified 4090 per-position cache-writing rate in this report**. Candidate-specific numeric throughput, VRAM and speedup must come from the *local cache pipeline*, not from hosted AA or the community PP table. The 41.6M and 650M figures are positions, not necessarily student tokens after vocabulary projection.

| Proposed local source | Quality prior | Published single 4090 PP / TG | Actual cache-writing positions/s | 41.6M / 650M time |
|---|---|---|---|---|
| Qwen3.5-35B-A3B-Base | 0.6698 BPB historic; Q4_K_M 0.6705 | **MISSING matched Base** | **MISSING** | (11,556/r) / (180,556/r) hours |
| Nemotron 3.5 Lightning Base | 0.6679 BPB historic | 9,613 / 224.7 for tested family IQ4_NL | **MISSING** | same function of measured (r) |
| Gemma 4 26B-A4B Base | 0.6704 BPB historic, checkpoint stage to re-check | 9,970 / 194.1 for tested family Q4_K_M | **MISSING** | same function of measured (r) |
| LFM2.5 8B-A1B-Base | **MISSING BPB** | **MISSING matched 4090** | **MISSING** | same function of measured (r) |
| OLMo-Hybrid-7B Base | **MISSING BPB** | **MISSING matched 4090** | **MISSING** | same function of measured (r) |

Formula: 41.6M/3600 = **11,555.6**, 650M/3600 = **180,555.6**; divide by the *measured cache positions per second* (r). The lowest defensible budget projection is a range indexed by that measured (r), not arbitrary model-specific speed guesses.

Top-32 storage payload with 32-bit IDs + fp16 values as above is **7.99 GB / 124.8 GB decimal** (7.44 / 116.23 GiB binary) plus metadata, span alignments, tails and integrity. Top-64 doubles this core payload; compressed sizes are to be measured rather than assumed. Total GPU cost must include model quant verification, rerun after changes, cache creation, CE and KD arms, validation, restart overhead, and confidence replication; when projecting `650M`, record number of distinct cache uses and amortize one-time cache cost over downstream training seeds.

**Decision economics:** define the observed Pareto vector (P_i=(Q_i, H_i, S_i, R_i)): student quality/behavior, measured end-to-end GPU-hours, cache/storage cost, ROM/RDRAM/physical-N64 viability. No composite weighting should be invented after observing which candidate leads. A teacher that is 2x slower but meaningfully improves student performance may win; a faster teacher that needs a broken projection can lose despite excellent PP.

## 12. Missing evidence / concrete release gates

| Missing or weak evidence | Responsible next measurement | Pass condition |
|---|---|---|
| Exact previous Gemma checkpoint stage; Nemotron tokenizer consistency | Reconcile full local model sha, tokenization canonicalization, quant artifact IDs | Model stage and tokenizer test vectors reproducible |
| 24 GB Base residency | Single 4090 instrumented CUDA run at realistic 8K and 16K contexts, multi-batch, logits path | All experts/weights/state resident; >=1.5 GiB spare; zero paging |
| Actual end-to-end scored/cache rate | Timed full-forward per-position logits+top-k+write (not PP or decode) | Stable warm p10/p50/p90 and measured GPU hours |
| Quantization quality | Paired full/high-precision subset with varying quant schemes and softmax check | Loss/entropy/projected tail drift within frozen budget |
| 512/2500 clean independent target docs | t64-data disjointness/source-rights + closed v3 selection/confirmation manifest | Frozen hashes; each target domain coverage or explicitly missing |
| Non-Qwen tokenizer alignment | Byte-span test fixtures / exact or labeled approximation | No invalid ID-based KL; projected/excluded/tail mass accounted |
| Student CE baseline (new) | Candidate-faithful CE training with paired seeds and same data | Stable variance and independent evaluation score |
| Teacher benefit beyond its own BPB | Equal-step and equal-total-hour CE/KD randomized trial | Predeclared practically meaningful improvement with interval |
| Host/runtime differences | 3090/4090 reference where useful; exact CUDA builds for hybrid models | Reproducible logs, no OS-specific false speed conclusion |
| N64 quality and feasibility | ROM, memory, actual generation quality/latency on real cartridge | Meets shipping envelope, no hidden regression |

## 13. Prioritized implementation plan (respect current owner pause)

1. **[Documentation / DONE here]** Publish this v3 proposal and top-20 evidence, date/provenance corrections and no-9B-control decision. No existing frozen files modified.
2. **[Protocol]** t64-training + t64-data freeze v3 candidate manifests, source rights, disjointness, stratified target-domain and *untouched* confirmation/test partitions. **Acceptance:** manifest hashes, author/site clusters, data-leak report, frozen task YAMLs and primary endpoint.
3. **[Runtime]** wrx-lead validates resident scoring kernels and quant recipes for the five eligible local shortlist candidates in agreed GPU slots. **Acceptance:** peak+reserve, explicit no-offload evidence, reproducible exact PP/TG/cache-write throughput and quant drift, without stopping another agent's jobs.
4. **[Reliability]** t64-training/codesign validate byte-span projection/conditioning with test vectors and end-to-end cache integrity. **Acceptance:** proper normalization, student/teacher context identity, exact-once reads, differential test against reference; separate excluded mass from tail.
5. **[Evidence]** Run cheap Stage A and independent Stage B only after explicit resource admission and owner unpause. **Acceptance:** paired source-level result intervals, domain panels, no retuning after test peeks, openly logged unknowns.
6. **[Causal transfer]** Run CE-only and selected KD students with paired seeds at equal-token and equal-total-GPU-hour budgets. **Acceptance:** preregistered quality-vs-cost Pareto, no unreported regressions.
7. **[Hardware]** Evaluate finalists on physical N64 with the approved console lock and provenance protocols. **Acceptance:** ROM/RDRAM/latency/text-quality contracts met. Increase to 650M cache only for a measured, economical winner.

**Do not spend on paid inference or benchmarks; do not initiate heavy teacher inference/training to satisfy this publication request.** This report makes the decision criteria executable, but **does not claim a student-transfer winner**. If t64-training treats existing frozen v2 as authoritative until another freeze, v3 should be recorded as an explicit owner-driven revision, with clean dataset/test segregation.

## 14. Copyable handoff paragraph

Tensor64 teacher-selection v3 is published at [the repository report](https://github.com/appleguy/Tensor64/blob/main/docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md). The owner has explicitly removed Qwen3.5-9B-Base as the assumed/default control and authorized a fresh evaluation; use a new, matched CE-only Tensor64 student as the causal baseline. Prioritize a verified, fully resident 24GB RTX 4090 likelihood/cache route for Qwen3.5-35B-A3B-Base, Nemotron-3.5-Lightning-30B-A3B-Base and Gemma 4 26B-A4B, with LFM2.5-8B-A1B-Base and OLMo-Hybrid-7B as low-cost independent challengers. Keep Artificial Analysis assistant capability, independently measured 3090/4090 PP/decode, teacher BPB, tokenizer alignment and actual per-position soft-label cache speed separate. Retain frozen v2 as historical evidence, preregister a new disjoint v3 target-domain evaluation, replace arbitrary 481-tok/s and top-32 >=90% rejection rules with measured loss/coverage/quant and student-quality-per-total-GPU-hour Pareto, and prove the winner using paired-seed equal-step/equal-hour CE-versus-KD tests plus physical N64 checks. **Do not resume paused KD or interrupt shared GPU work without normal owner/queue admission.**

---

*Source inspection: 2026-10-24. This document is a research proposal and critical audit; new model performance, fit and student-transfer outcomes remain to be measured. No paid inference, model weights or private corpora used.*
