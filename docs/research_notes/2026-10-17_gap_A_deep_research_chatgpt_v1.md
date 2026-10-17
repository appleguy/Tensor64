# Knowledge distillation for a 10–25M-parameter Nintendo 64 language model

**Research date:** 2026-10-17
**Provenance:** ChatGPT Deep Research report, repository-readable Markdown edition. Published citations converted to durable primary-source URLs.
**Scope:** Tensor64, 8 MiB RDRAM, 64 MiB cartridge memory, approximately 1–1.5 generated tokens/s; dense recurrent/shared-layer Transformer core around 10–25M parameters (d_model 512, four shared loops), 8,192-token custom English vocabulary, 128-token resident context, and approximately 67M INT4 hashed n-gram embedding parameters with residual gating. Student pretraining from scratch over 1–5B filtered English tokens with QAT, then concise SFT (at most 96 student tokens). Hardware: WRX80 with one or two RTX 4090s. Owner-specified aggregate student throughput assumption: approximately 180k tokens/s.

**Evidence semantics:** “Reported” refers to numbers in linked papers or official repos; “calculated” refers to arithmetic from explicitly stated assumptions; “proposed” denotes an unvalidated Tensor64 experiment; “not stated” means no source-backed figure is available. The research is a literature synthesis, not a Tensor64 training run. It must not be read as proof that any claimed gain transfers to a 20M causal QAT+Engram student.

## Bottom line

**Yes: use knowledge distillation, but do not make full-corpus, cross-tokenizer logit KD the centerpiece.** Best initial strategy: ordinary next-token CE under QAT; a modest source-grounded, teacher-rewritten or synthetic fact-dense component; a high-quality late anneal; and sequence-distilled short-answer SFT. Do not score all 1–5B tokens with a large teacher by default, and do not cache naïve top-k probabilities.

Below 100M parameters, useful distillation evidence exists, but **capacity matching matters**. Baby Llama distilled two teachers trained on the 10M-word BabyLM corpus into a 58M-parameter LLaMA and reported that this student beat both teachers and a comparable nondistilled student [Baby Llama](https://arxiv.org/abs/2308.02019). MiniLM has particularly suggestive experiments at 17–22M parameters, but it is an *encoder*, not an autoregressive LM [MiniLM](https://arxiv.org/abs/2002.10957). TinyStories demonstrates coherent English in roughly 1–35M-parameter students trained conventionally on language deliberately simplified by a powerful teacher; it is strong evidence for *synthetic-data pretraining*, not a clean causal-LM logit-KD ablation [TinyStories](https://arxiv.org/abs/2305.07759).

A central 2025 scaling-law result is that teacher quality and distilled-student performance do **not** move monotonically together. The student-loss curve can be U-shaped as teacher quality rises: once the student cannot represent the teacher's distinctions, stronger teachers can produce a worse student. Teacher *loss*, not simply teacher parameter count, predicts this relationship. The principal study is far above a 20M student, so the optimal teacher size here is **not stated** [Busbridge et al., Distillation Scaling Laws](https://arxiv.org/abs/2502.08606).

For Tensor64, use **two teacher roles**:

1. **Sequence/data and concise SFT teacher:** the strongest locally feasible 3–8B instruction model that wins a held-out short factual-QA validation set and fits fully on GPU. Sequence KD asks the student to learn the teacher's *short text*, not its entire distribution. A 125B CPU-offloaded model should not be the routine data generator.
2. **Optional logit-KD teacher:** start by screening the much smaller 0.5–1.5B class against one around 3B. This is a *proposed search range*, not a source-established optimum. Only scale a technique that measurably beats a same-budget plain-CE baseline.

At N64 scale, clean, learnable, compact data may be more valuable than having an extraordinarily capable teacher.

## 1. Distillation results for genuinely tiny students

### BabyLM, 2023–2025

**Baby Llama (2023):** two separately trained GPT-2 and LLaMA teachers, ensembled and distilled into a **58M** LLaMA using the **10M-word** BabyLM training regime. The authors report that the student outperformed both teachers and a comparably sized nondistilled student. This is one of the most relevant autoregressive comparisons by parameter count, though its tiny-data regime differs from 1–5B Tensor64 tokens [Baby Llama](https://arxiv.org/abs/2308.02019).

**BabyLM 2023 challenge:** more than thirty submissions; successful systems included LTG-BERT and methods using shorter sequences or pretrained-teacher knowledge. The overall challenge does not show that KD was uniquely responsible for winning. Distillation effect isolated for a 10–25M causal model: **not stated** [official findings](https://arxiv.org/abs/2504.08165).

**BabyLM 2024:** **GPT-BERT** won the overall and Strict-Small competition with a mixture of causal and masked modeling, not primarily logit KD. The published Strict-Small evaluation scores included **BLiMP 81.2**, **BLiMP Supplement 69.4**, **EWoK 47.1**, **GLUE 73.4**, **MSGS 54.5**, **BabySLM 86.3**, **entity tracking 85.7**, and **SuperGLUE macro 76.5**. The authors report a favored causal-to-masked objective ratio of **1:7**. BabyLlama-2 was a runner-up, but at **345M parameters**, outside the target sub-100M scale [2024 findings](https://arxiv.org/html/2412.05149v1), [BabyLlama-2](https://arxiv.org/abs/2409.17312).

**BabyLM 2025:** the competition introduced an **Interaction** track that permits learning from more capable teachers. Teacher interaction sometimes exceeded corresponding baselines; a controlled offline-logit-KD gain for a 10–50M causal student is **not stated** [2025 findings, ACL](https://aclanthology.org/2025.babylm-main.28/), [challenge announcement](https://arxiv.org/abs/2502.10645).

The combined lesson is that teacher knowledge can improve sample efficiency, but curricula, objectives, data cleaning, and architecture repeatedly mattered as well.

### MiniLM: tiny encoder, useful capacity-gap evidence

These are averages on the MiniLM paper's reported SQuAD2/MNLI/SST-2 tasks, **not** autoregressive QA results:

| Student | Ordinary soft-label KD | MiniLM | MiniLM + teacher assistant |
|---|---:|---:|---:|
| 22M, six layers × 384 | **79.1** | **81.9** | **82.1** |
| 19M, four layers × 384 | **77.3** | **80.0** | **80.3** |
| 17M, three layers × 384 | **74.4** | **78.1** | **78.6** |

At 17M, MiniLM's attention-relation distillation beats ordinary soft-label KD by **3.7 aggregate points**, and the assistant adds another **0.5**. A **33M MiniLM** scored **83.1** across another eight-task NLU aggregate versus **81.5** for the 109M BERT-Base comparison. These are reported encoder outcomes, not a causal-LM forecast [MiniLM](https://arxiv.org/abs/2002.10957). The separate teacher-assistant work directly motivates smaller intermediaries when the teacher–student capacity gap is excessive [Mirzadeh et al.](https://ojs.aaai.org/index.php/AAAI/article/view/5963/5819).

### TinyStories: data transformed for a small learner

**TinyStories (2023):** GPT-3.5 and GPT-4 generated short English stories, used to train Transformers around **1M–35M parameters**, including one-layer models. The authors report coherent multi-paragraph stories at unexpectedly tiny scales and say all model training experiments were performed on a single V100, each taking at most **30 hours** [TinyStories](https://arxiv.org/abs/2305.07759).

It does **not** establish a matched *logit-KD-versus-CE* win. Instead it suggests a relevant strategy: turn raw complex prose into short, simple, repetitive, explicit sentences that a tiny core and hashed n-gram store can absorb. For factual QA, grounded mini-articles (“Canberra is the capital of Australia”) may be friendlier training targets than low-frequency facts embedded in long, noisy pages. This last claim is an engineering **hypothesis**, not a measured TinyStories or Engram comparison.

### DistilGPT-2: useful cautionary baseline

The original model description gives **124M GPT-2** distilled to **82M DistilGPT-2**. On WikiText-103, reported perplexity was **16.3** for GPT-2 versus **21.1** for DistilGPT-2; the distillation ran on **8 × 16GB V100 GPUs for 168 hours**. Token-level KD yielded a useful compact causal model, but did not reach teacher perplexity [official DistilGPT-2 model card](https://huggingface.co/distilbert/distilgpt2).

### MobileLLM and quantization

MobileLLM's main 2024 result is architectural: **125M** and **350M** students improve average zero-shot accuracy over comparison models by **2.7** and **4.3 points**, respectively; layer sharing adds about **0.7** and **0.8 points**. Those are **not** claims of a pure KD improvement [MobileLLM](https://arxiv.org/abs/2402.14905).

MobileLLM-Pro's official release uses QAT incorporating *self-knowledge distillation*. It reports approximately **34 points** average regression under its groupwise PTQ configuration, compared with **1.5 points** under QAT; instruction-finetuning QAT regressed by **less than one point**. This is evidence that KD-like supervision and QAT can coexist, not a measurement for a 20M INT4 hashed-memory model [MobileLLM-Pro](https://huggingface.co/facebook/MobileLLM-Pro).

### Other 10–50M LM work

The direct causal-LM evidence in this precise range is sparse. The existing independent Tensor64 Topic A v2 audit at [2026-10-17_gap_A_distillation_schedules_v2.md](2026-10-17_gap_A_distillation_schedules_v2.md) cites **Teaching Tiny Minds / DistilledGPT-44M**, BabyLM self-distillation and masked-encoder examples (TinyBERT, MobileBERT and AutoDistill). That audit provides more precise 44M causal KD deltas and a MobileLLM *negative/neutral direct KD ablation* not isolated in the first ChatGPT research report. Consult it before declaring any result definitive. Exact 10–25M causal KD improvement under Tensor64's QAT + 8K tokenizer + hashed-memory recipe: **not stated**.

## 2. Distillation scaling laws and capacity matching

Busbridge et al.'s 2025 *Distillation Scaling Laws* fits student loss using student size/data and teacher quality. At fixed student size, stronger teachers help only up to a point; past that point the small student can do **worse**. Teacher achieved validation loss is a more informative teacher-selection variable than raw parameters [Busbridge et al.](https://arxiv.org/html/2502.08606v2).

The research report's principal student sizes are roughly **1B, 3B, 10B and 30B**; the independent repository review identifies additional controlled sizes starting as low as **143M**. Neither supplies a directly fitted **20M optimum**, and it would be unsound to extrapolate an exact parameter ratio.

**When does KD beat plain pretraining at fixed student compute?** The primary paper distinguishes two cost models:

- If a teacher already exists or its historical training cost can be amortized across many students, distillation can improve compute efficiency below a student-size-dependent break-even point, especially with limited student data/compute.
- At sufficiently high student compute, ordinary supervised pretraining catches up and can surpass distillation.
- If a bespoke teacher must be trained solely for **one** student and its full training cost is charged, supervised training tends to be preferable.

For Tensor64, published teachers already exist, but **teacher inference is not free**. A large CPU-offloaded teacher has little justification without benchmarked accuracy *per emitted, accepted example* and a comparison to a smaller GPU-resident teacher.

**Optimal teacher parameter count for a 20M core:** **not stated**. The justified procedure is to compare candidate teacher quality on the same filtered English domain, run bounded student pilots, and optimize student factual QA per total student + teacher GPU-hour. Stronger is not automatically better.

Busbridge et al. report **temperature T=1** as best in their tested regime and discuss why earlier recipes often used T=2–4. Use **T=1 as a pilot default**, not as a proven optimum for an 8K-vocabulary 20M QAT student. The 2025 scaling-law paper is the source for the reported result [paper](https://arxiv.org/abs/2502.08606).

## 3. Logit KD, sparse caching, loss selection and throughput

### Avoid naïve top-k KD

*Sparse Logit Sampling: Accelerating Knowledge Distillation in LLMs* argues that naïve top-k truncation produces a **biased estimator** of the teacher target, worsening performance/calibration. It presents an unbiased-in-expectation importance-sampling method, Random Sampling Knowledge Distillation (RSKD). Across its **300M–3B students**, sparse distillation was competitive with full KD and added **under 10% training overhead** versus CE. That overhead is **not measured at 20M** [Sparse Logit Sampling](https://arxiv.org/abs/2503.16870).

Verdict: **reject naïve renormalized top-k**; if sparsity matters, investigate a principled sampled objective, with the separate cross-tokenizer problem still unsolved.

### Explicit sparse-logit cache arithmetic

The following are **calculated**, not reported training measurements, and count *teacher token positions*, which may differ from the number of student positions. One retained item consists of FP16 logit/probability (2 bytes) plus either uint16 ID (2 bytes) or uint32 ID (4 bytes). An optional two-byte tail-mass scalar costs another **2 GB per billion positions**. Decimal GB, before compression, input tokens, metadata, alignment indexes, and filesystem/container overhead:

| Cached top-k | uint16 ID + fp16 value | + tail scalar | uint32 ID + fp16 value | + tail scalar |
|---|---:|---:|---:|---:|
| k=8, 1B positions | 32 GB | **34 GB** | 48 GB | **50 GB** |
| k=16, 1B positions | 64 GB | **66 GB** | 96 GB | **98 GB** |
| k=32, 1B positions | 128 GB | **130 GB** | 192 GB | **194 GB** |
| k=8, 3B positions | 96 GB | **102 GB** | 144 GB | **150 GB** |
| k=16, 3B positions | 192 GB | **198 GB** | 288 GB | **294 GB** |
| k=32, 3B positions | 384 GB | **390 GB** | 576 GB | **582 GB** |

The uint16 case only works if the *teacher* vocabulary fits its range. The student's own 8,192-token vocabulary does not make teacher token IDs fit into uint16. By comparison, the **student-retokenized text** requires only uint16 token IDs, or **2 GB per 1B student tokens**, excluding metadata.

### Teacher forward scoring versus autoregressive generation

A genuine one/two-4090 throughput for a selected teacher running **teacher-forced forward-only scoring** is **not stated** in the report's papers. It depends on teacher family, batch/sequence geometry, quantization, GPU residency, and software. Teacher prefill is an imperfect proxy and decode tokens/s is a different operation.

Let r_s = measured **thousands of scored tokens/s** and r_g = measured **thousands of newly generated tokens/s** on one teacher GPU. Then calculated GPU-hours (before overhead) are:

- Forward scoring **1B** teacher tokens: **277.78 / r_s** hours.
- Forward scoring **3B** teacher tokens: **833.33 / r_s** hours.
- Forward scoring a **100M** token pilot: **27.78 / r_s** hours.
- Generating **50M** teacher output tokens: **13.89 / r_g** hours.
- Generating **150M** teacher output tokens: **41.67 / r_g** hours.

These are formulas, **not estimates of actual 4090 teacher throughput**; teacher model throughput is **not stated**. Synthetic generation also incurs prompt/prefill, filtering, retries and verification; the formulas are output-token lower bounds.

### Temperature and hard-label mixing

For a compatible tokenizer teacher, compare hard CE with a mixed KD objective; use T=1 initially based on the scaling-law study, then evaluate other temperatures experimentally. Preserve hard CE rather than replacing it entirely. With very different tokenizers, ordinary positional KL is not well-defined without a mapping/alignment or a shared unit such as bytes.

For cross-tokenizer ALM, the authors use:

\[
L = L_{\mathrm{CE/SFT}}+\beta L_{\mathrm{ALM}}, \qquad \beta=1
\]

in their main study [ALM](https://arxiv.org/html/2503.20083v2). A proposed Tensor64 **pilot**, not a verified recipe, is **beta=1, T=1**, with otherwise identical baseline data and a 100M-token fork.

## 4. Cross-tokenizer distillation for the 8,192-token vocabulary

**Sequence-level KD** simply writes teacher-generated UTF-8 text and retokenizes it with the student tokenizer. No logits need to be mapped across teacher vocabulary and student token boundaries. This matters because the selected teacher's subwords and the custom 8K student subwords generally have different positions and token counts.

**Universal Logit Distillation (ULD)** uses an optimal-transport-style transfer loss for differing vocabularies. The published students include **OPT-350M, Pythia-410M and BLOOMZ-560M**. In the authors' reported aggregates, extractive-QA score improves **72.03 → 74.33**, generative QA **32.94 → 33.65**, and summarization **26.09 → 27.14**, versus teacher-generated-text training. The paper also describes dataset-size and student-size efficiency results. These students remain more than an order of magnitude above the 20M dense core [ULD](https://arxiv.org/html/2402.12030v3).

**DSKD and MinED** are alignment approaches that address mismatched tokenizations. They are serious baselines at multi-billion scales, but adding their alignment and compute overhead for the first 20M implementation is not yet justified.

**Approximate Likelihood Matching (ALM)** represents cross-tokenizer output likelihoods at shared byte-level chunks and handles difficult subword/byte mismatch. Published tokenizer-transfer comparison: Llama 3.2 3B to a byte tokenizer averaged **45.5 SFT**, **47.6 DSKD**, **46.9 MinED**, **55.0 ALM+SFT**, **53.8 pure ALM**. Gemma 2 2B to another subword tokenizer averaged **47.7 SFT**, **53.9 DSKD**, **45.7 MinED**, **59.8 pure ALM** [ALM](https://arxiv.org/html/2503.20083v2).

In a more ordinary large-to-smaller-student 8B→2B math experiment, **SFT 47.7**, **DSKD 47.1**, **MinED 48.2**, **pure ALM 44.6**, and **ALM+SFT 49.0**. ALM+SFT beat SFT by **1.3** points while pure ALM did worse. The paper uses **beta=1** for its main runs, and notes instability for DSKD at beta=3 in an ablation. In its reported TPU transfer setting, relative to SFT's **10.6 TFLOPs**, DSKD used **15.5 (+46%)**, MinED **13.4 (+26%)**, and ALM / ALM+SFT **13.3 (+25%)**. Peak memory overheads were about **+37%**, **+79%**, **+5%** and **+10%** respectively. These are *reported in that experiment*, not RTX 4090 estimates or 20M observations [ALM](https://arxiv.org/html/2503.20083v2).

**Verdict for an 8K vocabulary:** prefer sequence-level text KD as the default. ALM+CE is the most interesting optional cross-tokenizer logit *pilot*, but the best transfer method at 20M is **not stated**. Try a short pilot and abandon the approach if gains do not survive the small capacity/budget. Full-corpus logits should not be the starting point.


## 5. Interactions with QAT, hashed memory, SFT, DPO and verbosity

### Quantization-aware training

There is no primary evidence that KD and QAT must conflict. MobileLLM-Pro explicitly combines full-precision self-teacher supervision with QAT. Its reported average PTQ/QAT regressions are very different in its chosen evaluation: about **34 points PTQ**, **1.5 QAT**, with instruction-QAT **under one point** [MobileLLM-Pro model card](https://huggingface.co/facebook/MobileLLM-Pro). Do not transfer these absolute deltas to Tensor64.

**Proposed Tensor64 implementation:** compute CE and any auxiliary distillation objective on the *same fake-quantized student forward path* used for the deployed target, leaving the teacher full precision. This makes quantization noise part of the learned student and avoids needing to rescue a separately distilled high-precision model after conversion. Where distillation is used, retain CE against observed tokens, particularly if the teacher is overconfident or more expressive than the student. The direct cross-tokenizer evidence favors ALM+SFT over pure ALM in an 8B→2B setting [ALM](https://arxiv.org/html/2503.20083v2).

### Hashed n-gram conditional memory / DeepSeek Engram

The 2026 DeepSeek *Conditional Memory via Scalable Lookup* (“Engram”) paper introduces static hashed n-gram conditional memory, tokenizer compression, multi-head hashing, contextual gating and integration into the residual/model stream. Its large-scale **27B-parameter memory** comparison reports improvements over an iso-parameter/iso-FLOP MoE baseline, including **+3.4 MMLU**, **+4.0 CMMLU**, **+5.0 BBH**, **+3.7 ARC-Challenge**, **+3.0 HumanEval**, and **+2.4 MATH**, with a multi-query needle-in-a-haystack score changing from **84.2 to 97.0** [Engram paper](https://arxiv.org/abs/2601.07372), [HTML](https://arxiv.org/html/2601.07372v1).

**Does KD help or hurt a 67M INT4 hashed table coupled to a 20M core? Not stated.** The Engram paper does not report a controlled KD experiment. Active hash rows and gates should receive CE/KD gradients, but collisions between unlike surface forms can cause incompatible signals. That collision issue is a Tensor64 hypothesis, not a published measurement.

**Proposed training policy:** leave the memory rows and residual gate trainable during ordinary CE, fact-dense synthetic-data training and sequence-KD phases. Log gate magnitude, row-hit entropy, collisions, factual-QA deltas and teacher-rewritten-example utilization. Do not freeze the table merely because a late distilled phase is active without an ablation.

Fact-dense grounded text may give the sparse table more repeated lexical contexts linking entities and facts. That is a plausible *mechanism*, not an established guarantee that the Engram table “memorizes facts better under KD.”

### Instruction SFT and preference optimization

Pretraining logits mostly impart a broad language distribution. Instruction style, short factual answers and output contracts are much more naturally communicated by **short, curated prompt–response pairs**:

- Ground prompts and answers to trusted source passages, including an “unknown/insufficient evidence” answer when appropriate.
- Generate short direct answers, reject unsupported facts, cap targets at **96 student tokens** and record token counts after the student's tokenizer runs.
- Avoid “Certainly,” long preambles, unnecessary repeated questions, chain-of-thought traces and verbose multi-paragraph explanations.
- Keep SFT prompt count, student steps, quantization and architecture fixed when replacing answer targets in an ablation.
- Measure multiple-choice accuracy, free-form exact match, unsupported-claim rate, instruction adherence and 50th/95th percentile answer length.

These are proposed controls. A direct **20M causal-model DPO-after-KD** improvement is **not stated** in the reviewed literature. Prefer ordinary SFT first; run DPO only if a specified held-out failure mode merits preference optimization.

### Teacher verbosity transfer

A student optimized against teacher-written sequences imitates their length, preambles and style along with their facts. Thus unconstrained sequence KD can import verbosity. An exact quantitative verbosity-inheritance coefficient for a 20M model is **not stated**. Treat short-answer format as an *input data quality gate*. The 96-token maximum must be applied under the student's tokenizer, not assumed from the teacher's token count.

## 6. Training schedules: WSD, annealing and weight averaging

### MiniCPM WSD and WSD-S

The [MiniCPM technical report](https://arxiv.org/abs/2404.06395) presents **Warmup–Stable–Decay (WSD)**: a warmup, a long stable high-learning-rate training phase, and a final decay. It is intended to support extensible pretraining and continued/domain-adaptive training from a stable checkpoint, rather than locking a complete cosine schedule in advance.

The exact WSD warmup/stable/decay proportions optimal for a 20M 1–5B-token QAT student are **not stated**. In the ChatGPT report's retrieved primary sources, an authoritative *WSD-S* specification and matched tiny-causal-LM quantitative result were **not stated**. These uncertainties should not be silently filled by secondary blogs. Use a reproducible WSD baseline and test schedule details separately from KD.

### SmolLM2, SmolLM3 and OLMo 2

[SmolLM2](https://arxiv.org/html/2502.02737v1) describes annealing experiments from a **3T-token** checkpoint, applying an LR that **linearly decays to zero** on a higher-quality/domain-specific mixture. This supports a general high-quality tail curriculum, **not** transplanting a 3T-scale absolute schedule into 20M training.

For **SmolLM3**, the ChatGPT report did **not** recover primary-source schedule/token-count details sufficiently reliable to quote, so precise anneal percentages and token counts: **not stated**.

[OLMo 2](https://arxiv.org/html/2501.00656) explicitly uses a late specialized **Dolmino Mix 1124**. The technical report uses **50B** anneal tokens for the **7B model**, **100B** for **13B** under its chosen step/batch relation, and studies a **300B** long anneal for 13B. These are reported at larger scales; nothing about them proves an optimal 20M token fraction.

**Proposed Tensor64 schedule:** reserve the final **5–10%** of the student token budget for a clean, fact-heavy anneal, with a deliberately lower/decaying LR. That fraction is a proposed *engineering range*, not a measured optimum from MiniCPM, SmolLM2 or OLMo 2. When comparing KD itself, hold the anneal constant in the baseline and treatment.

### Late checkpoint averaging

[Latest Weight Averaging (LAWA)](https://arxiv.org/abs/2209.14981) averages several recently saved checkpoints. In its RoBERTa-Base / WikiText-103 discussion the authors report up to roughly **30 GPU-hours** of earlier-equivalent training progress with checkpoint averaging. It is sub-billion-parameter *encoder* evidence, not a 20M causal QAT demonstration.

A cheap Tensor64 follow-up is to average a handful of nearby late-decay checkpoints and compare with the best single checkpoint using the identical eval suite. Do not average across radically different mixtures, incompatible quantization states, or pre- versus post-SFT weights without controlled testing. Exact advantage of LAWA, EMA or model soups for 20M autoregressive INT4+Engram models: **not stated**.

## 7. Synthetic textbook, story and fact data versus logits

**Cosmopedia** released **over 30 million** generated documents and around **25B tokens**, using **Mixtral-8x7B-Instruct-v0.1** to create textbooks, stories, blog-style writing and instructional text. Its generation code and corpus are published [Cosmopedia repository](https://github.com/huggingface/cosmopedia), [Hugging Face technical account](https://huggingface.co/blog/cosmopedia).

Cosmopedia does **not** provide a directly matched 20M fact-QA gain against logit KD. The advantage is operational: once generated, filter the documents and retokenize them with the 8K student tokenizer, then train by ordinary CE. Existing material requires no fresh teacher decode; generated material can be cached as compact student token IDs.

**TinyStories** is the strongest near-target-scale precedent for synthetic language tuned to tiny-model capacity [TinyStories](https://arxiv.org/abs/2305.07759). Its lesson is about syntax, distribution and learnability, **not** that a story corpus guarantees high factual knowledge.

For Tensor64, favor **grounded rewrites** over unconstrained teacher invention. Feed a verified Wikipedia/reference or fact database passage to a teacher; request a short self-contained factual explanation in clear English; retain source IDs, license/provenance and fact-checkable named entities; verify against source text where feasible; reject unsupported statements, code, math, non-English text and evaluation-set leakage. Maintain train/eval document and answer separation. This is an engineering recommendation, not a reported Cosmopedia result.

A controlled 10–50M causal-LM comparison of **knowledge-graph-to-text** pretraining versus raw text or logits KD is **not stated** among the retrieved 2023–2026 sources. Generating grammatical sentences from Wikidata-like triples is promising as a targeted *test*, but could produce brittle templates or leakage. Score held-out paraphrases and relational generalization rather than only memorized surface-form recall.

## 8. Decision table

**Important:** numbers in the Evidence column are *published for other model/settings*; costs in the Cost column are **calculated from Tensor64's owner-provided 180k student tokens/s** or marked **not stated** where local measurement does not exist.

| Technique | Evidence at <1B parameters, with numbers and primary source | Fit for Tensor64 | Estimated cost on 1–2 × RTX 4090 (GPU-hours and storage) | Verdict |
|---|---|---|---|---|
| **Sequence-level KD / teacher rewrites** | Baby Llama **58M** beats comparably sized nondistilled student and teachers in BabyLM's 10M-word regime [Baby Llama](https://arxiv.org/abs/2308.02019). TinyStories succeeds at **~1–35M** [TinyStories](https://arxiv.org/abs/2305.07759). | **Excellent**: tokenizer-agnostic, target length controllable, aligned with English-only fact training and Engram. | Same student token count means **0 additional student training hours**; teacher generation rate/hours **not stated**; uint16 IDs **2 GB / 1B student tokens**, excluding metadata. | **ADOPT**, bounded and grounded |
| **Grounded textbook/fact synthesis** | Cosmopedia **25B tokens / >30M files** [official repo](https://github.com/huggingface/cosmopedia); TinyStories near-target-scale synthetic-text evidence. | **Excellent** for short source-verified facts; synthetic hallucination risk must be controlled. | Teacher generated-token time **13.89/r_g h for 50M**, **41.67/r_g h for 150M**; r_g measured in thousands tok/s and is **not stated**. | **ADOPT** modest fraction |
| **Ordinary soft-label/full-logit KD** | MiniLM **17M** ordinary KD **74.4** versus specialized MiniLM **78.1**, encoder metrics [MiniLM](https://arxiv.org/abs/2002.10957); DistilGPT-2 **82M** PPL **21.1** vs teacher **16.3** [model card](https://huggingface.co/distilbert/distilgpt2). | Tokenizer mismatch makes ordinary per-position KL unavailable. | Full teacher scoring rate **not stated**; dense teacher distribution storage excessive. | **TEST only** where alignment solved |
| **Teacher-assistant KD** | MiniLM+assistant averages **78.6/80.3/82.1** at **17/19/22M**, modestly above MiniLM alone [MiniLM](https://arxiv.org/abs/2002.10957), [TAKD](https://ojs.aaai.org/index.php/AAAI/article/view/5963/5819). | Encouraging capacity match, but training a bespoke assistant may spend more than it saves. | Assistant-training hardware hours **not stated**; must charge to experiment or reuse across students. | **TEST if reusable** |
| **Naïve cached top-k KD** | Sparse Logit Sampling finds biased truncated targets / calibration problems [paper](https://arxiv.org/abs/2503.16870). | **Poor**, especially with incompatible teacher/student token counts. | For **1B** teacher positions uint16 IDs + FP16 + tail: **34/66/130 GB** at k=8/16/32; uint32: **50/98/194 GB**. Triple at 3B. | **REJECT** |
| **RSKD unbiased sparse sampling** | Competitive at **300M–3B students**, **<10%** student-side overhead in study [paper](https://arxiv.org/abs/2503.16870). | Interesting if alignment and sampling unbiasedness are preserved; untested at 20M. | Teacher forward cost **not stated**; student overhead number not verified at 20M; sampled cache format dependent. | **TEST** |
| **ULD cross-tokenizer KD** | **350M–560M** students, extractive QA **72.03→74.33** versus text-based training [ULD](https://arxiv.org/html/2402.12030v3). | Solves tokenization in principle, but still ≥ order-of-magnitude larger students. | Actual 4090 teacher+alignment cost **not stated**. | **TEST, not full run** |
| **DSKD / MinED** | In one **8B→2B math** transfer: SFT **47.7**, DSKD **47.1**, MinED **48.2** [ALM comparison](https://arxiv.org/html/2503.20083v2). | Complexity likely disproportionate to 20M and 8K vocab; no direct <1B result in this comparison. | **Reported elsewhere:** +46% DSKD TFLOPs, +26% MinED; +79% memory for MinED in the cited setting. RTX 4090 hours **not stated**. | **REJECT for first run** |
| **ALM + CE** | **8B→2B** math: **49.0 ALM+SFT vs 47.7 SFT**; severe mismatched tokenizer transfers also improve [ALM](https://arxiv.org/html/2503.20083v2). | Best-looking cross-tokenizer logit candidate, but no direct 20M evidence. | Study reported about **+25%** TFLOPs, **+10%** memory for ALM+SFT in its experimental setting; 4090 hours **not stated**. | **TEST 100M tokens** |
| **125B CPU-offloaded online logits** | Capacity gap is U-shaped; optimal teacher for 20M **not stated** [Busbridge](https://arxiv.org/abs/2502.08606). | Extreme capacity gap and severe CPU-offload bottleneck. | Teacher scoring/generation 4090 throughput **not stated**; don't claim a fake value. | **REJECT as default** |
| **QAT + KD** | MobileLLM-Pro self-KD QAT **~1.5-point** quantization regression vs **~34** PTQ under its tested setup [official card](https://huggingface.co/facebook/MobileLLM-Pro). | Very compatible with mandatory quantized deployment, but direct Tensor64 results absent. | QAT is already in student baseline; **incremental KD GPU-hours not stated**. | **ADOPT QAT; TEST KD** |
| **KD into n-gram/Engram memory** | Large-scale Engram reports **+3.4 MMLU, +3.7 ARC-C, +5.0 BBH**, but no KD experiment [Engram](https://arxiv.org/abs/2601.07372). | Promising but collisions, active-row gradients and gating make effect uncertain. | Extra table storage already in architecture; interaction/training overhead **not stated**. | **TEST via controlled data-KD** |
| **WSD + high-quality late decay** | MiniCPM WSD [paper](https://arxiv.org/abs/2404.06395); SmolLM2 LR-to-zero anneals [paper](https://arxiv.org/html/2502.02737v1); OLMo 2 Dolmino late mixture [paper](https://arxiv.org/html/2501.00656). | Strong schedule/data-quality candidate independently of KD. | At fixed token budget, **0 incremental student tokens**; scheduler overhead negligible relative to baseline, not measured. | **ADOPT as controlled baseline policy** |
| **LAWA checkpoint averaging** | RoBERTa-Base/WikiText-103 reported up to **~30 GPU-hours** saved to comparable progress [LAWA](https://arxiv.org/abs/2209.14981). | Low-cost postprocessing; evaluate, don't assume. | **0 new training GPU-hours**, plus one averaging pass and checkpoints; exact MB/GB depends on saved precision/table state and is **not stated**. | **TEST** |

### Ranking of the three highest-value single-variable experiments

These are **judgmental rankings**, *not* literature-measured improvement-per-GPU-hour predictions. All experiments fork a well-characterized baseline and preserve the student architecture, QAT, tokenizer, total training tokens/steps, optimizer, learning-rate schedule, held-out split and SFT policy, except for the *single stated variable*. Record wall-clock and GPU time for **teacher work as well as student work**.

#### Rank 1: replace 5% of pretraining text with grounded teacher-rewritten facts

**Only variable:** pretraining mixture content. For **1B** total student tokens replace exactly **50M** raw tokens; for **3B**, replace **150M**. Keep the same number of student tokens and schedule. Use trusted source passages, a selected 3–8B GPU-resident instruction teacher, source-attributed rewrites, tokenizer-specific token counting, decontamination and fact verification. Require short declarative English. Evaluate matched perplexity plus multiple-choice, short free-form exact match, paraphrase generalization, calibration and Engram gate activity.

The proposed **5%** is an experimental dosage, not a literature optimum. Expected student training overhead is **zero at equal token budget**, but teacher decoding is charged separately. The motivating tiny-model evidence is [TinyStories](https://arxiv.org/abs/2305.07759) and [Baby Llama](https://arxiv.org/abs/2308.02019).

**Primary stop condition:** no reliable QA gain on held-out facts, a factuality/provenance failure, or teacher-generated accepted-fact yield too expensive.

#### Rank 2: final-100M-token loss-only ALM+CE pilot

**Only variable:** loss function on the final **100M** student tokens. Fork the same checkpoint and replay identical baseline data/order/schedule. Compare plain CE with:

\[
L = L_{\mathrm{CE}} + L_{\mathrm{ALM}}, \quad \beta=1,\ T=1.
\]

Use the same student QAT forward path and score the same texts with a small compatible teacher, accounting for alignment/scoring. **Beta=1** matches ALM's reported main configuration; **T=1** is the Busbridge experimental default; neither is validated at 20M [ALM](https://arxiv.org/html/2503.20083v2), [Busbridge](https://arxiv.org/abs/2502.08606).

**Primary stop condition:** no repeatable held-out factual-QA or CE improvement after including teacher GPU-hours, or instability from token alignment/capacity gap. Do **not** upscale to billions of cached logits without this evidence.

#### Rank 3: sequence-distill short SFT answer targets

**Only variable:** SFT target answers. Keep *the same prompts*, number of examples, optimization steps and architecture. Replace the existing answer text with teacher-generated, source-checkable direct answers that fit **≤96 student tokens**. Train by ordinary SFT CE. Track factual EM/MCQ, formatting/exact instruction adherence, clean EOS, unsupported facts, median/95th-percentile length and verbosity/preamble rate.

This is conceptually the cheapest student-side KD strategy, avoids the teacher/student tokenizer problem, and targets behavior visible on the Nintendo 64. Teacher generation cost is still charged and its local throughput is **not stated**.

**Primary stop condition:** behavior/accuracy does not improve, or distilled targets import teacher mistakes/verbosity.

**Very low-cost follow-on:** compare a late-decay LAWA averaged checkpoint to the best single checkpoint using exactly the same scorecard. Run it as a separate postprocessing ablation, not one of the three above.

## 9. Recommended teacher and pipeline

### Teacher selection

**Fact/text and SFT generator:** start with the strongest **3–8B instruction model** that fits entirely on a 4090 and wins a same-prompt, *short factual* teacher-validation suite. This is a proposed selection rule, not a claim that 3–8B is mathematically optimal. A **1.7B** throughput-first candidate such as SmolLM2-1.7B-Instruct is also reasonable if it wins on accepted correct examples per hour [SmolLM2](https://arxiv.org/html/2502.02737v1). Compare candidates on a few hundred identical source-grounded question/answer prompts, factual correctness, concise-output compliance and measured generation/prefill throughput. Do not select by size alone.

**Logit pilot teacher:** first screen an existing **0.5–1.5B** base/instruction teacher against one around **3B**. Evaluate achieved domain loss and short student pilot results. There is no published optimum for the 20M core, so keep teacher size an empirical factor rather than a fixed rule [Busbridge](https://arxiv.org/abs/2502.08606).

**125B with CPU offload:** only use for a narrow, controlled *quality-delta* study if its accepted, independently verifiable fact generation materially exceeds the fastest resident teacher after pricing CPU/offload inference. Never make a 125B online-teacher call part of every student pretraining step by default.

### Practical training pipeline

1. **Base phase:** train 10–25M shared-loop dense core and ~67M hashed table jointly under the deployment-relevant QAT path, using CE and the fixed 8K vocabulary on filtered English. No online teacher.
2. **Grounded distilled data:** initially replace **5%** of student token budget (not add 5% more student work) with teacher-rewritten, independently sourced factual passages. Preserve source IDs, provenance, duplicate controls and QA contamination exclusions. English-only text; exclude math, code, non-English and unwanted persona/style boilerplate.
3. **Late high-quality anneal:** under a WSD-like resumable stable→decay trajectory, enrich the proposed **final 5–10%** with the cleanest text and source-grounded facts. Keep this schedule identical between plain-pretraining and KD ablations so improvements cannot be attributed to an unintended schedule change.
4. **Optional logits:** only after establishing the plain baseline, fork an identical checkpoint and test **100M** tokens of CE+ALM. Do not use naïve top-k. If teacher scoring is too expensive, stop rather than assuming a sparse cache alone fixes tokenizer alignment.
5. **Concise SFT:** teacher-written direct answers with **≤96 student-token** targets and verified correctness. Avoid chain-of-thought, verbosity and unsupported claims.
6. **Preference tuning only if needed:** run DPO only against a measured persistent failure that ordinary concise SFT does not fix. Direct tiny-causal-LM DPO-after-KD benefit: **not stated**.
7. **Checkpoint selection:** evaluate the best final checkpoint and optionally LAWA of several nearby decay-phase checkpoints. Keep the one that wins held-out factual, instruction and physical-inference scorecards.

### Online vs cached logits vs sequence-level KD

**Default:** **offline sequence-level generation/rewrite**, then plain CE on student-retokenized text. This has the simplest engineering contract, reproducible data artifacts, no alignment burden, and compact storage. It also allows source-level QA and policy filters before a fact becomes part of the student.

**Second choice:** **bounded online/streamed teacher forward scoring** during a **100M-token ALM+CE pilot**, if measured GPU cost and tokenizer alignment are acceptable. This avoids storing hundreds of gigabytes of incorrect/sparse logits before knowing whether the objective helps.

**Do not adopt:** production-scale **cached naïve top-k** logits or 125B CPU-offloaded per-token online KD. An importance-sampled scheme is a later option only if its estimator and cross-tokenizer mapping can be implemented and tested correctly.

## 10. Compute and storage budget for 1B and 3B student tokens

### Student time calculated from the owner's throughput assumption

At a user-provided **180,000 aggregate student tokens/s**:

\[
1{,}000{,}000{,}000/180{,}000/3600 = \mathbf{1.5432\ hours}
\]

\[
3{,}000{,}000{,}000/180{,}000/3600 = \mathbf{4.6296\ hours}
\]

These are **wall-clock training hours**, assuming this throughput applies to the exact QAT+Engram configuration, context, batch and device count throughout the run. They are not measured by the cited KD literature. If throughput is on **one** 4090, these are approximately **1.54** and **4.63 GPU-hours**; if it is aggregate across **two** 4090s, they represent approximately **3.09** and **9.26 GPU-hours** respectively.

The independent Tensor64 repo audit records specific L220/L231 student measurements, which should supersede the generic 180k assumption in actual scheduling when comparable [Topic A v2](2026-10-17_gap_A_distillation_schedules_v2.md).

### Calculated cost summary

Define r_s and r_g as **measured teacher thousands of tokens/s**, scored teacher-forced and autoregressively generated respectively. Neither is provided for a named teacher/4090 configuration.

| Work item | 1B-token student | 3B-token student | Storage / interpretation |
|---|---:|---:|---|
| Plain/QAT student training | **1.54 wall h** at 180k tok/s | **4.63 wall h** | Student data and checkpoints, size implementation-specific |
| Replace 5% with grounded generated text | **50M** generated student tokens; teacher output-only cost **13.89/r_g h** | **150M**; teacher output-only cost **41.67/r_g h** | uint16 retokenized generated text **0.10 GB / 0.30 GB** (without metadata, prompt text, provenance, compression) |
| Score whole corpus with teacher | **277.78/r_s h** | **833.33/r_s h** | Cache optional; model throughput **not stated** |
| Naïve k=8 cache, uint16 IDs/FP16 scores/tail | depends on scoring | depends on scoring | **34 GB / 102 GB** |
| Naïve k=16 cache, uint16 IDs/FP16 scores/tail | depends on scoring | depends on scoring | **66 GB / 198 GB** |
| Naïve k=32 cache, uint16 IDs/FP16 scores/tail | depends on scoring | depends on scoring | **130 GB / 390 GB** |
| Same k=8/16/32 with uint32 teacher IDs | depends on scoring | depends on scoring | **50/98/194 GB** at 1B; **150/294/582 GB** at 3B |
| 100M-token ALM pilot | Teacher **27.78/r_s h** + forked student training | Same bounded pilot first | Avoid cache if feasible; reported TPU ALM loss overhead +25% TFLOPs, but **4090 overhead not stated** |
| Short answer SFT KD | exact student examples/tokens **not stated** | same | Ordinary text or student-token ID storage; generation throughput **not stated** |
| LAWA | no second training run | no second training run | Several extra checkpoints and one averaging pass |

All GB figures use decimal units. The top-k storage figures are for **teacher-token positions**, not automatically matched student-token positions. Costs omit generation prefill, output verification, duplicate rejections, retries, memory pressure, software scheduling, GPU contention and I/O. The student's 180k tok/s should be validated on the actual active QAT path rather than assumed universal.

### How to obtain defensible local teacher costs

Before allocating tens or hundreds of millions of generated/scored teacher tokens:

1. Select one installed, GPU-resident named teacher and engine/quantization configuration.
2. Time batched **forward-only scoring** separately from autoregressive **new-token generation**, on representative English source passages and short target answers.
3. Record total prefilling/scoring tokens, newly generated tokens, accepted *verified* examples per hour, real GPU allocation, wall clock and model residency.
4. Multiply by the explicitly chosen token target, add prompt/prefill and retry overhead, and compare *incremental QA score per teacher + student GPU-hour*.
5. Refuse extrapolation from a 125B decode tokens/s number into a forward-only scoring rate; those are different measurements.

## 11. Final recommendation and uncertainty ledger

For the first serious Tensor64 build:

\[
\boxed{
\text{Clean compact CE data}
\;>\;
\text{Grounded sequence KD}
\;>\;
\text{Concise SFT KD}
\;>\;
\text{High-quality late anneal (controlled)}
\;>\;
\text{cross-tokenizer ALM pilot}
\;>\;
\text{bulk teacher logits}
}
\]

This is a **proposed engineering priority**, not a published universal ranking. The actual schedule must hold one variable constant at a time: a high-quality late anneal is a compelling baseline improvement *independent* of distillation, whereas grounded sequence KD and ALM are the causal questions to test.

**Evidence-supported:** small students can benefit from structured teacher signals; stronger teachers can be worse because of a capacity gap; synthetic distributions can be learned by tiny LMs; sophisticated cross-tokenizer logits sometimes outperform teacher-generated text at much larger sizes; naïve top-k truncation can bias the KD target; QAT can coexist with self-distillation [MiniLM](https://arxiv.org/abs/2002.10957), [Busbridge](https://arxiv.org/abs/2502.08606), [TinyStories](https://arxiv.org/abs/2305.07759), [ULD](https://arxiv.org/html/2402.12030v3), [ALM](https://arxiv.org/html/2503.20083v2), [Sparse Logit Sampling](https://arxiv.org/abs/2503.16870), [MobileLLM-Pro](https://huggingface.co/facebook/MobileLLM-Pro).

**Not stated / unvalidated at 20M:** optimal teacher size; winner among KD/plain CE for 1–5B student tokens with 8K vocab and QAT; ALM/ULD quality or overhead in that regime; sparse Engram memory's response to KD and hash collisions; optimal synthetic mixture fraction; optimal WSD/late-anneal proportions; DPO/EMA/LAWA advantage; model-specific 4090 forward-only throughput.

**Owner-implementation rule:** do not interpret literature figures as a mandate to start a production training/data job. Follow the Tensor64 repository's latest canonical owner requirements, admission gates, active agent ownership and WRX80 resource protections. This report recommends bounded tests and does not authorize interruption of ongoing training, inference, N64 or tape operations.

## Primary-source bibliography

1. *Baby Llama: Knowledge Distillation from an Ensemble of Teachers Trained on a Small Dataset with No Performance Penalty* (2023), https://arxiv.org/abs/2308.02019
2. *Findings of the BabyLM Challenge*, https://arxiv.org/abs/2504.08165
3. *Findings of the Second BabyLM Challenge* (2024), https://arxiv.org/html/2412.05149v1
4. *BabyLlama-2: Ensemble-Distilled Models Consistently Outperform Teachers With Limited Data* (2024), https://arxiv.org/abs/2409.17312
5. *Findings of the Third BabyLM Challenge* (2025), https://aclanthology.org/2025.babylm-main.28/
6. *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers* (2020), https://arxiv.org/abs/2002.10957
7. *Improved Knowledge Distillation via Teacher Assistant* (2020), https://ojs.aaai.org/index.php/AAAI/article/view/5963/5819
8. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* (2023), https://arxiv.org/abs/2305.07759
9. DistilGPT-2 official model card, https://huggingface.co/distilbert/distilgpt2
10. *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases* (2024), https://arxiv.org/abs/2402.14905
11. MobileLLM-Pro official model card (2025), https://huggingface.co/facebook/MobileLLM-Pro
12. *Distillation Scaling Laws* (2025), https://arxiv.org/abs/2502.08606
13. *Sparse Logit Sampling: Accelerating Knowledge Distillation in LLMs* (2025), https://arxiv.org/abs/2503.16870
14. *Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs* (2024), https://arxiv.org/html/2402.12030v3
15. *Cross-Tokenizer Distillation via Approximate Likelihood Matching* (2025), https://arxiv.org/html/2503.20083v2
16. *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* (Engram, 2026), https://arxiv.org/abs/2601.07372
17. *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies* (2024), https://arxiv.org/abs/2404.06395
18. *SmolLM2: When Smol Goes Big, Data-Centric Training of a Small Language Model* (2025), https://arxiv.org/html/2502.02737v1
19. *2 OLMo 2 Furious* (OLMo 2), https://arxiv.org/abs/2501.00656
20. Cosmopedia generation code/dataset, https://github.com/huggingface/cosmopedia
21. Cosmopedia creator's technical post (2024), https://huggingface.co/blog/cosmopedia
22. *Stop Wasting My Time! Saving Days of ImageNet and BERT Training with Latest Weight Averaging* (2022), https://arxiv.org/abs/2209.14981

**Local cross-reference:** [2026-10-17_gap_A_distillation_schedules_v2.md](2026-10-17_gap_A_distillation_schedules_v2.md) independently rechecks more directly causal studies, measured Tensor64 student throughput, and existing experiment admission gates. Where the local audit and the ChatGPT literature report disagree, do not silently replace measured repository evidence with an unchecked generalized interpretation.
