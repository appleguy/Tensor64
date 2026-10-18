# Senior strategy review — Sol v1

2026-10-18 10:50 PDT. Research only; no training, hardware access, or dataset acquisition performed. Baseline: [brief at 76bf56f](2026-10-18_senior_strategy_review_brief_v1.md), [cursor](2026-10-13_principal_architect_cursor.md) top block, last 40 [ledger](ULTRA_DECISION_LEDGER.md) entries, three owner-run Deep Research reports, their [synthesis](2026-10-17_dr_reports_synthesis_v1.md), and [Topic D data survey](2026-10-17_gap_D_open_data_v1.md). The brief's current constraints supersede older context/architecture proposals.

**Recommendation:** expand fresh data and train longer in parallel with targeted post-training. Freeze the present architecture; keep two independent training lanes. The scarce resource is useful, distinguishable learning signal, rather than student GPU throughput.

Evidence labels throughout: **MEASURED** = Tensor64 observations; **CLAIMED** = external paper/card results, not reproduced; **DERIVED** = stated arithmetic; **HYPOTHESIS** = proposed settings, budgets, or expected transfer. All external pages linked below were opened during this review. Proposal numbers are hypotheses unless explicitly derived.

## Q1. What literature replaces further local rediscovery?

Published work settles useful defaults, not the optimum of this particular looped, quantized, memory-augmented model.

| Topic and primary result | Decision and experiment displaced |
|---|---|
| **Epochs:** Muennighoff et al., [Scaling Data-Constrained Language Models](https://arxiv.org/html/2305.16264v3), §§4–6, includes **CLAIMED** models from 10M parameters. Up to four epochs can approximate fresh-data performance at matched compute; further repetition still helps, with diminishing returns. | Stop testing whether repetition is categorically forbidden, or treating four epochs as a hard ceiling. Compare fresh versus repeated data locally; the paper does not identify our optimal epoch count. |
| **Quality/textbooks:** [FineWeb](https://arxiv.org/html/2406.17557v1), educational-filtering experiments, supports selective web filtering; [TinyStories](https://arxiv.org/html/2305.07759v2) demonstrates **CLAIMED** coherent English below 10M parameters on a restricted synthetic distribution. [Cosmopedia's construction report](https://huggingface.co/blog/cosmopedia) provides an inspectable textbook-generation recipe. | Stop recreating raw-web-versus-clean-text baselines and generating a textbook corpus from scratch. Expand screened released sources. TinyStories establishes constrained fluency, not open-domain factuality; textbook demonstrations do not establish a 25M assistant recipe. |
| **Overtraining:** [SmolLM2](https://arxiv.org/html/2502.02737v1), §6, reports **CLAIMED** 135M/2T and 360M/4T training, using consistently high-quality mixtures for the small variants. | Stop using Chinchilla's compute-optimal stopping point as a deployment-quality ceiling. Longer runs are justified, but these corpora include prohibited math/code and do not validate repeating our current corpus indefinitely. |
| **Depth/sharing:** [MobileLLM](https://arxiv.org/html/2402.14905v1), §§2–3, supports deep/thin designs, GQA, tied embeddings and adjacent block reuse at sub-billion scale. | Retain these design priors; postpone another broad depth/width/sharing sweep. Its memory-bound latency argument does not make repeated computation free on N64. Whole-stack looping versus adjacent sharing, and the exact best geometry at our scale, remain unsettled. |
| **Schedules:** [MiniCPM](https://arxiv.org/html/2404.06395v2), §4.3, directly studies **CLAIMED** 36M models and decay branches from stable checkpoints; approximately 10% decay worked in its experiments. | Adopt WSD and save pre-decay checkpoints. Replace independent from-scratch token-budget/cosine sweeps with continuation plus small decay branches. **MEASURED:** our fixed-set WSD NLL 3.1499 versus cosine 3.1766 supports this default. |
| **Four-bit QAT:** [LLM-QAT](https://arxiv.org/abs/2305.17888) supports quantization-aware distillation at larger scales. More directly, [Linger and Lose](https://arxiv.org/html/2609.32902v1), Table 13, reports **CLAIMED** 25M INT4 synthetic-knowledge capacity 0.982/1.016 bits per parameter under cosine versus 1.215 with WSD. | Keep deployment-matched QAT and inspect factual metrics through cooldown. Stop assuming good perplexity proves knowledge retention. These controlled biography results are not a conversion from parameters into millions of real-world facts, nor an INT4 Engram guarantee. Our measured table INT4/INT8 difference is only 0.005 NLL. |
| **Pretraining logit KD:** [Baby Llama](https://aclanthology.org/2023.conll-babylm.24.pdf), §§3–4, reports **CLAIMED** a distilled 58M student beating a matched nondistilled model on limited-data language tasks. [MiniLLM](https://arxiv.org/html/2306.08543v5) supports reverse-KL generation distillation, including 120M students. | Stop debating whether tiny models can benefit from KD; they can. Neither paper establishes gains for our teacher/student gap, vocabulary, or hardware. Replace an immediate full-run logit-KD commitment with a compatibility/cost audit; prioritize sequence KD now. |
| **Hash memory:** [Engram](https://arxiv.org/html/2601.07372v1), architecture/optimization sections, supports multi-head deterministic n-grams, normalized gating, and **CLAIMED** embedding LR 5× with zero weight decay. Its principal experiments are much larger than Tensor64. | Keep already-implemented defaults; drop duplicate LR/normalization “fixes” proposed by prior reports. Freeze orders 2+3, heads 4×64 and 1.5× INT4 rows. **MEASURED:** larger rows improved fixed-set NLL in both seed pairs; free-form gains did not replicate. That local evidence supersedes the earlier “stop scaling rows” prediction. |

The repeat-facts experiment also overrides the earlier recommendation: **MEASURED** tripling the existing facts share worsened general and held-out factual loss. Controlled knowledge-capacity findings in [Physics of Language Models 3.3](https://arxiv.org/html/2404.05405v1) justify examining exposure and signal quality, not another blind repetition arm. A limited paraphrase/QA-view experiment remains distinct and testable.

## Q2. Fresh data: a practical route to more unique tokens

**HYPOTHESIS:** acquire **5B retained student-token equivalents first**, expand toward **10B** if source-disjoint validation improves, and defer a mandatory **20B** inventory until longer training warrants it. These are acquisition milestones, not universal scaling-law optima. **DERIVED:** 10B training tokens / 5B unique tokens = two average passes; / 0.9616B = 10.4 passes on the general pool alone. Actual source epochs depend on mixture weights.

The following allocations are **HYPOTHESIS retained-token targets**, including eligible existing material, not verified new yield. Deduplicate across families and against refined_v3; top up shortfalls with eligible educational web rather than repeated synthetic material.

| Source | Primary availability/licence claim | Allocation within first 5B |
|---|---|---:|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | **CLAIMED:** 1.3T source-token corpus; ODC-BY 1.0 plus Common Crawl terms. Use disjoint document IDs beyond the current slice. | 3B |
| [DCLM-Baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | **CLAIMED:** CC BY 4.0. Screen new shards and retain educational English; do not assume its complete mixture beats FineWeb-Edu at our scale. | 1B |
| [Cosmopedia v1](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia), [v2 component](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | **CLAIMED:** v1 Apache-2.0; SmolLM-Corpus ODC-BY. Select generated English text only, excluding prompts, seeds and Python-Edu. | 0.75B |
| [English Wikimedia](https://huggingface.co/datasets/wikimedia/wikipedia) / existing knowledge sources | **CLAIMED:** CC BY-SA/GFDL terms as documented for the snapshot; preserve attribution. Reuse existing screened material within its licence scope. | 0.25B |

A dataset licence is not a blanket licence for every underlying web page. Preserve source URLs, snapshot revisions, original-source terms and attribution; exclude uncertain components. If “clean licences” means only individually rights-cleared content, that stricter inventory has **not** demonstrated this yield. Do not silently certify it.

Admission should reuse existing tooling: document-level English/policy screening; code/math/refusal removal while retaining genuine uncertainty; quality and boilerplate filtering; exact and near-duplicate removal across old/new sources; evaluation-overlap screening; source-disjoint holdouts; retokenization with the frozen student tokenizer. Count retained unique documents/tokens after these steps. Sample semantic errors manually; lexical filters and Topic D's small samples are not cleanliness guarantees.

Use the local teacher for short verified constraints, grounded factual views and difficult rewrites, not billions of bulk textbook tokens. **DERIVED:** generating 1B teacher-native output tokens at the **MEASURED** 94 tok/s aggregate takes 2,955 GPU-hours, excluding prompts, retries and screening. The completed condense batch actually achieved **MEASURED** 23.9 tok/s. Teacher and student token counts differ. Released synthetic data is the economical bulk source; local generation should repair specific gaps, with pinned output-use terms and grounded factual checks.

## Q3. The next large run and two-GPU strategy

**HYPOTHESIS:** execute the already-approved **10B-token** milestone with the frozen backbone/tokenizer, 1.5× INT4 table, existing table LR/decay, deployment-matched QAT and WSD with a **10% final cooldown**. Start from scratch for an interpretable full-run budget; label any continuation separately with its inherited exposures and optimizer/schedule state.

Prefer the expanded **5B** pool if admitted promptly. Its proposed sampling mix is **60% FineWeb-Edu, 20% screened DCLM, 15% Cosmopedia, 5% Wikimedia/knowledge**. This is a hypothesis, not a published optimum. If acquisition would delay training materially, use the frozen current admitted control sampler for the approved run instead, without extra fact upsampling. Treat it as the current-corpus saturation baseline; do not automatically extend it after the milestone. Never interrupt an already-running authorized job to adopt this recommendation.

No logit KD in this run. Ordinary tokenwise KL requires aligned vocabulary events and positions. Our frozen **8,192-token** vocabulary is not established as compatible with Artemis. [Universal Logit Distillation](https://arxiv.org/html/2402.12030v2) explicitly addresses cross-tokenizer incompatibility, but adopting it adds a separate loss/alignment validation problem. Truncating teacher logits to student vocabulary size is invalid. A later offline KD pilot needs verified alignment, teacher-forced throughput and cache accounting; decode throughput is not logit-scoring throughput.

**DERIVED:** 10B /(175–195K tok/s)/3600 = **14.2–15.9 single-GPU hours**, using **MEASURED** throughput, before evaluation. It uses the explicit job-duration exception. Save stable checkpoints before decay. **HYPOTHESIS:** branch at 2.7B and cool for 0.3B to evaluate a 3B endpoint; continue the main stable trajectory to 9B, then cool for 1B. Do not compare stable and cooled checkpoints as though their budgets/schedules match.

**Keep two independent arms, not DDP, for this fortnight.** This buys replication and matched controls immediately. No NVLink alone does not rule DDP out, but the native-Windows constraint matters: [PyTorch 2.9 distributed documentation](https://docs.pytorch.org/docs/2.9/distributed.html), Backends, lists Windows as prototype and excludes NCCL. Reuse native DDP if later warranted; do not build a custom collective layer or silently migrate to WSL.

**DERIVED, illustrative:** (25M dense + 100M table) × 4-byte gradients ≈ **500MB gradient payload** before collective overhead, assuming dense FP32 gradients. Actual dtype, overlap and physical PCIe path must be measured. Integration is worthwhile only if its measured makespan saving exceeds implementation/validation time while preserving optimization semantics; it does not reduce aggregate GPU-hours automatically.

## Q4. Achievable instruction following and factuality

Do not declare a 25M factual ceiling from neighboring model scores. Lookup parameters, unique dense parameters and repeated depth have different roles; extra loops do not create extra independent stored weights.

[Falcon-H1-Tiny's original report](https://tiiuae-tiny-h1-blogpost.hf.space/?__theme=system), anti-curriculum/post-training tables, gives **CLAIMED** 90M IFEVAL **40.77→53.47** with DPO, or **50.11→66.08** with instruction-rich pretraining plus DPO. Its final instruction-rich run used **800B tokens**. These are its headline harness scores, not established equivalents of our prompt-strict subset. SmolLM2's small-model recipe also uses capacity-filtered SFT followed by DPO. Neither establishes modern assistant competence at our size/context/budget.

**HYPOTHESIS:** target the existing first-arm **15% prompt-strict** gate while retaining the ledger's **MC600 ≥0.28** safeguard and checking paired factual regression against the parent. Then seek reliable held-out compositional improvement; **30%** is an experimental aspiration, not a literature-backed forecast for this model. Operational gates are not significance tests.

Most efficient sequence:

1. Complete the already-running verified teacher corpus. Train concise, assistant-only SFT with correct dialogue pairing and explicit requested-length exceptions; regenerate incomplete answers rather than cutting off their constraints. Blend eligible ordinary assistant tasks to preserve usefulness.
2. Use a modest atomic-to-composed constraint curriculum while keeping novel templates/topic combinations held out. Checker success must accompany semantically useful answers.
3. Apply **one DPO epoch** on student-generated near misses against verified positives, matched for content and length. Evaluate against the identical SFT checkpoint; do not jump straight to RL.
4. If that stalls, test instruction injection during a matched continuation before building cross-tokenizer logit KD. Falcon motivates the direction, not copying its mixture percentage or repetition count blindly.

For facts, compare canonical cloze/answer likelihood with paraphrased free-form extraction. Use small grounded multi-view bundles at fixed exposure counts; do not infer that lower general NLL or repeated templates equal additional factual knowledge. Preserve honest uncertainty separately from blanket refusal filtering.

## Q5. Minimal evaluation and replication

**HYPOTHESIS:** retain four separate scorecard dimensions with frozen tokenizer, context, generation settings, checkpoint precision and prompt serialization:

- **Language/generalization:** current fixed **1,024-sequence** NLL plus source-disjoint new-data holdout, reported by source. Bootstrap documents/blocks rather than pretending correlated tokens are independent. [DataDecide](https://arxiv.org/html/2504.11393v1) supports cheap continuous likelihood screening; it does not guarantee factual gains.
- **Facts:** existing **MC600**, fixed answer-text scoring; free-form factual set with blinded paired judgments; canonical-versus-paraphrased extraction slice. Keep judge/version and answer budget fixed; audit representative errors manually.
- **Instructions/usefulness:** current **120-prompt** feasible IFEval subset, all strict/loose prompt/instruction metrics and family breakdowns, plus novel private verifier compositions and a short ordinary-assistant holdout. [IFEval](https://arxiv.org/abs/2311.07911) motivates verifiable constraints. Log actual prompt truncation, requested-length feasibility, EOS, repetition and lengths at **16/32/64/128-token** budgets.
- **Deployment:** retain measured latency, memory high-water and bit-exact parity at the real context through the assigned hardware owner. Old INT8 timing does not establish new INT4-runtime parity.

Use **one seed for elimination, three paired training seeds for finalists**; report seed deltas and paired example-bootstrap intervals/McNemar tests. Three seeds are a practical floor, not guaranteed power. **MEASURED:** the current 0.006 NLL difference is one two-run spread, not a reliable standard-deviation estimate. **DERIVED:** at accuracy 0.30, MC600's unpaired binomial 95% half-width is approximately 1.96√(0.3×0.7/600)=**3.7 points**; paired uncertainty depends on disagreements. Pre-register the main comparison and maintain an untouched confirmation set after repeated selection. Avoid ranking arms by overlapping marginal CIs alone.

## Q6. Ranked two-week plan

All execution below is a **HYPOTHESIS proposal for the coordinator**, not actions taken or new resource authorization. Budgets include ongoing work where applicable. Student training arithmetic uses **1.42–1.59 GPU-h/B tokens**; short-run/evaluation allowances are hypotheses. Teacher allowance: **DERIVED** 2M output tokens /(23.9–94 tok/s)/3600 ≈ **6–24 GPU-h**. CPU data preparation time is unmeasured.

**Drop now:** broader head/order/row sweeps; duplicate gate/LR fixes; plain fact-upsample retries; more indiscriminate open-SFT epochs; full-run logit KD; DDP engineering; bulk local synthetic textbooks; mandatory 20B acquisition before training; repeated broad literature/teacher surveys. Keep assigned runtime acceptance and measurements that can change feasibility. Evaluate the concrete data/post-training decisions below before commissioning another strategy review.

**DERIVED:** listed budget totals **48–65 4090 GPU-h**, plus **6–24 teacher GPU-h**. Individual 3B student jobs take **4.3–4.8 hours** before overhead; keep their complete job envelope within the owner limit. The 10B exception does not authorize other over-limit jobs. Three continuation seeds from one parent assess continuation variability, not independent from-scratch pretraining variability.

| Rank / window | Deliverable and decision | RTX 4090 GPU-h | RTX 3090 GPU-h |
|---|---|---:|---:|
| 1 / days 0–2 | Freeze evaluation/lineage; complete current teacher pilot and first verified SFT arm. Diagnose failure families if the existing gate fails. | 1–3 | 6–24 |
| 2 / days 0–3 | Admit first 5B unique pool with licence/provenance, cross-source dedup and untouched holdouts. Do CPU preparation alongside training. | 0 | 0 |
| 3 / days 1–5 | Approved 10B WSD run, intermediate decay branch, common evaluation. Record current-pool versus expanded-pool identity explicitly. | 16–19 | 0 |
| 4 / days 3–7 | Three-seed teacher-SFT→one-epoch-DPO comparison, including ordinary-assistant and factual retention. Reuse current positives. | 3–8 | 0 |
| 5 / days 5–10 | Fresh-versus-current data continuation: 3B/arm, three paired continuation seeds from the same frozen stable parent; decide whether to expand toward 10B unique. | 26–31 | 0 |
| 6 / days 8–14, conditional | If IF stalls: one matched 500M/arm instruction-injection pilot, followed by identical post-training. | 2–4 | 0 |
| Parallel / existing lane | Complete assigned INT4 runtime parity/end-to-end acceptance; freeze the selected deployable checkpoint. | 0 | 0 |
