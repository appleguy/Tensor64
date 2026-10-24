# Teacher benchmark v2: deep research and extension audit

**Prepared:** 2026-10-24 (PDT)  
**Scope:** research review of the frozen T1/T2/T3 teacher-benchmark plan and the no-spend domain-extension build.  
**Evidence boundary:** no model was loaded or scored for this review; no training, cloud rental, paid service, or new dataset-shard/model-weight download was run during the research pass.

## Decision summary

[REPORTED] The extension build produced 948 windows: code 300, math 300, dialogue 300, and Wikipedia 48. Together with the read-only input set (web-edu 600 and books 300), the current corpus has 1,848 windows. The required 300 held-out Wikipedia windows could not be assembled: only 48 distinct eligible articles remained after the held-out-view, locked-eval, leak-pattern, and duplicate filters. No SFT held-out dialogue set or recent-text set was available. The research result is complete; the corpus is **not** a complete T1 benchmark because Wikipedia is below 250 and recent text is absent. See the [extension README](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/README.md), [JSONL](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/windows_ext.jsonl), [hash list](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/windows_ext.sha16.txt), and [provenance sidecar](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/windows_ext.sources.jsonl).

[ANALYTIC] Treat the current set as an **internal screening corpus**, not as a final population-level teacher ranking. A 48-window paired comparison has an estimated 95% half-width near 0.030 bits/byte at the observed paired SD of 0.106. Reaching the frozen minimum of 250 documents per domain would narrow that rough half-width to about 0.013 only if the observed SD and sampling assumptions continue to hold. Several close teacher gaps can remain unresolved at that size. The seven-domain requirement also cannot be met with the present corpus even though the aggregate row count exceeds 1,750.

[ANALYTIC] The T1 metric is a sensible cross-tokenizer comparison if each teacher scores the same raw UTF-8 bytes, using its own tokenizer and a pinned document-reset/BOS/scoring convention, and the result is total negative log-likelihood in bits divided by the exact byte count. The current input includes two web-edu rows with 1,023 bytes; preserve their recorded lengths in the denominator rather than silently assuming 1,024. Paloma likewise recommends bits-per-byte when vocabularies differ and describes controls for decontamination, fixed evaluation format, document boundaries, and domain subsampling ([Paloma §§3, App. B, C.1](https://arxiv.org/html/2312.10523)).

[ANALYTIC] Keep the frozen T2 as the comparison suite, pinning the harness commit and each task YAML, few-shot examples, prompt, dataset revision, metric, and seeds. Use T1 and T2 to shortlist; let the registered two-seed KD-versus-CE run decide whether a teacher transfers usefully. The existing teacher-size and LLM-distillation literature does not establish that a teacher with lower held-out NLL or higher benchmark scores must yield the best constrained student.

## Questions and answers

The task note is directive-form and contains no literal question list. For this review, the questions below make explicit the decisions implied by the frozen spec and the four requested domains.

### 1. What was built, and what is still missing?

[REPORTED] The output follows the requested `domain, sha16, doc_sha16, bytes, text` schema and has matching hash/provenance sidecars. Counts are code 300; math 300; dialogue 300; Wikipedia 48. Code covers C, C++, Go, JavaScript, Python, and Rust. Math uses a pinned NuminaMath-CoT-Small-215k shard; dialogue uses reviewed English OASST1 training trees, rendered as plain text turns with speaker tags; Wikipedia uses held-out validation views only. The local README records revisions, source choices, selection seed 1996, filtering, and the 202,851,810-byte total public download. The `sealwin` one-window smoke check passed.

[REPORTED] Wikipedia is multilingual. Of the 48 selected articles, 35 came from `g2_root_a/g2_view_val`, 8 from `g3_root_c/g3c_view_val`, and 5 from `g3_root_d/g3d_view_val`. The remaining 252 requested windows were not filled from training views or outside Wikipedia. The original input was left read-only; its 600 web-edu rows include two 1,023-byte windows and its 300 books rows are 1,024 bytes.

[ANALYTIC] This is the correct stopping point for a held-out-domain constraint: adding old public Wikipedia would change the population and could leak student-training material. The shortage should remain explicit as `Wikipedia=48/250` until additional eligible articles are supplied or a new sampling plan is approved. Recent post-September-2026 text is a separate domain requirement in the frozen spec and remains missing; older text is not an adequate substitute.

[REPORTED] The `the-stack-smol-xs` raw card describes 87 language configurations with 100 random samples each for visualization; it does not state a dataset license, and the sampled rows do not retain original repository paths or per-file license metadata. The extension README therefore records code reuse terms as unresolved. NuminaMath’s card declares CC BY 4.0, but its source table lists nine upstream classes, including AoPS, AMC/AIME, CN K-12, GSM8K, MATH, ORCA Math, and synthetic rows. OASST1’s card declares Apache-2.0. Proof-Pile-2 explicitly says it does not alter the licenses of the underlying data. A collection-card license is not evidence that every upstream item has identical rights ([Stack Smol XS card/README](https://huggingface.co/datasets/bigcode/the-stack-smol-xs); [NuminaMath card, license/source breakdown](https://huggingface.co/datasets/NotASI/NuminaMath-CoT-Small-215k); [OASST1 card](https://huggingface.co/datasets/OpenAssistant/oasst1); [Proof-Pile-2 card, “License”](https://huggingface.co/datasets/EleutherAI/proof-pile-2)).

### 2. Is T1 large and clean enough to rank teachers?

[REPORTED] T1 currently has 1,848 windows total across five sufficiently populated domains (web-edu, books, code, math, dialogue), 48 Wikipedia windows, and no recent-text windows. It therefore clears the 1,750 aggregate count but fails the per-domain floor for Wikipedia and the optional recent-text domain is missing. Each extension window is 1,024 UTF-8 bytes; the extension rows are one per distinct document. These counts are from the extension README and the read-only supplied JSONL, not newly inferred from an external dataset.

[ANALYTIC] The original 48-window uncertainty estimate gives the following rough sample-size arithmetic for a paired mean gap of magnitude `g`: `n ≈ (1.96 × 0.106 / g)^2`. This is about 108 documents for a 0.02 bpb gap, 432 for 0.01, and 1,727 for 0.005. At 250 documents, the same approximation gives a 95% half-width near 0.013 bpb. These are planning calculations from an SD estimated on only 48 paired windows; they are not guaranteed power, do not account for domain heterogeneity or multiple teacher comparisons, and should be replaced with observed paired bootstrap intervals once all T1 documents are scored.

[ANALYTIC] Use a paired document bootstrap with the same sampled documents for every teacher, stratified by domain, and report each domain plus an explicitly defined aggregate. For the pooled result, sum the per-document negative log-likelihood bits and divide by the exact total UTF-8 bytes; do not average token-level perplexities or average per-domain means without declaring the weighting. Report the paired gap and 95% interval, the number of distinct documents and bytes, and the exact tokenizer/BOS/EOS/context/scored-token conventions. The frozen spec’s 10,000 document-level bootstrap draws are a reasonable reproducible choice; the draw count is not a cure for a small or unrepresentative sample ([Dror et al. §3.2](https://aclanthology.org/P18-1128.pdf), which explains paired resampling and warns about small test sets; [Paloma App. B, “Bits per byte”](https://arxiv.org/html/2312.10523)).

[ANALYTIC] Predeclare one primary comparison against the 9B and treat “best teacher” as a selection step. Confidence intervals against a teacher chosen as best on the same windows can be optimistic; show all paired gaps and either use a simultaneous/multiplicity-aware comparison or carry the shortlist into an independent follow-up. The current rule “CI excludes zero” is a practical project gate, not a universal scientific definition of a meaningful improvement. Report effect size and interval even when the gate passes.

[REPORTED] Paloma’s published evaluation protocol fixes vocabulary where possible, uses bits per byte when model vocabularies differ, evaluates documents independently, removes exact sub-document contamination, and sets targets of 1 million tokens per source and 100,000 tokens per domain based on its subsampling analysis. It includes 546 marked domains and cautions that no one benchmark captures every distribution ([Paloma §§1, 3, App. B and C.1](https://arxiv.org/html/2312.10523)).

[ANALYTIC] T1 has a different and much narrower purpose than Paloma: a fast internal comparison on roughly 1 KB windows, not a broad, decontaminated corpus benchmark. The equal-document design helps avoid domination by a few long files but does not by itself make a convenience shard representative. “One window per document” prevents within-document duplication in bootstrap units; it does not guarantee independent authors, websites, repositories, or source collections.

### 3. How should the T2 task suite be used?

[REPORTED] The frozen T2 has a primary base-model suite of MMLU, MMLU-Pro (5-shot), ARC-Challenge (25-shot, `acc_norm`), and `lambada_openai`. HellaSwag, WinoGrande, PIQA, BoolQ, and OpenBookQA are retained as diagnostics because the internal survey found little spread among the current teacher candidates ([internal benchmark survey](2026-10-24_teacher_benchmarks_web_luna_v1.md)). The spec keeps post-trained checkpoints labelled separately and excludes them from base-model ranking.

[REPORTED] The benchmark papers document very different task constructs: MMLU spans 57 academic/professional subjects ([MMLU §§1–2](https://arxiv.org/html/2009.03300)); MMLU-Pro increases choices to ten for most questions, reports greater prompt stability across 24 tested prompt styles, and includes questions requiring reasoning ([MMLU-Pro §§3.2–3.3](https://arxiv.org/html/2406.01574)); ARC targets grade-school science questions ([ARC paper](https://arxiv.org/html/1803.05457)); and LAMBADA tests word prediction that depends on broad discourse context ([LAMBADA paper](https://arxiv.org/html/1606.06031)). These are not interchangeable measures of general model quality.

[ANALYTIC] Keep the frozen suite and scoring protocol fixed during the bakeoff. Pin the exact `lm-evaluation-harness` Git commit and task YAMLs, then archive the command, task/dataset revisions, prompt text, few-shot sample IDs, scoring code, and output samples. In particular, do not infer the MMLU shot count or task defaults from a mutable `main` branch when the spec does not explicitly set it. Use paired question-level intervals for each metric, with the same examples and few-shot choices for every candidate. The official harness repository now has a refactored CLI, YAML config support, and plugins; reproducibility should bind the source version and configurations rather than rely on today’s defaults ([official harness README, 2025/12 and 2026/09 updates](https://github.com/EleutherAI/lm-evaluation-harness)).

[ANALYTIC] Treat T2 as a shortlisting diagnostic. A base model’s likelihood on a multiple-choice exam is not assistant helpfulness, and a post-trained model’s score includes post-training effects. Keep the spec’s separate post-trained reporting and do not combine both populations into one rank. Use vendor and community reported scores only as priors because they generally do not share the same checkpoint, quantization, prompt, few-shot examples, or task revision; the internal teacher survey already identifies that comparability gap.

[REPORTED] HellaSwag’s authors show that benchmark construction and dataset-specific artifacts affect measured generalization and argue for evolving benchmarks; the paper’s 2019 model results are historical evidence, not current saturation measurements ([HellaSwag §§1, 6](https://arxiv.org/html/1905.07830)). The 2026 HLE paper reports that contemporary leading systems exceed 90% on popular MMLU versions, and introduces a 2,500-question, expert-written, mostly text benchmark with a private held-out set; it also reports that about 14% of HLE questions require images ([HLE §§1, 3.1; v12 dated 2026-10-19](https://arxiv.org/html/2501.14249)). HLE is a useful example of new frontier evaluation, but it is not a drop-in replacement for the frozen text likelihood suite.

### 4. What does T3 establish about distillation relevance?

[REPORTED] The frozen T3 asks for teacher entropy, top-32/top-64 probability mass, tail mass, and aligned teacher-to-student KL under a pinned tokenizer map; it then requires an identical-student 50-million-token KD-versus-CE comparison with two seeds before adoption. This separation is supported by prior work, but the cited work has limits: Teacher Assistant KD found a non-monotonic teacher-size effect in small CNN image-classification experiments on CIFAR/ImageNet, while MiniLLM studied language-model distillation with particular GPT-2/OPT teachers and its reverse-KL/on-policy objective ([Mirzadeh et al. §§2–3](https://arxiv.org/html/1902.03393); [MiniLLM §§2–3 and App. C](https://arxiv.org/html/2306.08543)). These papers demonstrate that transfer depends on the student, objective, and setup; they do not prove a universal relationship for Tensor64’s teacher/student pair.

[REPORTED] Tensor64’s existing Qwen3.8 projection diagnostic measured 231,132 aligned labelled positions from the original 40 recorded microbatches, not the T1 held-out windows. Under the approved window-reset conditioning and P1 map, projectable mass had median 0.999999; conditional top-32 mass had median 0.97297 and mean 0.92246. Positions 0–2 had top-32 median 0.768, positions 3–31 had 0.912, and positions 32+ had 0.978. The late-position group contributed 199,061 of the 231,132 rows. The diagnostic itself says this is an aligned subset and does not establish student quality ([projection diagnostic, “RESULT”](2026-10-23_projection_diagnostic_v1.md)).

[REPORTED] A separate tokenizer-conditioning audit found that piecewise-expanded inputs for three non-identity student tokenizers decoded to the same bytes as the source but did not match canonical Qwen3.8 tokenization on any of 1,920 audited excerpts; only the teacher-tokenizer identity control matched all 1,920 sequences. The projection diagnostic therefore has a specific conditioning definition, not a canonical teacher-tokenization guarantee ([KD teacher conditioning, “Canonical conditioning”](2026-10-23_kd_teacher_conditioning_v1.md)).

[ANALYTIC] Record projectable mass `M`, conditional top-k mass within the retained support, and the tail beyond k as separate quantities. Excluded pad/control/special-token mass is `1−M`; it is not the tail. Report per-position strata and the fraction of positions with low coverage, because a global median can hide a weak early-position regime. Pin the P1 map hash and shared-special/EOS policy. Cross-tokenizer KL is meaningful only after the common support and mapping are specified; a projected KL is a property of that projection and conditioning, not automatically the teacher’s full distribution. A successful T1/T2 result plus high median top-32 mass is therefore only a shortlist signal. The two-seed KD-versus-CE outcome on the same student and data is the relevant transfer evidence.

### 5. What are the main contamination and source-rights limits?

[REPORTED] The frozen extension applied the locked-evaluation leak patterns, kept one window per document, and used held-out student validation views for Wikipedia. Those controls establish protocol adherence for the known leak list and views; they do not show that all public code/math/dialogue text was absent from each teacher’s pretraining corpus.

[REPORTED] Paloma explicitly calls for decontaminating language-model fit benchmarks against training data at sub-document level, because held-out document splits can miss copied spans. It also notes that ordinary code decontamination is difficult and omits some code sources from its own procedure ([Paloma §§3, App. C.1](https://arxiv.org/html/2312.10523)). GPT-3’s original contamination appendix likewise found that Wikitext was largely contained in its training data and flagged possible PIQA, Winograd, and LAMBADA overlap, while describing methodological limitations in clean-subset comparisons ([GPT-3 §4.1 and App. C](https://arxiv.org/html/2005.14165)).

[REPORTED] The 2026 study *Contamination Inflates Scores but Rarely Reorders Large Language Model Leaderboards* tested 47 public models and 74 controlled fine-tunes on ARC, GSM8K, HellaSwag, and MMLU. Its abstract reports a 0.997 standard-versus-paraphrase rank correlation and 3 corroborated differential-contamination cases out of 188 model-by-benchmark cases. The same paper limits its claim to these models, benchmarks, and comparisons, and notes that uniform score inflation can coexist with stable ranking ([paper abstract, results, and limitations](https://arxiv.org/pdf/2609.02899)). This result is not a contamination clearance for T1 text windows or for teacher NLL.

[REPORTED] The 2025 Stack audit reports findings about The Stack v2’s code blobs, including vulnerable historical versions and provenance/licensing risks; its data and methods are not identical to `the-stack-smol-xs`. The 2025 Common Pile paper likewise distinguishes collection licenses from underlying-document rights and discusses license laundering and synthetic-data caveats ([“Cracks in The Stack,” abstract and §V](https://arxiv.org/html/2501.02628); [Common Pile §§2.1, App. C](https://arxiv.org/html/2506.05209)). Wikimedia content uses CC BY-SA 4.0 obligations, including attribution and share-alike for adapted material; the exact applicable use depends on what is redistributed and how ([Wikimedia Foundation license text](https://foundation.wikimedia.org/wiki/Legal:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License/en)).

[ANALYTIC] Treat the current T1 corpus as an evaluation convenience set with **unknown teacher exposure**, not a clean post-cutoff set. A leak-pattern scan is necessary but does not certify all training-corpus overlap. The measured NLL can reflect both general language fit and direct exposure to an exact or near-duplicate passage. Preserve source IDs and hashes; do not publish the sampled code rows or use them for model training until their per-file rights are resolved. The task’s “public/free, no spend” constraint is about access and cost; it does not itself establish redistribution or training permissions.

### 6. What changed in 2025–2026 that affects this plan?

[REPORTED] Several developments sharpen the rationale for this version of the benchmark: (1) HLE’s current 2026 paper version documents saturation of popular exams and keeps a private held-out set; (2) IFBench (2025) tests generalization to 58 verifiable out-of-domain output constraints and reports overfitting on familiar instruction-following constraints; (3) the 2025 Common Pile documents license due diligence and distinguishes corpus-level from document-level rights; (4) the 2025 Stack audit studies provenance and vulnerable code in Stack v2; (5) the 2026 contamination study directly contrasts score inflation with ranking changes for four established QA benchmarks; and (6) the official lm-evaluation-harness records CLI/YAML changes in 2025 and plugin registration changes in 2026 ([HLE](https://arxiv.org/html/2501.14249); [IFBench](https://arxiv.org/html/2507.02833); [Common Pile](https://arxiv.org/html/2506.05209); [Stack audit](https://arxiv.org/html/2501.02628); [contamination study](https://arxiv.org/pdf/2609.02899); [harness changelog](https://github.com/EleutherAI/lm-evaluation-harness)).

[ANALYTIC] These changes support keeping three evidence layers separate: a frozen likelihood benchmark for model fit, a versioned question suite for benchmark capability, and a direct student KD trial for transfer. They do not justify retroactively changing T1/T2 after seeing scores. LiveBench’s paper describes monthly benchmark updates and notes that its score distribution shifts as new questions are added; if it is ever used, archive a dated release rather than compare moving versions ([LiveBench §3.4](https://arxiv.org/html/2406.19314); [official LiveBench repository](https://github.com/LiveBench/LiveBench)).

## Ranked recommendations

1. **[ANALYTIC] Preserve the frozen data boundary and report the shortfall plainly.** Keep Wikipedia at 48 and recent text missing until eligible held-out material is supplied. Do not backfill with public or training-view pages. Re-run the leak/disjointness checks on any future addition.
2. **[ANALYTIC] Use T1 as a screening tool, not a final teacher verdict.** Complete at least 250 independent documents for every required domain; retain the 1,750 total floor. Increase samples for close gaps according to observed paired variance. Keep each domain’s interval visible.
3. **[ANALYTIC] Pin scoring before comparing candidates.** Bind raw window hashes, per-model tokenizer/checkpoint, BOS/EOS policy, target token positions, truncation/reset, harness commit, task YAMLs, few-shot IDs, and metric implementations. Score exact shared UTF-8 bytes, use native teacher tokenization, and report bits per byte.
4. **[ANALYTIC] Make uncertainty and selection explicit.** Use paired document bootstrap for T1 and paired question bootstrap for T2. Predeclare the 9B comparison and a multiplicity/selection policy; publish interval and effect size whether or not the zero-exclusion gate passes.
5. **[ANALYTIC] Keep source-quality and licensing separate from statistical validity.** Retain code only as an internal diagnostic until per-file rights/provenance are understood. Preserve the pinned public-source revision and row IDs for all domains. Do not state that a dataset card’s collection license clears every upstream document.
6. **[ANALYTIC] Let measured transfer choose the teacher.** Use T1/T2 and P1 mass/entropy to shortlist no more than two teachers; then compare each against the same CE student with the spec’s 50M tokens and two seeds. Report position-stratified projected mass, discarded mass, and conditioning identity.
7. **[HYPOTHESIS] Add a small future-domain audit set only after T1 is complete.** A private, genuinely recent set or source-held-out slice could help separate teacher exposure from general fit, but its source, cutoff, and sampling frame need to be documented before it is mixed into the primary score.

## What not to do

- [ANALYTIC] Do not call the current corpus complete because its aggregate row count is above 1,750; one required domain is below its floor and the recent-text domain is absent.
- [ANALYTIC] Do not substitute older public Wikipedia or student-training views for missing held-out validation articles.
- [ANALYTIC] Do not compare raw token perplexity across different tokenizer vocabularies; use byte-normalized NLL with a common raw-text denominator.
- [ANALYTIC] Do not treat exact locked-eval leak filtering as proof that each teacher has never seen a public passage.
- [ANALYTIC] Do not interpret the 2026 contamination paper’s stable leaderboard result as evidence that corpus contamination is harmless for text NLL or for this teacher set.
- [ANALYTIC] Do not rank base and post-trained models together, or turn changing vendor/community scores into comparable measurements.
- [ANALYTIC] Do not infer student benefit from a teacher’s size, T1 rank, T2 score, entropy, or top-32 mass alone.
- [ANALYTIC] Do not merge excluded projection mass into the top-k tail, or report one global median without position strata and the P1 map/conditioning hash.
- [ANALYTIC] Do not publish or train on the Stack Smol code sample while row-level provenance and license status remain unresolved.

## Open questions

- [UNRESOLVED] Can t64-data supply at least 252 more unique, eligible Wikipedia articles from the same held-out validation boundary without reusing an article or leaking student-training text?
- [UNRESOLVED] Is any eligible post-September-2026 recent-text set available, with a documented publication cutoff and held-out status?
- [UNRESOLVED] What paired per-window SD and domain covariance will the expanded, fully scored T1 actually show for each candidate comparison?
- [UNRESOLVED] Which task YAML revision and MMLU few-shot protocol are frozen for the actual T2 run, and what multiplicity policy applies across teachers/tasks?
- [UNRESOLVED] Which sampled code files have verifiable upstream repository and per-file license metadata, and are they allowed for internal model evaluation and future redistribution?
- [UNRESOLVED] For each teacher, what share of its pretraining data overlaps T1 sources or exact T1 windows? The current leak scan cannot answer this without teacher-side corpus manifests or an independent exposure audit.
- [UNRESOLVED] Does the exact P1 projection and approved conditioning preserve enough probability support across every student position and teacher family, including the early-position low-mass tail? The existing measured Qwen3.8 diagnostic does not answer that for other teachers or for canonical teacher tokenization.
- [UNRESOLVED] Does the registered 50M-token, two-seed KD arm beat the same student’s CE baseline by the decision band, and does the ranking hold across quality tasks and relevant data domains?

## Primary-source table

`REPORTED` rows below are primary-source bodies, official repositories/model cards, or the official Wikimedia license text opened during this review. Locators name the sections or page portions actually used. A source being primary does not make its findings universally generalizable.

| ID | Primary source opened | Locator and use |
|---|---|---|
| S01 | [MMLU](https://arxiv.org/html/2009.03300) — paper body | §§1–2: 57 subjects, few-shot evaluation, task breadth. |
| S02 | [MMLU-Pro](https://arxiv.org/html/2406.01574) — paper body | §§3.1–3.3: construction, ten-option augmentation, prompt variation. |
| S03 | [Humanity’s Last Exam](https://arxiv.org/html/2501.14249) — paper body, v12 | §§1, 3.1: MMLU saturation, 2,500 questions, private set, multimodal share. |
| S04 | [LiveBench](https://arxiv.org/html/2406.19314) — paper body | §3.4: monthly updates and score drift. |
| S05 | [IFEval](https://arxiv.org/html/2311.07911) — paper body | Abstract and benchmark definition: verifiable instruction-following constraints. |
| S06 | [IFBench / Generalizing Verifiable Instruction Following](https://arxiv.org/html/2507.02833) — paper body | Abstract, §§4.1–4.2, App. A: 58 unseen constraints and generalization limits. |
| S07 | [ARC](https://arxiv.org/html/1803.05457) — paper body | Dataset and task definition: grade-school science challenge. |
| S08 | [LAMBADA](https://arxiv.org/html/1606.06031) — paper body | Abstract and dataset sections: discourse-conditioned final-word prediction. |
| S09 | [HellaSwag](https://arxiv.org/html/1905.07830) — paper body | §§1, 4–6: adversarial construction, artifacts, benchmark evolution. |
| S10 | [WinoGrande](https://arxiv.org/html/1907.10641) — paper body | Dataset construction and adversarial filtering. |
| S11 | [PIQA](https://arxiv.org/html/1911.11641) — paper body | Task and dataset sections: physical commonsense evaluation. |
| S12 | [BoolQ](https://arxiv.org/html/1905.10044) — paper body | Dataset and task definition: natural yes/no questions. |
| S13 | [OpenBookQA](https://arxiv.org/html/1809.02789) — paper body | Dataset construction and open-book science task. |
| S14 | [HELM](https://arxiv.org/html/2211.09110) — paper body | Benchmark principles and scenario/metric coverage. |
| S15 | [BIG-bench](https://arxiv.org/html/2206.04615) — paper body | Benchmark scope and task collection. |
| S16 | [Paloma](https://arxiv.org/html/2312.10523) — paper body | §§1, 3–4, App. B, C.1: multi-domain LM fit, BPB, controls, subsampling. |
| S17 | [The Pile](https://arxiv.org/html/2101.00027) — paper body | Dataset composition and evaluation-data notes. |
| S18 | [FineWeb](https://arxiv.org/html/2406.17557) — paper body | §§3–5 and datasheet: web filtering/deduplication and corpus scale. |
| S19 | [OpenWebMath](https://arxiv.org/html/2310.06786) — paper body | §§1, 3–4: extraction, filtering, deduplication, mathematical web text. |
| S20 | [MATH](https://arxiv.org/html/2103.03874) — paper body | Dataset section: competition problems and worked solutions. |
| S21 | [The Stack](https://arxiv.org/html/2211.15533) — paper body | Dataset composition and licensing/provenance discussion. |
| S22 | [Cracks in The Stack](https://arxiv.org/html/2501.02628) — paper body | Abstract, results, §V: Stack v2 sample findings and validity limitations. |
| S23 | [The Common Pile](https://arxiv.org/html/2506.05209) — paper body | §2.1, App. C: license diligence, license laundering, collection-license caveats. |
| S24 | [OpenAssistant Conversations](https://arxiv.org/html/2304.07327) — paper body | §§2–4, 7: message-tree format, human collection, limitations. |
| S25 | [UltraChat](https://arxiv.org/html/2305.14233) — paper body | Dataset construction and synthetic-dialogue description. |
| S26 | [GPT-3](https://arxiv.org/html/2005.14165) — paper body | §4.1 and App. C: contamination method, clean subsets, limitations. |
| S27 | [Distilling the Knowledge in a Neural Network](https://arxiv.org/pdf/1503.02531) — paper body | Distillation objective and softened target distributions. |
| S28 | [Teacher Assistant Knowledge Distillation](https://arxiv.org/html/1902.03393) — paper body | §2 and experiments: non-monotonic teacher-size results in vision classification. |
| S29 | [MiniLLM](https://arxiv.org/html/2306.08543) — paper body | §§2–3 and App. C: reverse-KL/on-policy method and teacher scaling experiments. |
| S30 | [Dror et al., statistical significance in NLP](https://aclanthology.org/P18-1128.pdf) — full paper | §3.2, pp. 5–6: paired bootstrap and small-sample limitation. |
| S31 | [Koehn, paired bootstrap resampling](https://aclanthology.org/W04-3250.pdf) — full paper | Method and evaluation sections: paired resampling for system comparisons. |
| S32 | [Contamination Inflates Scores but Rarely Reorders Large Language Model Leaderboards](https://arxiv.org/pdf/2609.02899) — full PDF via curl fallback | Abstract, results, limitations: 47 public/74 controlled models, four benchmarks, ranking result and scope. |
| S33 | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — official repository | README changelog, CLI/config/task docs: pin commit and task YAML. |
| S34 | [LiveBench](https://github.com/LiveBench/LiveBench) — official repository | Release/task implementation: identify a dated benchmark snapshot. |
| S35 | [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) — official dataset card | License, splits, language and message-tree schema. |
| S36 | [The Stack Smol XS](https://huggingface.co/datasets/bigcode/the-stack-smol-xs) — official dataset card and raw README | README says 87 language configurations with 100 random samples each for visualization; no license field or per-file license/path evidence for sampled rows. |
| S37 | [NuminaMath-CoT-Small-215k](https://huggingface.co/datasets/NotASI/NuminaMath-CoT-Small-215k) — official dataset card | License and source breakdown. |
| S38 | [Proof-Pile-2](https://huggingface.co/datasets/EleutherAI/proof-pile-2) — official dataset card | Contents and underlying-data license statement. |
| S39 | [Wikimedia CC BY-SA 4.0 text](https://foundation.wikimedia.org/wiki/Legal:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License/en) — official license | Attribution and share-alike terms. |
| S40 | [T5](https://arxiv.org/html/1910.10683) — paper body | C4 corpus and text-to-text framing. |
| S41 | [WikiText](https://arxiv.org/html/1609.07843) — paper body | Dataset construction and language-modeling benchmark context. |

## Search and source-opening log

**Date:** 2026-10-24 PDT. Searches were aimed at benchmark design, multi-domain likelihood evaluation, contamination, licensing/provenance, distillation, and the frozen task suite. The following 41 distinct primary sources were opened as full paper bodies, official repositories/cards, or official license text; abstracts and blog summaries were not counted by themselves. Source IDs refer to the table above.

| ID | Distinct source opened | Open action |
|---|---|---|
| S01 | MMLU | Opened full arXiv paper body; inspected §§1–2. |
| S02 | MMLU-Pro | Opened full arXiv paper body; inspected option construction and prompt variation. |
| S03 | Humanity’s Last Exam | Opened full arXiv paper body, v12; inspected saturation and dataset sections. |
| S04 | LiveBench | Opened full arXiv paper body; inspected monthly update analysis. |
| S05 | IFEval | Opened full arXiv paper body; inspected task definition. |
| S06 | IFBench | Opened full arXiv paper body; inspected out-of-domain evaluation and constraints. |
| S07 | ARC | Opened full arXiv paper body; inspected dataset/task definition. |
| S08 | LAMBADA | Opened full arXiv paper body; inspected discourse-conditioned prediction task. |
| S09 | HellaSwag | Opened full arXiv paper body; inspected adversarial construction and discussion. |
| S10 | WinoGrande | Opened full arXiv paper body; inspected dataset construction. |
| S11 | PIQA | Opened full arXiv paper body; inspected task and dataset sections. |
| S12 | BoolQ | Opened full arXiv paper body; inspected task and dataset sections. |
| S13 | OpenBookQA | Opened full arXiv paper body; inspected dataset construction. |
| S14 | HELM | Opened full arXiv paper body; inspected evaluation principles/scenarios. |
| S15 | BIG-bench | Opened full arXiv paper body; inspected task collection and scope. |
| S16 | Paloma | Opened full arXiv paper body; inspected BPB, decontamination, domain sampling, and evaluation controls. |
| S17 | The Pile | Opened full arXiv paper body; inspected corpus composition/evaluation notes. |
| S18 | FineWeb | Opened full arXiv paper body; inspected filtering, deduplication, and datasheet. |
| S19 | OpenWebMath | Opened full arXiv paper body; inspected extraction, filtering, and deduplication. |
| S20 | MATH | Opened full arXiv paper body; inspected dataset description and solutions. |
| S21 | The Stack | Opened full arXiv paper body; inspected dataset and licensing discussion. |
| S22 | Cracks in The Stack | Opened full arXiv paper body; inspected abstract, results, and limitations. |
| S23 | The Common Pile | Opened full arXiv paper body; inspected licensing due diligence and caveats. |
| S24 | OpenAssistant Conversations | Opened full arXiv paper body; inspected message format, collection, and limitations. |
| S25 | UltraChat | Opened full arXiv paper body; inspected data construction. |
| S26 | GPT-3 | Opened full arXiv paper body; inspected §4.1 and Appendix C on contamination. |
| S27 | Hinton et al. distillation | Opened full primary PDF; inspected distillation objective. |
| S28 | Teacher Assistant KD | Opened full arXiv paper body; inspected experiments and teacher-size effects. |
| S29 | MiniLLM | Opened full arXiv paper body; inspected objective, experiments, and teacher scaling. |
| S30 | Dror et al. statistical significance | Opened full ACL paper PDF; inspected paired bootstrap and small-sample discussion. |
| S31 | Koehn paired bootstrap | Opened full ACL paper PDF; inspected paired resampling method. |
| S32 | 2026 contamination/ranking study | arXiv HTML returned 404; fetched the primary PDF with `curl` to the task temp directory and read its body with `pdftotext`. |
| S33 | lm-evaluation-harness | Opened official GitHub repository; inspected changelog and task/configuration docs. |
| S34 | LiveBench repository | Opened official GitHub repository; inspected release/task implementation. |
| S35 | OASST1 dataset card | Opened official Hugging Face dataset card; inspected license and schema. |
| S36 | The Stack Smol XS dataset card | Opened official Hugging Face card. Its raw README URL was unavailable through the web reader, so fetched the primary README with `curl` and inspected configurations, sample description, and license metadata. |
| S37 | NuminaMath-CoT-Small-215k dataset card | Opened official Hugging Face card; inspected license and source breakdown. |
| S38 | Proof-Pile-2 dataset card | Opened official Hugging Face card; inspected contents and underlying-data license note. |
| S39 | Wikimedia CC BY-SA 4.0 | Opened Wikimedia Foundation’s official license text. |
| S40 | T5/C4 | Opened full arXiv paper body; inspected corpus and text-to-text framing. |
| S41 | WikiText | Opened full arXiv paper body; inspected dataset construction and benchmark context. |

### Key-claim reopen audit

[REPORTED] Before writing the conclusions, I reopened Paloma’s BPB, document-boundary, decontamination, and sample-size sections; MMLU-Pro’s option-construction and prompt-variation sections; HLE’s saturation/dataset sections; LiveBench’s update analysis; IFBench’s out-of-domain constraint sections; Dror et al.’s paired-bootstrap section; Common Pile’s license-diligence section; Stack-audit results and limitations; and the official NuminaMath/OASST/Proof-Pile-2 cards. I also reread the 2026 contamination PDF body and checked its sample, metrics, result, and limitations. The code-license conclusion is intentionally narrow: the artifact does not establish the sampled rows’ per-file rights.

[ANALYTIC] The 2026 contamination result is reported only for the four benchmarks and model cohorts studied. The vision-only teacher-assistant result is identified as vision evidence; MiniLLM’s language-model evidence is tied to its specified models/objectives. Neither is used as a universal numerical predictor for Tensor64.

## Local evidence and artifacts

- [Frozen benchmark v2 spec](2026-10-24_teacher_benchmark_v2_spec.md)
- [Original domain-extension task](2026-10-24_task_teacher_v2_windows_ext_v1.md)
- [Teacher benchmark survey](2026-10-24_teacher_benchmarks_web_luna_v1.md)
- [Extension build README](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/README.md)
- [Teacher projection diagnostic](2026-10-23_projection_diagnostic_v1.md)
- [KD teacher-conditioning audit](2026-10-23_kd_teacher_conditioning_v1.md)
- [Read-only supplied web-edu/books windows](/Volumes/NVM/Tensor64-Data/g3_work/teacher_v2_windows.jsonl)
- [Extension windows](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/windows_ext.jsonl)
- [Extension SHA-16 list](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/windows_ext.sha16.txt)
- [Extension provenance sidecar](/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2_ext/windows_ext.sources.jsonl)
