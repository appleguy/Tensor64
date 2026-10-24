# v3 teacher candidate manifest draft v1 — deep research

**Research date:** 2026-10-24
**Evidence scope:** Public model cards, Hub metadata/config/tokenizer files, repo-tree metadata, and author technical reports/papers. No model weights were downloaded. No paid inference or private data was used.

The paired [JSON manifest](2026-10-24_teacher_v3_candidate_manifest_draft_v1.json) remains the row-level record for exact revisions, fetch times, API dates, licenses, config/tokenizer hashes, safetensors names and sizes, linked quantized repositories, source URLs by field group, and the Nemotron history check. Unknown fields remain MISSING.

## Evidence labels

- **REPORTED** means the model publisher or paper authors state it; this is not an independent reproduction.
- **ANALYTIC** means a deterministic comparison of the pinned public artifacts recorded in the JSON manifest.
- **HYPOTHESIS** means a proposed experiment or interpretation that still needs measurement.

No candidate has been run through a matched quality evaluation in this work. Nothing below ranks teacher quality or establishes N64 performance.

## Summary

**ANALYTIC [S01, S07, manifest tokenizer hashes]:** Qwen3.5-35B-A3B-Base and Qwen3.5-9B-Base point to byte-identical tokenizer.json files (SHA-256 prefix fe000e3ed39e). The five other rows have distinct tokenizer hashes. This gives a same-tokenizer candidate pair, but says nothing about alignment with a separate student tokenizer.

**REPORTED [S01–S07, pinned model cards]:** The set contains five base-stage candidates, one optional Qwen base candidate with conflicting stage wording, and a separate Gemma4 instruction-tuned row. The published parameter disclosures range from 8.3B total / 1.5B active (LFM2.5) to 35B total / 3B active (Qwen3.5-35B); Olmo's exact total and active counts and Qwen3.5-9B's active count are MISSING.

**HYPOTHESIS [S01 Model Overview; S07 Model Overview; S03–S06 Architecture/Model Overview]:** Start with the Qwen pair only when a Qwen tokenizer is relevant to the student or when a same-family tokenizer control is useful. Then compare one or two architecture-diverse base teachers under the same data and budget. Keep Gemma4-it as a separate instruction-transfer study.
**ANALYTIC [S01–S27; no matched candidate evaluation was run]:** These public sources do not identify a best teacher; their reported results use different models, tasks, data, and evaluation setups.

## Questions and answers

### Q1. What exact candidate artifacts and provenance are in scope?

**REPORTED [manifest; S01–S07]:** The manifest pins seven Hugging Face repositories at their full 40-character main revisions and records the retrieval timestamp for each. It includes API createdAt/lastModified values, license identifiers and URIs where available, stage and parameter claims, tokenizer file names and hashes, config.json hashes, and safetensors file names/sizes taken from the API tree. The seven requested candidates are all present, including Gemma4 base and Gemma4-it as separate rows.

**ANALYTIC [manifest history_checks; S02]:** The requested Nemotron revision prefix 434456c9… exists in the repository's main commit history; the API returned full SHA 434456c9a6753f29d24e23c95d622aaf17111b3b.

### Q2. What stages, architectures, parameter counts, and quant artifacts are reported?

**REPORTED [S01–S07; pinned card Model Overview/Architecture sections]:** Stage, architecture, parameter, and quant-link descriptions in the table summarize publisher statements; counts are not independently recomputed here.
**ANALYTIC [manifest tokenizer fields; pinned API tree and resolve URLs]:** The displayed tokenizer hashes are digest prefixes; the JSON contains full SHA-256 values.

| Candidate | Stage and card-reported size | Architecture stated in card/config | Tokenizer SHA-256 prefix | Quant artifact notes |
|---|---|---|---|---|
| Qwen/Qwen3.5-35B-A3B-Base [S01] | Base; 35B total / 3B active | Gated DeltaNet + MoE with periodic gated-attention/MoE blocks | fe000e3ed39e | No quant file or official quant repository listed in its pinned card/tree |
| nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 [S02] | Base; 30B total / 3B active | Mamba2/Transformer hybrid MoE with MTP layers | 623c34567aeb | Pinned card links a separate official NVFP4 repository |
| google/gemma-4-26B-A4B [S03] | Base; card says 25.2B total / 3.8B active; 26B is the nominal family label | Gemma4 MoE | 12bac982b793 | No separate quant repository listed by the candidate card/tree |
| google/gemma-4-26B-A4B-it [S04] | Instruction-tuned; card says 25.2B total / 3.8B active | Gemma4 MoE | cc8d3a0ce364 | No separate quant repository listed by the candidate card/tree |
| LiquidAI/LFM2.5-8B-A1B-Base [S05] | Base; 8.3B total / 1.5B active | LFM2 MoE hybrid: 18 double-gated LIV convolution layers and 6 GQA layers | c4687c0046da | Pinned card links an official GGUF repository; that card documents Q4_K_M use |
| allenai/Olmo-Hybrid-7B [S06] | Base; exact total and active counts MISSING; “7B” is the card title label | Olmo Hybrid RNN; 75% gated DeltaNet and 25% multi-head attention | 73fd5254624f | No separate quant repository listed; card shows an 8-bit bitsandbytes loading example |
| Qwen/Qwen3.5-9B-Base [S07] | Base; 9B total / active MISSING | Qwen3.5 with Gated DeltaNet and gated attention; card describes a vision encoder | fe000e3ed39e | No quant file or official quant repository listed in its pinned card/tree |

**REPORTED [S03, S04, S10 §2]:** Gemma's candidate card reports 25.2B total and 3.8B active, while the technical report uses the 26B-A4B family label and describes 26B total / 3.8B activated. Preserve both numbers with their source context; do not silently replace the card value with the nominal label.

**REPORTED [S07]:** Qwen3.5-9B's repository description says “pre-trained only,” while its Model Overview lists “Pre-training & Post-training.” The manifest classifies it as base from the repository name and the pre-trained-only note, and retains the wording conflict.

**ANALYTIC [S01–S07, manifest repo trees]:** No GGUF or quantized weight files were listed in the seven candidate repo trees. The two external quant repositories are distinct repositories linked from the Nemotron and LFM cards. Their existence does not establish byte parity or output equivalence with the BF16/base repository.

### Q3. What does tokenizer metadata establish, and what does cross-tokenizer research offer?

**ANALYTIC [S01, S07; manifest tokenizer hashes]:** The Qwen3.5-35B and Qwen3.5-9B tokenizer.json files are byte-identical by SHA-256. All other tokenizer files differ from that hash and from one another. A hash match proves artifact identity; it does not establish compatibility with a Tensor64 student whose tokenizer has not been specified.

**REPORTED [S14 §§3–4, 6]:** Cross-Tokenizer Likelihood Scoring develops exact likelihood conversion for the paper's BPE subset-vocabulary case and gives a lossless general-vocabulary procedure plus a faster approximation. Its experiments are paper-specific; they do not establish success on these seven candidate tokenizers or on a Tensor64 student. The method's BPE assumptions must be checked before use.

**REPORTED [S18 §§3–4]:** CTPD aligns token spans and adapts importance weighting for a DPO-style preference-distillation objective. It targets preference alignment; it is not itself evidence for a base next-token pretraining recipe.

**REPORTED [S19 §§3–4, A.7]:** DVLM adds a student-vocabulary projection head and a parallel-tokenized input path for on-policy distillation. This is a recent research design with its own teacher modification and training setup, not a drop-in tokenizer adapter.

**REPORTED [S20 §§3–4.6]:** On-Policy Context Distillation trains on student-generated trajectories against a context-conditioned teacher for experiential-knowledge and system-prompt distillation. Those tasks differ from general base-model imitation.

**REPORTED [S15 §3; S16 §2; S17 §3]:** GKD is a framework for running/composing distillation approaches; MiniLLM studies reverse-KL on-policy distillation; DistiLLM combines skew-KL and an adaptive off-policy approach. These papers motivate objective and sampling ablations, but they do not remove vocabulary-space mismatch by themselves.

### Q4. Which 2025–2026 developments materially change the comparison?

**REPORTED [S24 §§3–4]:** The Gated Delta Networks paper develops gated-delta recurrence and hybrid combinations with attention or Mamba2. This supplies architectural background for GDN-based candidates; it does not validate their released checkpoints or N64 execution.

**REPORTED [S12 §§2.1, 4; S13 §§2.1–2.4]:** The 2025 Nemotron 3 publications describe a hybrid Mamba/Transformer MoE family and discuss MTP and NVFP4 in family-specific contexts. The Nano paper is a distinct 2025 checkpoint/report; do not treat it as the 2026 Nemotron 3.5 Lightning Base checkpoint.

**REPORTED [S11 §§2.1, 5.1]:** The Olmo Hybrid report studies Gated DeltaNet/attention ratios and selects a 3:1 arrangement in its experiments. Reported small-model comparisons extend through 1B-scale experiments; that paper evidence is not a matched result for the released 7B checkpoint.

**REPORTED [S10 §§2.5–2.6, 3]:** The Gemma 4 report describes quantization-aware training formats and a multi-token-prediction drafter. This is family-level evidence. It does not prove that a particular artifact is present in the candidate's pinned repo tree or that the drafter helps a different student model.

**REPORTED [S21 §4.5; S23 §F and Appendix B.4.3]:** Qwen3 documents strong-to-weak distillation in its own family, while DeepSeek-R1 describes reasoning-data distillation. These are precedents for task-specific/post-training transfer, not evidence that one candidate is best for general base-model distillation.

**REPORTED [S14 §§3–4, 6; S18 §§3–4; S19 §§3–4; S20 §§3–4.6]:** 2025–2026 work increasingly addresses cross-tokenizer likelihoods, preference alignment, dual-vocabulary on-policy distillation, and context/experience transfer. These are different problems and objectives; there is no single universal method implied by this literature.

**REPORTED [S27 §§2, 5]:** Qwen3.5-Omni is an adjacent multimodal family report. It is not the technical report for the exact text-base Qwen3.5-35B-A3B or Qwen3.5-9B repositories in this manifest.

### Q5. What should be evaluated first?

**HYPOTHESIS [S01 Model Overview; S03–S07 Model Overview/Architecture; S09 Model Card; S11 §§2.1, 5.1]:** The ordering below ranks **experiment priority**, not model quality. It favors controlled comparisons, disclosed geometry, and architecture coverage. It assumes no student tokenizer or task; if either differs from the assumptions below, reorder accordingly.

| Priority | Candidate / role | Why this is a useful first-pass experiment | Limitation |
|---:|---|---|---|
| 1 | Qwen3.5-35B-A3B-Base, main base teacher arm | HYPOTHESIS [S01 Model Overview; manifest tokenizer hashes]: known 35B/3B disclosures and a same-tokenizer 9B family control make a useful scale/family pair if Qwen tokenization is relevant | No matched quality result; tokenizer match to another candidate is not a match to an unspecified student |
| 2 | Qwen3.5-9B-Base, same-family control | HYPOTHESIS [S07 Model Overview; manifest tokenizer hashes]: provides the Qwen tokenizer/control arm at smaller total size | Active count is MISSING and stage wording conflicts in the card |
| 3 | Gemma4-26B-A4B base | HYPOTHESIS [S03 Model Overview; S10 §§2.4–2.6]: adds a distinct MoE family with a technical report and a separately available instruction-tuned stage | Cross-tokenizer; card and paper use 25.2B versus nominal 26B total wording |
| 4 | LFM2.5-8B-A1B-Base | HYPOTHESIS [S05 Architecture; S09 Model Card]: adds a smaller, distinct convolution/GQA hybrid and an official GGUF artifact for a possible separate deployment-format study | Cross-tokenizer; quantized repository requires separate revision and parity checks |
| 5 | Nemotron 3.5 Lightning 30B-A3B Base BF16 | HYPOTHESIS [S02 Model Overview; S08 Model Card; S12 §§2.1, 4]: adds a Mamba2/Transformer MoE candidate and a separately listed official NVFP4 artifact | Cross-tokenizer; the 2025 Nano report is not this exact checkpoint |
| 6 | Olmo-Hybrid-7B | HYPOTHESIS [S06 Architecture; S11 §§2.1, 5.1]: useful architecture-diversity control for GDN/attention mixing | Exact total/active parameter disclosures are MISSING; the 3:1 paper study is at smaller scale |
| Separate | Gemma4-26B-A4B-it | HYPOTHESIS [S04 Model Overview; S10 §3]: test only in a post-training/instruction-transfer arm, with prompts and goals matched to that use | Do not pool with base-stage teacher results |

**HYPOTHESIS [S14 §§3–4, 6; S18 §§3–4; S19 §§3–4; S20 §§3–4.6]:** Before any teacher-quality ranking, freeze the student tokenizer and target behavior. If the student uses a Qwen tokenizer, compare the Qwen pair first with identical data, sequence handling, and budgets. If the student tokenizer differs, treat all rows as cross-tokenizer and start with a teacher-text/SFT baseline plus one explicitly chosen logit-alignment method. If the target is instruction behavior, keep base and -it models in separate arms. Use identical evaluation prompts, decoding settings, data exposure, and training tokens, then measure student quality and generation behavior rather than relying on teacher card benchmarks.

### Q6. What should not be done?

- **ANALYTIC [S01–S07; no matched candidate evaluation was run]:** Do not infer quality from total or active parameter labels, sparse activation, or model-card benchmark tables. No matched candidate evaluation was run here.
- **ANALYTIC [S01–S27; no matched evaluation in this report]:** Do not call the ranking above a “best teacher” result; it is a proposed experiment sequence.
- **ANALYTIC [S07 Model Overview; manifest parameter/stage fields]:** Do not infer Qwen3.5-9B active parameters or an unambiguous post-training stage; those fields remain MISSING/conflicted.
- **ANALYTIC [S06 Model Overview; manifest parameter fields]:** Do not turn Olmo's “7B” title into an exact parameter count; its total and active fields remain MISSING.
- **ANALYTIC [S01, S07 tokenizer hashes; S14 §§3–4]:** Do not treat a hash match as evidence of overlap with an uninspected student vocabulary or as proof that arbitrary cross-tokenizer KL is valid.
- **ANALYTIC [S01–S07 Model Overview/stage sections]:** Do not pool base and instruction-tuned teachers in one base-model comparison.
- **ANALYTIC [S02 Model Overview; S08 Model Card; S12 §§2.1, 4]:** Do not conflate Nemotron 3 Nano (2025), the 2026 Nemotron 3.5 Base row, and the separate NVFP4 repository.
- **ANALYTIC [S07 Model Overview; S27 §§2, 5]:** Do not attribute Qwen3.5-Omni paper results to the two exact Qwen text-base candidates.
- **ANALYTIC [S02 Model Overview; S05 Model Overview; S08 Model Card; S09 Model Card]:** Do not assume an external quant artifact has identical checkpoint provenance, behavior, or outputs to its linked BF16/base repository without a separate audit.
- **ANALYTIC [S10–S27; no physical-console runs in this work]:** Do not extrapolate author-reported throughput, benchmark, or quantization results to physical N64 behavior. This report contains no physical-console measurements.
- **ANALYTIC [acquisition log for this task]:** No model weights were downloaded or evaluated.

### Q7. What remains open?

1. What is the exact student tokenizer, vocabulary, and task: base continuation, instruction following, reasoning transfer, or another objective?
2. For each candidate/student pairing, what is the tokenizer algorithm and actual token-ID/span overlap? Does a BPE subset condition hold?
3. Under one fixed dataset, prompt set, training budget, and student architecture, which teacher improves held-out quality and generated-text efficiency?
4. Can the Qwen3.5-9B active parameter count and stage wording be resolved from a publisher source beyond the card/config metadata already pinned?
5. What exact total and active parameter counts does AllenAI publish for Olmo-Hybrid-7B, if any?
6. Are the linked NVFP4 and GGUF artifacts derived from the exact base revisions in this manifest, and what are their tokenizer/config/revision relationships?
7. Which cross-tokenizer loss is appropriate for each vocabulary pairing, and what are its compute/memory costs on the available training setup?
8. Which publisher license terms and exact license files govern any future weight use or redistribution? The manifest preserves missing URIs and license file URLs; this report is not a license interpretation.
9. Do any candidate-specific teacher advantages survive a matched evaluation after separating base-model knowledge transfer from instruction/post-training behavior?

## Source table

The source IDs below are used in the evidence labels above. Each paper locator refers to the opened HTML body, not only its abstract. Candidate cards are pinned to the manifest revision; tokenizer/config/API-tree URLs are recorded in the JSON under the relevant field groups.

| ID | Primary source | Opened locator / role |
|---|---|---|
| S01 | [Qwen3.5-35B-A3B-Base pinned model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/resolve/0f0813072d2358973511097385626f21fcb6d422/README.md) | Model overview, training stage, architecture and parameter disclosures |
| S02 | [Nemotron 3.5 Lightning 30B-A3B Base BF16 pinned model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16/resolve/434456c9a6753f29d24e23c95d622aaf17111b3b/README.md) | Model overview, base-stage statement, architecture and parameter disclosures |
| S03 | [Gemma 4 26B-A4B base pinned model card](https://huggingface.co/google/gemma-4-26B-A4B/resolve/24548b62aa021d562695c04aaf7758a1ea47990b/README.md) | Model overview, architecture and card parameter wording |
| S04 | [Gemma 4 26B-A4B-it pinned model card](https://huggingface.co/google/gemma-4-26B-A4B-it/resolve/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/README.md) | Instruction-tuned stage, architecture and parameter wording |
| S05 | [LFM2.5-8B-A1B-Base pinned model card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base/resolve/6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8/README.md) | Base stage, parameter counts, LFM2.5 architecture and quant link |
| S06 | [Olmo-Hybrid-7B pinned model card](https://huggingface.co/allenai/Olmo-Hybrid-7B/resolve/4f1cc566f9fdf3ce68da2ab6a788a83d89896dcf/README.md) | 7B title, base/derived stage table, GDN/attention ratio and missing exact counts |
| S07 | [Qwen3.5-9B-Base pinned model card](https://huggingface.co/Qwen/Qwen3.5-9B-Base/resolve/68c46c4b3498877f3ef123c856ecfde50c39f404/README.md) | Base note, conflicting overview stage, architecture and total parameter disclosure |
| S08 | [Official Nemotron 3.5 NVFP4 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) | Separate linked quantized repository and its own model/deployment page |
| S09 | [Official LFM2.5 GGUF model card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) | Separate linked GGUF repository; Q4_K_M usage instructions |
| S10 | [Gemma 4 Technical Report](https://arxiv.org/html/2607.02770) | §§2.4–2.6 and 3: pretraining, QAT, MTP drafter and instruction tuning |
| S11 | [Olmo Hybrid: From Theory to Practice and Back](https://arxiv.org/html/2604.03444) | §§2.1, 4, 5.1: architecture, scaling experiments and hybrid-ratio ablations |
| S12 | [Nemotron 3 Nano technical report](https://arxiv.org/html/2512.20848) | §§2.1, 4: the 2025 Nano architecture and quantization; not the 2026 Base checkpoint |
| S13 | [NVIDIA Nemotron 3 white paper](https://arxiv.org/html/2512.20856) | §§2.1–2.4: family hybrid, LatentMoE, MTP, NVFP4; family-specific claims |
| S14 | [Cross-Tokenizer Likelihood Scoring Algorithms for Language Model Distillation](https://arxiv.org/html/2512.14954) | §§3–4, 6, appendices: BPE conversion and experiments |
| S15 | [GKD: A General Knowledge Distillation Framework for Large-scale Pre-trained Language Model](https://arxiv.org/html/2306.06629) | §§3–4: framework and method experiments |
| S16 | [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/html/2306.08543) | §2 and §3: reverse-KL and on-policy procedure |
| S17 | [DistiLLM: Towards Streamlined Distillation for Large Language Models](https://arxiv.org/html/2402.03898) | §§3–5: skew-KL, adaptive off-policy sampling and experiments |
| S18 | [CTPD: Cross Tokenizer Preference Distillation](https://arxiv.org/html/2601.11865) | §§3–4: aligned spans and DPO-style preference transfer |
| S19 | [Dual-Vocabulary Language Model for Cross-tokenizer Distillation](https://arxiv.org/html/2609.33816) | §§3–4 and Appendix A.7: DVLM method, experiments and limitations |
| S20 | [On-Policy Context Distillation for Language Models](https://arxiv.org/html/2602.12275) | §§3–4.7: method, experiential knowledge and system-prompt experiments |
| S21 | [Qwen3 Technical Report](https://arxiv.org/html/2505.09388) | §4.5 and §4.7: family-specific strong-to-weak distillation discussion |
| S22 | [Gemma 3 Technical Report](https://arxiv.org/html/2503.19786) | §§2.3, 5.4: 2025 family QAT and teacher/student context |
| S23 | [DeepSeek-R1 report](https://arxiv.org/html/2501.12948) | Appendix F and Appendix B.4.3: reasoning distillation and training details |
| S24 | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/html/2412.06464) | §§3–4: gated delta rule, hybrid architecture and reported experiments |
| S25 | [Transformers are SSMs: Structured State Space Duality](https://arxiv.org/html/2405.21060) | §§6–8: SSD cost, Mamba-2 architecture and systems discussion |
| S26 | [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/html/2404.19737) | §§2–3: multi-token objective and reported experiments |
| S27 | [Qwen3.5-Omni Technical Report](https://arxiv.org/html/2604.15804) | §§2, 5: adjacent Omni-family source only; not the exact text-base model |
| S28 | [Hugging Face Hub API documentation](https://huggingface.co/docs/hub/en/api) | Hub API endpoint documentation used to orient metadata retrieval |
| S29 | [Hugging Face OpenAPI Markdown](https://huggingface.co/.well-known/openapi.md) | Model-info, commit-list and tree endpoint schemas; retrieved with curl |

## Search log

**Qualifying primary-source count: 27 distinct sources (S01–S27).** Each source below was opened on 2026-10-24 at the listed pinned model card or paper-body sections. The remaining two rows document API retrieval methodology and are additional sources.

- **S01:** fetched the revision-pinned Qwen3.5-35B-A3B-Base README.md with curl and read its model overview, stage, architecture, and parameter sections.
- **S02:** fetched the revision-pinned Nemotron 3.5 Lightning Base BF16 README.md with curl and read its model overview, base-stage statement, architecture, and parameter sections.
- **S03:** fetched the revision-pinned Gemma 4 base README.md with curl and read its model overview, architecture, parameter, and license sections.
- **S04:** fetched the revision-pinned Gemma 4-it README.md with curl and read its model overview, instruction-tuned stage, architecture, parameter, and license sections.
- **S05:** fetched the revision-pinned LFM2.5 Base README.md with curl and read its model overview, stage, architecture, parameter, and quant-link sections.
- **S06:** fetched the revision-pinned Olmo-Hybrid-7B README.md with curl and read its overview, stage table, architecture, parameter-label, and quantization sections.
- **S07:** fetched the revision-pinned Qwen3.5-9B-Base README.md with curl and read its repository description, Model Overview, architecture, and parameter sections.
- **S01–S07 metadata:** exact pinned revisions and field-group API/config/tokenizer/tree URLs are recorded in the JSON manifest.
- **S08:** opened the official Nemotron NVFP4 Hub model page in the web tool; reviewed model identity, deployment instructions, and linked model-card sections.
- **S09:** opened the official LFM2.5 GGUF Hub model page in the web tool; reviewed GGUF format and Q4_K_M usage instructions.
- **S10:** opened the Gemma 4 arXiv HTML body; reviewed §§2.4–2.6 and §3.
- **S11:** opened the Olmo Hybrid arXiv HTML body; reviewed §§2.1, 4, and 5.1.
- **S12:** opened the Nemotron 3 Nano arXiv HTML body; reviewed §§2.1 and 4, keeping it distinct from the 2026 candidate.
- **S13:** opened the NVIDIA Nemotron 3 white-paper HTML body; reviewed §§2.1–2.4.
- **S14:** opened the Cross-Tokenizer Likelihood Scoring arXiv HTML body; reviewed §§3–4, §6, and appendices.
- **S15:** opened the GKD arXiv HTML body; reviewed §§3–4.
- **S16:** opened the MiniLLM arXiv HTML body; reviewed §2 and §3.
- **S17:** opened the DistiLLM arXiv HTML body; reviewed §§3–5.
- **S18:** opened the CTPD arXiv HTML body; reviewed §§3–4.
- **S19:** opened the DVLM arXiv HTML body; reviewed §§3–4 and Appendix A.7.
- **S20:** opened the OPCD arXiv HTML body; reviewed §§3–4.7.
- **S21:** opened the Qwen3 arXiv HTML body; reviewed §4.5 and §4.7.
- **S22:** opened the Gemma 3 arXiv HTML body; reviewed §§2.3 and 5.4.
- **S23:** opened the DeepSeek-R1 arXiv HTML body; reviewed Appendix F and Appendix B.4.3.
- **S24:** opened the Gated Delta Networks arXiv HTML body; reviewed §§3–4.
- **S25:** opened the Mamba-2/SSD arXiv HTML body; reviewed §§6–8.
- **S26:** opened the Multi-token Prediction arXiv HTML body; reviewed §§2–3.
- **S27:** opened the Qwen3.5-Omni arXiv HTML body; reviewed §§2 and 5 and retained it only as adjacent-family context.
- **S28:** opened the official Hugging Face Hub API documentation page.
- **S29:** the web tool could not parse the Markdown content type at the OpenAPI URL; fetched the same official URL with curl and read the model-info, commit-history and repo-tree endpoint definitions. The raw source link is retained above.

## Reproducibility and limits

**ANALYTIC [manifest source_urls; S28–S29]:** The metadata workflow uses the Hub model-info endpoint to pin main revisions, then pinned README.md/config.json/tokenizer/tree URLs. Only tokenizer.json or tokenizer.model and config.json were downloaded and hashed; safetensors sizes came from the API tree. No model weights were fetched. The seven repo trees had no linked quant files; external quant repositories were recorded from official candidate cards. The HF API docs and OpenAPI schema are listed as S28–S29.

**REPORTED [S01–S27, locators in source table]:** Architecture and method summaries describe what model publishers and paper authors report. **ANALYTIC [manifest tokenizer hashes and API-tree records]:** The two-tokenizer digest equality and repository-tree checks are deterministic comparisons. **HYPOTHESIS [S14 §§3–4; S18–S20 methods sections]:** Candidate quality, license suitability, cross-tokenizer compatibility, and physical N64 behavior remain untested and require separate evidence.
