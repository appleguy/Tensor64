# v3 teacher candidate manifest draft v1

- **Fetched:** Original seven rows at 1:13 PM PDT; three additions at 5:43 PM PDT, 2026-10-24
- **Scope:** Public Hugging Face metadata only. No model weights were downloaded.

The paired [JSON manifest](2026-10-24_teacher_v3_candidate_manifest_draft_v1.json) contains the full 40-character main revision observed for each model, API timestamps, license metadata, card stage and parameter claims, architecture classes, full tokenizer/config SHA-256 values, safetensors file names and byte sizes from the pinned API tree, source URLs for each field group, and linked official quant artifacts. The three additions also record vocabulary sizes and whether GGUF/Q4 files were found for the exact candidate or only for a related checkpoint. Unknown values are recorded as MISSING.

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
| [LiquidAI/LFM2.5-24B-A2B-Base](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-Base/tree/9156f24f4a227a259b09011f4e0295aa8f57db01) | base | lfm2_moe · Lfm2MoeForCausalLM | 24.0B total / 2.45B active* | 10 shards |
| [inclusionAI/Ling-3.0-tiny-base](https://huggingface.co/inclusionAI/Ling-3.0-tiny-base/tree/bab7297fa02713af237e378bf21107718b8e0e1a) | base | bailing_hybrid · BailingMoeV3ForCausalLM | 7.9B total / 1.3B active* | 2 shards |
| [nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/b366b87f762ea334ba3eb55912031baba1515810) | post-trained | dory · DoryForCausalLM | 4B total / active: MISSING | 1 shard |

The JSON stores full revisions, dates, and hashes. It also records each card’s architecture description, exact license card link, all safetensors shard sizes, and source URLs. Qwen 9B’s card says “pre-trained-only” in its repository note but also lists “Pre-training & Post-training” in the Model Overview; that wording conflict is retained on its row. For Olmo, “7B” is preserved as the card’s nominal title label while the exact total and active counts remain MISSING.

For the additions, config vocab sizes are 128,000 (LFM2.5), 157,184 (Ling-3.0-tiny), and 131,072 (Dory1.0). *LFM2.5’s card table rounds active parameters to 2B while its detailed feature list says 2.45B. Ling’s card table says 1.3B active, while a key-features paragraph separately says 5.1B non-embedding active and gives a different routed-expert count; the source discrepancy is retained in JSON. Dory’s card describes supervised fine-tuning and reinforcement learning after pre-training, so it is marked post-trained.

## Quant artifacts and revision check

- Nemotron’s card links the official [NVFP4 optimized-inference repository](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4).
- LFM2.5’s card links the official [GGUF repository](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF).
- No GGUF/quant files were found in the seven pinned repo trees. Olmo’s card includes a bitsandbytes 8-bit loading example; it does not list a separate quantized model repository.
- Nemotron’s main commit-history API returned seven commits and includes full revision 434456c9a6753f29d24e23c95d622aaf17111b3b, matching the requested 434456c9… prefix.
- LFM2.5’s exact `-Base` repo has no GGUF/Q4 file. Its card links an official GGUF for the post-trained sibling, which has Q4_K_M and QAD-Q4_0 files.
- Ling-3.0-tiny-base has community GGUF conversions with Q4_K_M and Q4_K_S. The official inclusionAI GGUF is for the post-trained Ling-3.0-tiny sibling and also has Q4_K_M.
- Dory1.0-4B has an official NVIDIA Q5_K_M GGUF; no Q4 file was listed in that repo tree.

## Method and sources

For each candidate, the Hugging Face model-info API was queried at main; the returned SHA was used to fetch the card, config.json, tokenizer file, and recursive repo tree. The JSON provides source URLs by field group, including the API endpoints, pinned raw files, and pinned tree. The official [Hugging Face Hub API reference](https://huggingface.co/docs/hub/en/api) describes the model-info, tree, and commit-list endpoints used here.

Only tokenizer.json was selected for each row and hashed with zhash; config.json was hashed separately. Safetensors and quantized weight files were not downloaded or hashed; their names and sizes were read from the pinned Hugging Face API tree metadata.

## Research addendum: implications for the v3 teacher shortlist

**Scope and decision status:** This is a public-source review of the three added rows and their bearing on teacher selection. It adds no measurements, downloads no weights, and does not authorize teacher inference, training, or a v3 freeze. The active project status remains the proposal and admission state recorded in the [v3 evaluation report](2026-10-24_teacher_selection_v3_fresh_eval_report.md) and [decision ledger](ULTRA_DECISION_LEDGER.md).

### Questions answered

1. **What exact checkpoints were added, and which track do they belong to?**

   **REPORTED:** LiquidAI/LFM2.5-24B-A2B-Base at revision 9156f24f4a227a259b09011f4e0295aa8f57db01 is labeled a pre-trained base checkpoint. Its card describes a 24.0B total / 2.45B active model with 128,000 vocabulary entries and a hybrid of short-convolution and GQA layers. The card also says this base checkpoint includes two mid-training phases, so “base” here does not mean “pretraining only.” [S08, Model Details, lines 198–218]

   **REPORTED:** inclusionAI/Ling-3.0-tiny-base at bab7297fa02713af237e378bf21107718b8e0e1a is the final WSM-merged base checkpoint. The card says merged checkpoints have not undergone post-training. Its model table says 7.9B total / 1.3B active, with 18 KDA and 6 Gated MLA layers and vocabulary size 157,184. [S09, Introduction and Model Overview, lines 75–105]

   **REPORTED:** NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 at b366b87f762ea334ba3eb55912031baba1515810 is post-trained: its card lists pretraining, supervised fine-tuning, and reinforcement learning. It reports 4B total parameters, a looped latent-recurrent normalized-GPT architecture, a shared 20-layer recurrent block, and context up to 256K; the manifest leaves active parameter count MISSING. [S10, Model Summary and Training Methodology, lines 201–215 and 432–446]

2. **What quantized artifacts exist for these exact checkpoints?**

   **REPORTED:** The exact LFM2.5-24B-A2B-Base repository tree contains no GGUF/Q4 files. Its card-linked official 24B GGUF repository is for the post-trained LFM2.5-24B-A2B sibling and lists Q4_K_M and QAD-Q4_0; those files do not establish an exact-base quant. [S08, Model Details, lines 218–223; S12, Q4_K_M usage and model summary]

   **REPORTED:** Ling-3.0-tiny-base has community Q4_K_M and Q4_K_S GGUF conversions whose model card identifies the exact base as the source. The official inclusionAI GGUF is for the post-trained Ling-3.0-tiny sibling and includes Q4_K_M. Keep those provenance tracks distinct. [S15, About and quantization files; S14, Q4_K_M usage]

   **REPORTED:** The official Dory GGUF repo exposes Q5_K_M; its inspected tree had no Q4 file. An official NVFP4 repository also exists, but NVFP4 is not a Q4 GGUF. [S16, Model Summary and Quantized Checkpoints; S17, repository format]

3. **What does this metadata imply for the architecture and teacher comparison?**

   **ANALYTIC:** Active parameter count is not a weight-storage measurement. The 24B LFM and 7.9B Ling checkpoints retain their full expert parameters in the checkpoint even when only a subset is active per token; comparing their active counts alone cannot prove storage fit, teacher scoring throughput, or N64 deployment feasibility. Use actual pinned weight sizes and measured working sets for those questions. [S08 and S09, Model Overview; project [requirements](../USER_REQUIREMENTS.md)]

   **ANALYTIC:** The three additions should not be placed in one unqualified likelihood rank. LFM and Ling are base-track checkpoints; Dory has SFT and RL and belongs in a separate post-trained behavior/transfer track. This matches the v3 protocol’s explicit separation of base likelihood and post-trained behavior. [S08–S10; v3 evaluation report §1]

   **ANALYTIC:** The three tokenizer vocabularies differ (128,000; 157,184; 131,072). Token-string or boundary matching alone does not make teacher distributions comparable token by token. Any soft-target comparison needs a defined student-vocabulary projection or a shared-byte/sequence scoring method and a measured account of unmapped probability mass. The existing tokenizer axis report says prior candidate alignment evidence is not probability-mass alignment; these three rows have not been scored under such a protocol. [S08–S10; [tokenizer and N64 axes](2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md); S21 §3.3]

   **ANALYTIC:** Large context advertised on a card is not evidence of a useful Tensor64 runtime context. The target N64 program has an 8 MiB RDRAM budget and a 256-token resident hot-KV target with larger effective history through cartridge-backed tiers; full model storage and state behavior require separate packing and physical validation. The teacher is an offline source for a small student, not a direct N64 deployment candidate. [S08–S10; [user requirements](../USER_REQUIREMENTS.md)]

### Ranked research recommendations

This is a **HYPOTHESIS ranking of follow-up research value**, not a quality ranking and not a decision to freeze any candidate.

1. **Ling-3.0-tiny-base — resolve then assess as the architecture-diversity base arm.** The card provides a WSM-merged, not-post-trained base checkpoint and a distinctive hybrid linear-attention/MoE design. Before any scoring, reconcile the card’s internal conflict: its key-features text says 512 routed experts and 5.1B activated non-embedding parameters, while the model table says 128 routed experts and 1.3B active. Check the pinned config and, if needed, ask the publisher for clarification; preserve the conflicting card statements rather than silently choosing one. Its exact-base community Q4 artifact is useful for research but is not official. [HYPOTHESIS; REPORTED evidence: S09 lines 88–105, S15]

2. **LFM2.5-24B-A2B-Base — assess as a larger base-teacher challenger if a large-teacher arm is still wanted.** It offers a clear 24B/2.45B hybrid MoE checkpoint, but it has a 128K vocabulary and no exact-base GGUF in the reviewed repository. The 24B Q4 artifact is a post-trained sibling. The candidate therefore needs a tokenizer/teacher-scoring plan and actual storage/throughput accounting before it can be compared fairly with existing large challengers. [HYPOTHESIS; REPORTED evidence: S08, S12]

3. **Dory1.0-4B-BF16 — retain only for the post-trained behavior track.** Its looped latent-recurrent architecture is a useful distinct hypothesis, but a quality or likelihood comparison with base checkpoints would mix different training stages. Active parameter count is missing, and the official GGUF found is Q5_K_M rather than Q4. Study its loop-count, recurrence-state, and output behavior only under a separately defined protocol. [HYPOTHESIS; REPORTED evidence: S10, S16]

The existing v3 evaluation report already proposes the fresh CE-only student as the causal control and caps a controlled pilot shortlist at three teachers. These three rows do not automatically displace the existing shortlist: selection should follow common student-transfer outcomes, actual end-to-end teacher-scoring cost, and on-console constraints, not parameter count or card benchmark scores. [ANALYTIC; v3 evaluation report §§0, 2, 10]

### What changed in 2025–2026 that matters here

- **REPORTED:** Hybrid recurrent/linear-attention plus global attention is now represented by multiple released checkpoints and research evaluations. The LFM2 report describes hardware-in-the-loop architecture search and a convolution/GQA hybrid for its family; the Ling card names KDA plus Gated MLA; the OLMo Hybrid paper reports ablations of interleaved Gated DeltaNet and attention ratios, selecting a 3:1 linear-to-attention design at the studied scales. These are distinct architectures, not evidence that one will map efficiently to N64’s CPU/RSP. [S21 §2; S09 lines 88–105; S23 §4.3 / lines 630–638]

- **REPORTED:** Ling exposes pre-trained, mid-trained, and WSM-merged checkpoints. Its base card defines the merged artifact as WSM merged and explicitly says it has not undergone post-training. The 2025 WSM paper presents checkpoint merging as a way to emulate learning-rate decay schedules while removing the conventional decay phase. This changes the meaning of “base” at the checkpoint level, so stage provenance belongs in the manifest. [S09 lines 75–85; S18–S19 lines 76–84; S22 §§1–4]

- **REPORTED:** A 2025 LFM2 report describes a decoupled top-K distillation loss that matches probability mass assigned to the teacher’s top-K set separately from conditional probabilities within that set. This is a relevant design option for a future transfer pipeline, but the paper discusses LFM2 and does not prove the exact LFM2.5-24B card used that recipe. [S21 §3.3]

- **REPORTED:** The opened 2026 Gemma 4 report describes QAT variants including mobile low-bit weights and Q4_0. Dory’s card separately says its pretraining used NVFP4 for an initial portion and BF16 thereafter, and it offers multiple export formats. Quantized release formats and training-time quantization are now varied enough that “4-bit” must name the format, checkpoint stage, and exact artifact. [S24 §2.5; S10 Training Methodology; S16 Model Summary]

- **REPORTED:** Two 2025 ACL studies caution against selecting teachers by size or teacher score alone. The Capacity Gap study derives its pilot law from small-model experiments and itself says large-scale extrapolation remains unknown; a second study finds teacher task expertise can matter more than teacher benchmark strength in its 0.5B–7B student and 3B–14B teacher settings. These results are reasons to measure the Tensor64 student directly, not universal numerical laws for this project. [S28 §§2.2–4; S29 §1 and §4]

### What not to do

- **ANALYTIC:** Do not treat these manifest additions as a v3 freeze, permission to resume paused KD, approval to download weights, or authorization for GPU work. The current proposal and admission rules remain authoritative. [v3 evaluation report §0; decision ledger, 2026-10-24 entries]
- **ANALYTIC:** Do not treat a post-trained sibling’s Q4 file as an exact-base quant, or call Dory’s NVFP4 or Q5_K_M artifact “Q4 GGUF.” Preserve exact repo and checkpoint provenance. [S12, S14–S17]
- **ANALYTIC:** Do not compare Dory raw likelihood directly to the base-track candidates, or compare raw token logits across different tokenizer IDs without an explicit projection and tail-mass treatment. [S08–S10; tokenizer and N64 axes report]
- **ANALYTIC:** Do not infer fit from active parameter count, nominal “B” labels, advertised context length, or a quant file’s name. Require pinned full-weight sizes, cache/state requirements, measured peak memory, and the applicable hardware route. [S08–S10; v3 evaluation report §1]
- **ANALYTIC:** Do not use vendor-reported benchmark values from unlike model stages and protocols as a common rank. The new cards can define hypotheses and provenance, not an apples-to-apples Tensor64 outcome. [S08–S10; v3 evaluation report §§0–3]

### Open questions

- **MISSING:** Does LiquidAI provide a resolvable license text for the pinned 24B base? Its API reports lfm1.0, the card links LICENSE, and the pinned repository had no retrievable license file; the manifest records the URI as MISSING. Resolve terms before redistribution or training-data use.
- **MISSING:** Which Ling values are authoritative for routed experts and active parameters? The base card conflicts; the pinned config, tensor geometry, and publisher clarification should be checked before using active-count claims in cost models.
- **MISSING:** Can the three teacher tokenizers be projected into the currently selected Tensor64 student tokenizer with acceptable coverage and calibrated probability mass? No candidate-specific soft-target projection or held-out transfer result exists for these additions.
- **MISSING:** What is Dory’s active compute and recurrent state cost at each loop count, and can a student learn from its post-trained targets without conflating the base-likelihood experiment?
- **MISSING:** Are exact, license-compatible and numerically acceptable quantized artifacts available for the checkpoints actually selected? Repository presence alone does not establish fidelity, resident fit, or useful throughput.
- **MISSING:** Do any of these three improve the same fresh CE-only student on held-out quality per actual GPU-hour while meeting the project’s eventual physical-N64 memory, cartridge, latency and correctness constraints?

### Primary-source table

The model pages and papers below were opened directly and inspected at the cited sections or repository evidence. Sources S01–S29 are the unique source IDs used in the search log. For the three manifest rows, pinned revisions and file hashes remain in the JSON; source URLs here point to the corresponding public card or primary paper.

| ID | Primary source opened | Locator used | Evidence role |
|---|---|---|---|
| S01 | [Qwen3.5-35B-A3B-Base card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) | Model Overview; files | Existing large base candidate context |
| S02 | [Nemotron 3.5 Lightning Base card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16) | Model Overview; architecture | Existing large base candidate context |
| S03 | [Gemma 4 26B-A4B card](https://huggingface.co/google/gemma-4-26B-A4B) | Model card; architecture and stage | Existing base candidate context |
| S04 | [Gemma 4 26B-A4B-it card](https://huggingface.co/google/gemma-4-26B-A4B-it) | Model card; instruction-tuned stage | Base versus tuned lineage |
| S05 | [LFM2.5-8B-A1B-Base card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base) | Model Details; parameter claims | Existing small base candidate context |
| S06 | [OLMo-Hybrid-7B card](https://huggingface.co/allenai/Olmo-Hybrid-7B) | Model Overview; architecture | Existing hybrid base candidate context |
| S07 | [Qwen3.5-9B-Base card](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | Model Overview; stage wording | Historical comparator and stage caveat |
| S08 | [LFM2.5-24B-A2B-Base card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-Base) | Model Details, lines 198–223 | Base stage, parameters, layers, vocab, sibling link |
| S09 | [Ling-3.0-tiny-base card](https://huggingface.co/inclusionAI/Ling-3.0-tiny-base) | Introduction and Model Overview, lines 75–105 | WSM stage, architecture, active-count conflict |
| S10 | [Dory1.0-4B-BF16 card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | Model Summary and Training Methodology, lines 201–215, 432–446 | Post-training, looped architecture, total count |
| S11 | [LFM2.5-24B-A2B card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) | Model Details; post-trained sibling | LFM checkpoint stage separation |
| S12 | [LFM2.5-24B-A2B-GGUF repo](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) | Q4_K_M and QAD-Q4_0 formats | Official quant exists for sibling |
| S13 | [Ling-3.0-tiny card](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | Model card; post-trained lineage | Ling sibling stage |
| S14 | [Official Ling-3.0-tiny-GGUF repo](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF) | Q4_K_M usage and files | Official sibling quant |
| S15 | [Community Ling-3.0-tiny-base-GGUF repo](https://huggingface.co/mradermacher/Ling-3.0-tiny-base-GGUF) | About and provided quants | Exact-base community Q4 evidence |
| S16 | [Official Dory1.0-4B-GGUF repo](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF) | Model Summary; Quantized Checkpoints | Q5_K_M exists; no Q4 file in inspected tree |
| S17 | [Official Dory1.0-4B-NVFP4 repo](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4) | Model summary and format | NVFP4 is a distinct export |
| S18 | [Ling-3.0-tiny-base-30T card](https://huggingface.co/inclusionAI/Ling-3.0-tiny-base-30T) | Checkpoint-stage table | Pretrained lineage |
| S19 | [Ling-3.0-tiny-base-midtrain card](https://huggingface.co/inclusionAI/Ling-3.0-tiny-base-midtrain) | Checkpoint-stage definitions | Mid-trained versus merged lineage |
| S20 | [LFM2.5-8B-A1B card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) | Model Details; post-trained sibling | Existing LFM family stage contrast |
| S21 | [LFM2 Technical Report](https://arxiv.org/html/2511.23404) | §2 and §3.3 | Hybrid design and decoupled top-K KD |
| S22 | [WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging](https://arxiv.org/html/2507.17634) | §§1–4 | 2025 checkpoint-merge training method |
| S23 | [OLMo Hybrid: From Theory to Practice and Back](https://arxiv.org/html/2604.03444) | §4.3, lines 630–638 | 3:1 Gated DeltaNet/attention ablation |
| S24 | [Gemma 4 Technical Report](https://arxiv.org/html/2607.02770) | §2.5, lines 139–150 | QAT and low-bit formats |
| S25 | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/html/2412.06464) | §§3.3–4, lines 169–180, 237–270 | Gated DeltaNet memory, hybrid and throughput experiments |
| S26 | [Transformers are SSMs: Structured State Space Duality](https://arxiv.org/html/2405.21060) | §§3.4 and 5.3, lines 416–418, 723–750 | Recurrent/attention sequence-computation relationship |
| S27 | [Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/html/2312.06635) | Introduction, lines 95–103 | Linear recurrence and chunkwise training background |
| S28 | [Towards the Law of Capacity Gap in Distilling Language Models](https://aclanthology.org/2025.acl-long.1097.pdf) | §§2.2–4, PDF pp. 2–5 | Capacity-gap evidence and its scale limits |
| S29 | [On the Generalization vs Fidelity Paradox in Knowledge Distillation](https://aclanthology.org/2025.findings-acl.923.pdf) | §1, §4, PDF pp. 1 and 6–8 | Task expertise, teacher score, and fidelity findings |

### Search log

The browser tool opened every source in the table as a model card, repository page, or full paper body. This log names all **29 distinct primary pages actually opened**; page abstracts or search-result snippets were not counted in place of the full papers.

- Direct model-card opens for the existing shortlist and stage comparisons: S01 Qwen3.5-35B-A3B-Base; S02 Nemotron 3.5 Lightning Base; S03 Gemma 4 26B-A4B; S04 Gemma 4 26B-A4B-it; S05 LFM2.5-8B-A1B-Base; S06 OLMo-Hybrid-7B; S07 Qwen3.5-9B-Base; S08 LFM2.5-24B-A2B-Base; S09 Ling-3.0-tiny-base; S10 Dory1.0-4B-BF16.
- Direct official or community repository opens for stage and quant-artifact verification: S11 LFM2.5-24B-A2B; S12 LFM2.5-24B-A2B-GGUF; S13 Ling-3.0-tiny; S14 inclusionAI/Ling-3.0-tiny-GGUF; S15 mradermacher/Ling-3.0-tiny-base-GGUF; S16 NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF; S17 NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4; S18 Ling-3.0-tiny-base-30T; S19 Ling-3.0-tiny-base-midtrain; S20 LFM2.5-8B-A1B.
- Full-paper searches and body opens: S21 LFM2 Technical Report (search: Liquid Foundation Models LFM2 technical report 2511.23404); S22 WSM paper (search: WSM Decay-Free Learning Rate Schedule via Checkpoint Merging); S23 OLMo Hybrid paper (search: OLMo Hybrid 7B paper arXiv); S24 Gemma 4 Technical Report (search: Gemma 4 technical report arXiv); S25 Gated Delta Networks paper (search: Gated Delta Networks 2412.06464); S26 Mamba-2 / Structured State Space Duality paper (search: Transformers are SSMs Mamba-2); S27 Gated Linear Attention paper (search: Gated Linear Attention Transformers hardware-efficient training); S28 ACL Capacity Gap paper (search: 2025 distillation capacity gap teacher student language model); S29 ACL Generalization vs Fidelity paper (opened from the ACL Anthology full-paper page).

An additional OpenReview search for the 2026 GRACE distillation paper reached an anti-bot verification page rather than its paper body. A direct curl attempt to https://openreview.net/pdf?id=m276fke38H returned HTTP 403. GRACE is therefore not included in the 29-source count or used for claims; the accessible ACL full papers and other primary sources above were used instead.
