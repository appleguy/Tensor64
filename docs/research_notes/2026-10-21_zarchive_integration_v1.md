# z-archive integration for Tensor64 data archives — 2026-10-21

**Owner direction (REPORTED):** “Please ensure we using / developing z-archive alongside the OCR stuff and general search ability and enrichment of such data archives?” Earlier: “Work with z-archive project to improve state of the art OCR enrichment.” Source: delegated task `/Volumes/NVM/AI Agent Runtime/state/zd/20261021-013116-56fd/task.md`; OCR plan §Recommendation.

## Archive mapping

| Tensor64 artifact | z-archive identity and record mapping | Evidence and limits |
|---|---|---|
| Screened JSONL | Register the JSONL file and its source directory as occurrences. Keep the screened row ID (`id`) as the stable document key; represent each row’s text as a content-bound `screened_document` record derived from the exact JSONL file content ID or an explicitly retained canonical row-byte identity. Preserve `source_group`, `meta`, `origin`, `rights_note`, screen/policy version, and source link. Use domains such as `training-corpus` and `retro-magazine` to separate retrieval scopes. | **REPORTED:** retro pipeline rows carry `text`, `id`, `source_group`, `meta`, `origin`, and `rights_note`; unknown page stays null. The retro screen kept 590/744 passages from 184 issues and applied no license gate. See [`2026-10-20_retro_pipeline_v1.md` §§Normalizer and screening, Outputs](2026-10-20_retro_pipeline_v1.md) and [`2026-10-20_retro_screen_results_v1.md` §§Method, Totals](2026-10-20_retro_screen_results_v1.md). A screened row is a policy-filtered derivative, not the original source. |
| G1/G2 compiled roots and `docmeta` | Register the root directory, `build_manifest.json`, data/index files, and `docmeta.jsonl`/Parquet as source occurrences. Bind records to exact file content IDs. Preserve the root-manifest SHA, tokenizer identity, source/shard/policy registries, and the `doc_ordinal` join from `docmeta` to the numeric index. Keep `groups.tsv` and its manifest-pinned hash alongside the root. | **REPORTED:** G2 uses a token stream plus fixed-width index; `docmeta` carries URL, original ID, shard/row, and title keyed by global `doc_ordinal`; source IDs map through manifest registries. See [`2026-10-18_ddp_two_4090_receipt_v1.md` §§Root and binary index, metadata](2026-10-18_ddp_two_4090_receipt_v1.md). The numeric index alone does not contain complete source provenance. The root remains a build artifact whose input manifests and screening outputs are separately retained. |
| Raw source shards | Keep the acquired Parquet/archive shards in their existing private store. Register paths or archive-member occurrences with exact content IDs, acquisition/source revision, checksum, and the registry’s shard ID. Link screened rows and compiled-root metadata back through source/shard/row identifiers; do not copy raw bytes into the catalog. | **REPORTED:** the root registry records source, shard filename, and upstream LFS SHA-256; raw/source manifests and roots have their own lifecycle. See the same root-format receipt, plus [`2026-10-19_luna_task_g2_registry_v1.md`](2026-10-19_luna_task_g2_registry_v1.md). This integration task did not read G1/G2 private corpora or access WRX80. |
| Retro magazine scans and IA derivatives | Keep original page scans/PDFs as their own content subjects and source occurrences when available. Attach OCR to the exact page-image bytes (or to an exact PDF content ID with stable page indices), and link the parent issue/archive item and member/page locator. The current IA text importer registers derivative occurrences only; it does not claim they are scans. | **REPORTED:** the pinned IA inventory lists 536 text derivatives (184 DjVuTXT, 176 hOCR, 176 gzip OCR Search Text); scans and PDFs are omitted from that inventory. See [`2026-10-20_retro_pipeline_v1.md` §Pinned IA inventory](2026-10-20_retro_pipeline_v1.md). Rights notes are provenance; access and OCR availability do not establish training rights. See §Rights and access status there. |
| OCR and human corrections | Store each engine pass as a retained content-bound enrichment record with input content ID, producer/version/model/config hash, page/block order, text, confidence scale, geometry, and runtime/source provenance. Store a correction as a separate human annotation derived from the machine record; preserve both. | **REPORTED:** z-archive’s ADR-030 contract makes closed metadata-root records authoritative and SQLite/FTS rebuildable; the new producer contract specifies the OCR payload. See z-archive `docs/contracts/records.md` §§1–5 and [`OCR-ENRICHMENT-PRODUCER-2026-10-21.md`](../../../z-archive/docs/OCR-ENRICHMENT-PRODUCER-2026-10-21.md). |

**ANALYTIC — proposed mapping:** the z-archive identities and record links in the table preserve exact bytes, source provenance, derived text, and locators as distinct layers. These are integration recommendations grounded in the source formats and z-archive's ADR-030 contract.

The 2026-10-20 OCR plan recommends comparing DeepSeek-OCR 2, PaddleOCR-VL 1.6, and Surya 2 with Apple Vision and Tesseract baselines on the same pages. The local Tesseract run was 1.018 pages/s over 20 pages; its output was not human-checked, so that is throughput evidence only, not an accuracy result. **HYPOTHESIS:** prepare a small page-level reference set before choosing a producer. See [`2026-10-20_ocr_enrichment_plan_v1.md` §§Recommendation, Five-issue pilot, Acceptance evidence](2026-10-20_ocr_enrichment_plan_v1.md).

## Search now and later

**REPORTED — working FTS slice:** z-archive `catalog import-text` registers the read-only IA derivative directory, creates content-bound `ocr_text` records, and rebuilds the existing record FTS projection. The completed pilot imported 536/536 derivatives into a new local catalog, covering 22,043 pages and 216,749 blocks; no unsupported files were encountered. Query:

```text
zarchive catalog find-text --db <pilot>/catalog.sqlite 'Mario AND Luigi' --limit 5
```

It returned five issue hits. The Nintendo Power Issue 154 hOCR result includes page `0113`, block `0017`, and the matching snippet; DjVuTXT and gzip results correctly remain issue-level where they lack page boundaries. The catalog and metadata root are in `/Volumes/NVM/AI Agent Runtime/state/z-archive-pilot/t64-retro-20261021-v2/`. This pilot is a derivative-search demonstration, not OCR quality evaluation or a training-admissibility decision.

**ANALYTIC — FTS first:** FTS is useful now for exact terms, issue titles, and page/block citations. Page-preserving hOCR makes results easier to inspect; flat text without form feeds must report page as unknown. Search should scope by archive/domain and retain rights/provenance fields with each result. Embeddings can follow as a separately versioned producer and a rebuildable vector projection; test lexical and hybrid retrieval on frozen questions and citations before making embeddings part of the default path. The existing `docs/contracts/embeddings.md` and z-archive `ARCHITECTURE.md` §5.4 provide the integration point.

## Store versus rebuild

- **Store durably:** raw/source bytes in their current owner-controlled stores; source manifests, checksums and acquisition records; screened JSONL and policy receipts; compiled roots with their build manifests and `docmeta`; ADR-030 enrichment/correction records; and stable source, shard, issue, page, and row locators.
- **Rebuild:** SQLite catalog tables, FTS text index, embedding/vector indexes, and query caches. Rebuild them from retained source occurrences plus closed metadata-root records; do not treat an index as the only copy of text, provenance, or screening state.
- **Keep identities separate:** original page bytes, IA text derivatives, normalized/screened passages, and compiled token roots have different content IDs and roles. `derived_from` links connect them without conflating their bytes or evidence. Rights notes remain explicit provenance, not a grant of training permission.

**REPORTED — measured pilot cost:** the optimized import ran at low priority in 110.88 seconds for 275,725,987 source bytes, with peak RSS 461,619,200 bytes (~440 MiB), below the 8 GiB task cap and using no GPU. Observed source-byte throughput was about 2.49 MB/s; CPU processing, including parsing and indexing, dominates, so this is not a disk ceiling estimate. No OCR model ran.

## Next three steps

1. Review a fixed sample of FTS issue/page hits against the source pages; record missing-page, reading-order, and false-hit cases without changing source text.
2. Build a small human-transcribed page/block reference set from rights-reviewed pages, then compare the proposed OCR engines and Apple Vision/Tesseract baselines on those same pages. Any GPU work goes through the WRX80 Lead.
3. Add a provenance-preserving adapter for screened JSONL and root `docmeta`, then compare FTS with later embeddings/hybrid retrieval using frozen queries and citation checks.

## Open decisions for owner

1. **OCR grounding:** A. Bind OCR to exact preserved page-image bytes (Recommended; strongest traceability). B. Continue derivative-only pilots, then add page-image OCR as a separate pass (less setup now, weaker scan comparison). C. Other (specify the preferred input identity).
2. **Rights handling:** A. Keep records searchable with rights state explicit and block training admission until reviewed (Recommended; separates discovery from eligibility). B. Require a rights review before indexing text (smaller searchable corpus, stricter intake). C. Other (specify the search and training gates).
3. **Page granularity:** A. Index hOCR by page and flat text with unknown page (Recommended; preserve available locators). B. Use issue-level records only until all sources have page maps (simpler, less precise citations). C. Other (specify the desired locator granularity).
4. **Semantic search:** A. Establish FTS quality and citation baseline first (Recommended; low-cost, reproducible baseline). B. Add an embedding producer after source/rights and query-set review (earlier semantic comparison, additional model/config/version state). C. Other (specify the desired rollout).

# Deep research update — 2026-10-21

## Answers to the research questions

### 1. What is the right durable boundary for OCR, search, and training archives?

**ANALYTIC:** Preserve source bytes and source occurrences separately from each OCR or normalization pass. Use the exact image or PDF content identity, producer/version/model/config hash, and any output-changing external input as the pass identity. Store page/block text, reading order, geometry, and source-provided confidence in a versioned enrichment record; store a human correction as a separate annotation linked to the machine result. This lets z-archive compare producers while keeping the Tensor64 screened row and compiled token root as later derivatives. It follows ADR-030 and the OCR producer spec; see z-archive [records contract §§2–5](../../../z-archive/docs/contracts/records.md), [OCR producer contract](../../../z-archive/docs/OCR-ENRICHMENT-PRODUCER-2026-10-21.md), and the existing archive map above.

**REPORTED:** The completed FTS slice imported 536 IA text derivatives without writing to source bytes, produced 22,043 pages and 216,749 blocks, and returned issue/page/block snippets for hOCR with page boundaries. The run did not OCR images or decide training admissibility. See the local [retro pipeline](2026-10-20_retro_pipeline_v1.md) and the exact query and pilot path in “Search now and later.”

### 2. What should search do first?

**ANALYTIC:** Use FTS over retained text now, with archive/domain filters and the strongest available issue/page/block locator. A hit should link back to the retained derivative or scan occurrence and identify the text-producing record. An input with no page map must stay issue-level or page-unknown; do not infer a page from position in a flat text file. Treat SQLite/FTS, vector indexes, and caches as rebuildable projections of closed ADR-030 records.

**HYPOTHESIS:** Add semantic or hybrid retrieval only after a frozen set of archive questions measures lexical recall, citation correctness, and the extra recall embeddings add. This isolates whether a vector projection helps readers find game names, characters, item names, and paraphrases without losing page evidence. The pilot query is a demonstration, not a retrieval-quality benchmark.

### 3. Which OCR candidates should Tensor64 compare?

These are **pilot priorities by fit to the work**, not a cross-benchmark accuracy ranking:

1. **PaddleOCR-VL 1.6 — first priority. HYPOTHESIS:** It is the newest compact candidate reviewed with both document-layout and physical-distortion results: its paper reports 96.33 on OmniDocBench v1.6 and 93.19 on Real5-OmniDocBench. Real5 covers scanning, warping, screen photography, illumination variation, and skew, which are relevant stressors for archive scans. It does not contain Nintendo Power ground truth, and the paper’s reported scores are not independent Tensor64 measurements. See [PaddleOCR-VL 1.6](https://arxiv.org/html/2606.03264) §5, Tables 2–3 and 8.
2. **DeepSeek-OCR 2 — second priority. HYPOTHESIS:** It is the most directly magazine-shaped published evaluation in the original shortlist: its OmniDocBench v1.5 test has 1,355 pages and includes a magazine category. The authors report 91.09 overall and reading-order edit distance 0.057; their category table reports magazine text ED 0.026 and reading-order ED 0.100, while newspaper text ED is 0.139. The newspaper caveat argues against treating compressed visual tokens as a general solution for dense print. See [DeepSeek-OCR 2](https://arxiv.org/html/2601.20552) §5, Tables 1 and 3, and §5.3.
3. **Surya 2 — third priority. HYPOTHESIS:** Keep it as a document-layout and speed comparator. Its official repository reports 83.3 on olmOCR-Bench and 5 pages/s on an RTX 5090; the repository’s benchmark table gives 41.8 on its old-scan slice. Those figures use a different benchmark from the PaddleOCR and DeepSeek numbers and omit the Apple-Silicon hardware detail needed for a local speed comparison. See [Surya’s official repository](https://github.com/datalab-to/surya), “Accuracy and speed,” “olmOCR-bench,” and the old-scan table.
4. **GLM-OCR — optional fourth candidate if the first comparison can absorb one more model. HYPOTHESIS:** Its 0.9B architecture and reported 94.62 on OmniDocBench v1.5 make it a plausible compact comparator. Its paper also documents two-stage layout-to-recognition error propagation, irregular reading-order limits, and degraded performance for low-resolution or distorted pages; those failure cases should be in any sample. See [GLM-OCR](https://arxiv.org/html/2603.10910) §§2, 3.1 and 6, plus the [official repository](https://github.com/zai-org/GLM-OCR).
5. **Apple Vision and Tesseract — required baselines, not model contenders. REPORTED:** Apple Vision exposes recognized text observations, confidence, normalized boxes, language settings, and fast/accurate paths. The local Tesseract 5.5.3 run already measured 1.018 pages/s on 20 pages with four threads, but its output was not human-checked. Keep this local throughput as a cost baseline only. See [Apple’s Vision guide](https://developer.apple.com/documentation/vision/recognizing-text-in-images), [Tesseract’s manual](https://tesseract-ocr.github.io/tessdoc/), and [the local OCR plan](2026-10-20_ocr_enrichment_plan_v1.md) §§Recommendation and Five-issue pilot.

**ANALYTIC:** The current research does not justify declaring a universal winner. The model papers use different pipeline boundaries, test pages, matching rules, subsets, rendering, and reporting; one model’s page-level output may also be more useful to z-archive than another model’s Markdown-only output. The later same-page evaluation should compare complete extraction pipelines as well as record model identity.

### 4. How should the same-page comparison measure quality?

**HYPOTHESIS:** Freeze the page-image bytes, renderer, image orientation, resolution policy, language settings, prompts/decoding, model and checkpoint, post-processing, and importer version. Make a human-checked reference set stratified across early/middle/late issue designs and small type, multi-column pages, captions, maps, labels, advertising, skew/warping, low contrast, and missing or blank pages. Keep issue and page IDs with every annotation.

Report separate measures for:

- character and word error rate after a declared normalization, both overall and by visual class;
- visible text-block recall and false additions, including omissions in maps, sidebars, captions, advertisements, and page furniture;
- block-role classification, geometry/box overlap, reading-order errors, and page-locator accuracy;
- confidence calibration where the producer supplies a meaningful score, without pooling confidence scales across producers;
- latency and pages/s at concurrency 1 and at the chosen batch size, peak host/GPU memory, retries, crashes, and manual correction time; and
- downstream FTS utility: frozen queries, found page/block citations, false hits, and citation verification rate.

**ANALYTIC:** A single “accuracy” or benchmark composite cannot show whether an engine silently omitted a region, made an unsupported readable-looking addition, or lost the page locator. OCR accuracy, layout recovery, indexing utility, and throughput need separate columns.

### 5. What changed in 2025–2026?

| Change | Evidence and interpretation |
|---|---|
| **REPORTED — page conversion moved toward compact multimodal parsers.** PaddleOCR-VL introduced a 0.9B parser; its v1.5 paper expands tasks and adds a layout model with reading order and text spotting. See [PaddleOCR-VL](https://arxiv.org/html/2510.14528) §§2–4 and [v1.5](https://arxiv.org/html/2601.21957) §§2–4. | **ANALYTIC:** Comparing just a recognizer’s text can miss the broader parser and layout pipeline that generates the imported records. |
| **REPORTED — physical distortion entered document benchmarking.** Real5-OmniDocBench reconstructs scans and adds warped pages, screen photography, illumination variation, and skew. PaddleOCR-VL 1.6 reports 93.19 on Real5 and 96.33 on OmniDocBench v1.6. See [Real5](https://arxiv.org/html/2603.04205) §§2–5 and [PaddleOCR-VL 1.6](https://arxiv.org/html/2606.03264) §5, Tables 2–3. | **ANALYTIC:** This improves stress-test relevance, but it does not replace a reference set from the target magazine collection. |
| **REPORTED — benchmark scoring and versions changed.** OmniDocBench v1.6 introduced Multi-Granularity Adaptive Matching and 296 hard pages; its repository changed its default dataset/code to v1.6, then announced v1.7 and new model results. See [OmniDocBench repository update log](https://github.com/opendatalab/OmniDocBench#updates) and [v1.6 description](https://arxiv.org/html/2606.03264) §5.1. | **ANALYTIC:** v1.5, v1.6 and v1.7 values must remain version-tagged. A leaderboard value can change because the evaluator or test mix changed, not only because the model changed. |
| **REPORTED — visual-token compression and reading order became explicit design targets.** DeepSeek-OCR 2 introduces a visual causal-flow encoder; it reports lower reading-order ED than its first version, while stating its newspaper text result suffers from limited visual tokens and insufficient newspaper training examples. See [DeepSeek-OCR 2](https://arxiv.org/html/2601.20552) §§3–5, Tables 1 and 3. | **ANALYTIC:** Record compression, text fidelity, and ordering separately; a smaller visual-token budget is not itself an archive-quality gain. |
| **REPORTED — OCR training added executable or staged reward signals.** olmOCR 2 reports unit-test rewards/RLVR and a 14.2-point overall olmOCR-Bench improvement over its six-month-earlier release, but attributes gains jointly to an improved base model, inference settings, checkpoint averaging, bug fixes, and other changes. See [olmOCR 2](https://arxiv.org/html/2510.19817) §§3–4 and Table 1. PaddleOCR-VL 1.6 reports progressive continued pretraining, supervised fine-tuning, and RL ablations. See its Table 8. | **ANALYTIC:** The large overall gain cannot be assigned to RL alone; its own ablation shows most v1.6 improvement before the final RL step. |
| **REPORTED — OCR widened into graphics parsing and visual question-answering.** dots.mocr adds image-to-SVG outputs for charts and illustrations; OCRBench v2 covers 31 scenarios and 23 tasks with 10,000 human-verified QA pairs. See [dots.mocr](https://arxiv.org/html/2603.13032) §§3–5 and [OCRBench v2](https://papers.neurips.cc/paper_files/paper/2025/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf) §§1–3. | **ANALYTIC:** These systems serve different downstream uses. A visual-reasoning or SVG benchmark should not be substituted for full-page text completeness and citations. |

### 6. What should not be done?

- **ANALYTIC:** Do not rank PaddleOCR-VL 1.6’s 96.33 on v1.6 directly against DeepSeek-OCR 2’s 91.09 on v1.5, Qianfan-OCR’s 93.12 on v1.5, or Surya’s 83.3 on olmOCR-Bench. Different versions and benchmarks define different test cases and scoring.
- **ANALYTIC:** Do not treat a publisher’s benchmark table as independently reproduced Tensor64 evidence. Label it REPORTED and identify the source’s protocol.
- **ANALYTIC:** Do not infer Nintendo Power performance from “magazine,” “old scan,” or “physical distortion” benchmark slices alone. They are useful strata for choosing test cases, not target-collection ground truth.
- **ANALYTIC:** Do not overwrite a source scan or replace an older OCR pass with a new model result. Keep every pass immutable and link each correction to the pass it changes.
- **ANALYTIC:** Do not compare confidence values across models unless calibration was measured on the same reference set and scale definitions are retained.
- **ANALYTIC:** Do not make embeddings canonical or let them replace FTS until the exact retrieval baseline and page/block citation checks are measured.
- **ANALYTIC:** Do not interpret more extracted words as useful-text gain without page-level review; the current Tesseract sample has no human-checked accuracy result.

## Ranked recommendations

1. **Keep ADR-030 records authoritative; keep catalog, FTS, and vector indexes rebuildable.** This matches z-archive architecture and preserves the source → derivative → OCR pass → correction chain. See [z-archive architecture §5.4](../../../z-archive/ARCHITECTURE.md#54-metadata-root-catalog-annotations-enrichment-and-search) and [record contract](../../../z-archive/docs/contracts/records.md).
2. **Ground image OCR in exact retained page/PDF bytes.** Include stable page indices and parent archive/issue links; keep a derivative OCR text file distinct from OCR of the page scan. This makes model outputs reproducible and comparable.
3. **Complete a rights-reviewed, human-labeled same-page reference slice before selecting a producer.** Stratify content and scan quality, and score omissions, additions, reading order, geometry, accuracy, throughput, and correction effort independently.
4. **Run the first model comparison with PaddleOCR-VL 1.6, DeepSeek-OCR 2, and Surya 2 plus Apple Vision and Tesseract baselines.** Add GLM-OCR only if a fourth model fits the same fixed sample and run budget; defer Qianfan-OCR until its size/latency trade-off is relevant. This is a staged experiment proposal, not a quality verdict.
5. **Use FTS and citation checks as the near-term search baseline.** Preserve available page/block locators; represent missing page maps explicitly. Measure a frozen query set before adding a versioned embedding producer.
6. **Build a narrow adapter from screened JSONL and compiled-root `docmeta` after the OCR record schema settles.** Preserve row IDs, source/shard/row registries, policy versions, exact hashes, and `doc_ordinal` joins; avoid treating tokenized roots as primary source text.

## Open research decisions

These are decision options for the owner; no answer is requested here.

5. **First comparison scope:** A. Original three candidates plus both local baselines (Recommended; keeps one bounded and directly comparable batch). B. Add GLM-OCR in the first batch (tests a new compact candidate with high author-reported v1.5 results, adding runtime and output review). C. Other.
6. **Reference-set size:** A. Start with a small stratified set and expand only after failure analysis (Recommended; supports a repeatable first comparison). B. Transcribe all pages in the five-issue pilot before comparing (more complete but requires much more manual work). C. Other.
7. **Graphics scope:** A. Score text first and separately record map/chart/illustration annotations (Recommended; separates text OCR from graphics reconstruction). B. Include SVG/diagram parsing in the initial quality objective (tests a broader task with more complex ground truth). C. Other.

## Primary-source table

Every entry below is a primary paper, official repository, model card, or vendor manual. Reported model values remain attributable to their own paper/project. A fuller open-source log follows.

| Source | Key evidence and exact locator | Scope limit |
|---|---|---|
| [DeepSeek-OCR 2](https://arxiv.org/html/2601.20552) | **REPORTED:** §5, Table 1 (91.09 / reading-order ED 0.057); Table 3 (magazine/newspaper rows); §5.3 (repetition-rate evaluation). | OmniDocBench v1.5 and author-reported production repetition, not Tensor64 scans. |
| [PaddleOCR-VL 1.6](https://arxiv.org/html/2606.03264) | **REPORTED:** §5.1, Tables 2–3; Table 8 training ablation; §5.1 v1.6 metric and hard-subset description. | Author/leaderboard results; benchmark pages are not Nintendo Power pages. |
| [PaddleOCR-VL 1.5](https://arxiv.org/html/2601.21957) | **REPORTED:** §§2.1–2.2; §4.3 and Appendix D for inference performance; Real5 construction/evaluation. | Different model and evaluator version from v1.6; reported system is a pipeline. |
| [DeepSeek-OCR v1](https://arxiv.org/html/2510.18234) | **REPORTED:** §1 and §4 compression study; reported Fox benchmark performance at increasing visual-token compression. | Compression results are not general scan accuracy or a magazine test. |
| [GLM-OCR](https://arxiv.org/html/2603.10910) | **REPORTED:** §§2.1–2.2 architecture, §3.1/Table 4 results, §6 limitations. | First-party metrics; authors identify two-stage error propagation and low-resolution/distortion limits. |
| [Qianfan-OCR](https://arxiv.org/html/2603.13398) | **REPORTED:** §5/Table 4 and Layout-as-Thought comparison; §7 limitations. | 4B end-to-end system; reasoning variant’s aggregate result is lower in that report. |
| [Surya official repository](https://github.com/datalab-to/surya) | **REPORTED:** README features and speed claim; olmOCR-Bench table; old-scan row. | Author-maintained README and benchmark values; different benchmark protocol. |
| [olmOCR 2](https://arxiv.org/html/2510.19817) | **REPORTED:** §§3–4; Tables 1–3, including old-scan slice and the bundled system/model changes. | Improvement is not attributed to RL alone; no Nintendo Power test. |
| [olmOCR 2 model card](https://huggingface.co/allenai/olmOCR-2-7B-1025) | **REPORTED:** model metadata, usage, benchmark and deployment notes. | Model-card statements; not independent measurements. |
| [Real5-OmniDocBench](https://arxiv.org/html/2603.04205) | **REPORTED:** §§2–5 benchmark construction and physical distortion categories. | Physical reconstruction based on OmniDocBench, not archival magazine-specific ground truth. |
| [OmniDocBench repository](https://github.com/opendatalab/OmniDocBench) | **REPORTED:** README update log (v1.5→v1.6, v1.7, Sept. 2026 entries), evaluation code and version guidance. | Repository state can change; local snapshot is dated 2026-10-21. |
| [OCRBench v2](https://papers.neurips.cc/paper_files/paper/2025/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf) | **REPORTED:** §§1–3, Table 2; 31 scenarios, 23 tasks and 10,000 human-verified QA pairs. | Text-centric multimodal QA benchmark, not only full-document conversion. |
| [OCRBench](https://arxiv.org/html/2305.07895) | **REPORTED:** benchmark design and test categories in §§3–4. | Older benchmark version; broad OCR/VQA categories differ from page-parsing metrics. |
| [Apple Vision text recognition](https://developer.apple.com/documentation/vision/recognizing-text-in-images) | **REPORTED:** `VNRecognizeTextRequest`, accurate/fast paths, recognized-text confidence and normalized boxes; language/revision configuration. | Platform API baseline, not a published comparison on this magazine corpus. |
| [Tesseract user manual](https://tesseract-ocr.github.io/tessdoc/) | **REPORTED:** official engine command/configuration documentation. | Local 1.018 pages/s is from Tensor64’s separate CPU run; it is not an accuracy score. |
| [Qwen3-VL report](https://arxiv.org/html/2511.21631) | **REPORTED:** OCR and document-related training/evaluation discussion. | General vision-language model; no directly comparable target-magazine result. |
| [dots.ocr](https://arxiv.org/html/2512.02498) | **REPORTED:** §§3–5; unified layout parsing and its paper’s evaluation. | Evaluation metrics and normalization are not interchangeable with OmniDocBench or old-scan scores. |
| [dots.mocr](https://arxiv.org/html/2603.13032) | **REPORTED:** §§3–5 and figures on image-to-SVG chart/illustration output. | Graphics reconstruction is a separate task from searchable verbatim OCR. |
| [Docling](https://arxiv.org/html/2408.09869) | **REPORTED:** §§3–6 document parsing pipeline and evaluation. | Pipeline-level evidence; not a same-page Tensor64 comparison. |
| [SmolDocling](https://arxiv.org/html/2503.11576) and [Granite Docling model card](https://huggingface.co/ibm-granite/granite-docling-258M) | **REPORTED:** paper architecture/evaluation and official model-card use instructions. | Compactness alone does not establish accuracy on archival magazine pages. |
| [olmOCR](https://arxiv.org/html/2502.18443) and [official repository](https://github.com/allenai/olmocr) | **REPORTED:** paper method/evaluation and current project inference workflow. | Project system is not the later olmOCR 2 comparison. |
| [PaddleOCR official repository](https://github.com/PaddlePaddle/PaddleOCR) | **REPORTED:** current project workflow and supported OCR/document tasks. | Documentation site could not be retrieved through the available web/CURL routes in this session; the paper and repository remain primary references. |
| [DeepSeek-OCR official repository](https://github.com/deepseek-ai/DeepSeek-OCR) and [DeepSeek-OCR 2 repository](https://github.com/deepseek-ai/DeepSeek-OCR-2) | **REPORTED:** model setup, inference scripts, and repository artifacts. | Repository instructions do not supply same-page accuracy evidence. |

## Primary-source search log

The following 37 distinct primary-source pages/artifacts were opened and inspected beyond search-result abstracts: full paper HTML/PDF bodies, official repository pages/READMEs, official model cards, or vendor documentation. The source snapshots, retrieval date, byte count, version, URL, and SHA-256 are preserved locally in the T64 ML library at [`SOURCES.json`](/Volumes/NVM/t64-ml-research/SOURCES.json), in the entries retrieved 2026-10-21, with files in `/Volumes/NVM/t64-ml-research/library/files/ocr_enrichment_2026_10_21/`.

| # | Primary source opened | Type/version inspected | Opened locator |
|---:|---|---|---|
| 1 | [DeepSeek-OCR 2](https://arxiv.org/html/2601.20552) | Full paper body, arXiv 2601.20552 | §§3–5; Tables 1, 3–4 |
| 2 | [DeepSeek-OCR 2 official repo](https://github.com/deepseek-ai/DeepSeek-OCR-2) | Official README/repository | Model setup, inference, PDF workflow |
| 3 | [PaddleOCR-VL 1.5](https://arxiv.org/html/2601.21957) | Full paper body, arXiv 2601.21957v2 | §§2–4; Appendix D |
| 4 | [PaddleOCR-VL 1.6](https://arxiv.org/html/2606.03264) | Full paper body, arXiv 2606.03264 | §5, Tables 2–3 and 8 |
| 5 | [PaddleOCR official repo](https://github.com/PaddlePaddle/PaddleOCR) | Official repository/README | Quick start, model and pipeline entry points |
| 6 | [Surya official repo](https://github.com/datalab-to/surya) | Official README | Features, olmOCR-Bench, old-scan table, hardware throughput |
| 7 | [olmOCR 2](https://arxiv.org/html/2510.19817) | Full paper body, arXiv 2510.19817 | §§3–4; Tables 1–3 |
| 8 | [olmOCR official repo](https://github.com/allenai/olmocr) | Official repository/README | Inference and project workflow |
| 9 | [DeepSeek-OCR v1](https://arxiv.org/html/2510.18234) | Full paper body, arXiv 2510.18234 | §§3–6; compression results and discussion |
| 10 | [DeepSeek-OCR v1 official repo](https://github.com/deepseek-ai/DeepSeek-OCR) | Official repository/README | Model artifacts and inference entry points |
| 11 | [PaddleOCR-VL 1.0](https://arxiv.org/html/2510.14528) | Full paper body, arXiv 2510.14528 | §§2–5; architecture, training, evaluation |
| 12 | [olmOCR v1](https://arxiv.org/html/2502.18443) | Full paper body, arXiv 2502.18443 | §§2–4; system and evaluation |
| 13 | [olmOCR 2 model card](https://huggingface.co/allenai/olmOCR-2-7B-1025) | Official model card | Model metadata, usage, benchmark/deployment sections |
| 14 | [dots.ocr](https://arxiv.org/html/2512.02498) | Full paper body, arXiv 2512.02498 | §§2–5; architecture and benchmark tables |
| 15 | [dots.ocr official repo](https://github.com/studio-dots-ai/dots.ocr) | Official repository/README | Output, inference, and installation sections |
| 16 | [dots.ocr model card](https://huggingface.co/dots-studio/dots.ocr) | Official model card | Model use and checkpoint metadata |
| 17 | [Qwen3-VL](https://arxiv.org/html/2511.21631) | Full technical-report body, arXiv 2511.21631 | OCR/document data and evaluation sections |
| 18 | [Qwen3-VL official repo](https://github.com/QwenLM/Qwen3-VL) | Official repository/README | Model family, OCR and document capability notes |
| 19 | [Docling technical report](https://arxiv.org/html/2408.09869) | Full paper body, arXiv 2408.09869v5 | §§3–6; architecture/pipeline/evaluation |
| 20 | [OmniDocBench paper](https://arxiv.org/html/2412.07626) | Full paper body, arXiv 2412.07626v2 | Dataset, annotations and evaluator sections |
| 21 | [OmniDocBench official repo](https://github.com/opendatalab/OmniDocBench) | Official README/repository | Update log, version-specific evaluation code and dataset guidance |
| 22 | [OCRBench](https://arxiv.org/html/2305.07895) | Full paper body, arXiv 2305.07895v7 | Benchmark construction and reported results |
| 23 | [OCRBench official repo](https://github.com/Yuliang-Liu/MultimodalOCR) | Official repository/README | OCRBench v1/v2 descriptions and model-evaluation artifacts |
| 24 | [Apple Vision: recognizing text in images](https://developer.apple.com/documentation/vision/recognizing-text-in-images) | Official developer documentation (Markdown content) | `VNRecognizeTextRequest`, result observations, confidence, boxes, language configuration |
| 25 | [Tesseract user manual](https://tesseract-ocr.github.io/tessdoc/) | Official 5.x documentation | Usage, command-line and output-format navigation |
| 26 | [Tesseract official repo](https://github.com/tesseract-ocr/tesseract) | Official repository/README | Engine project and build/use overview |
| 27 | [SmolDocling](https://arxiv.org/html/2503.11576) | Full paper body, arXiv 2503.11576v1 | §§2–5; compact architecture and task results |
| 28 | [Granite-Docling-258M model card](https://huggingface.co/ibm-granite/granite-docling-258M) | Official model card | Model metadata, inference example, output contract |
| 29 | [Docling official repo](https://github.com/docling-project/docling) | Official repository/README | Supported input formats and document-conversion workflow |
| 30 | [Qianfan-OCR](https://arxiv.org/html/2603.13398) | Full paper body, arXiv 2603.13398 | §5, Table 4 and Layout-as-Thought comparison; §7 limitations |
| 31 | [Qianfan-VL official repo](https://github.com/baidubce/Qianfan-VL) | Official repository/README | Model/inference entry points and document tasks |
| 32 | [GLM-OCR](https://arxiv.org/html/2603.10910) | Full paper body, arXiv 2603.10910v2 | §§2, 3.1 and 6 |
| 33 | [GLM-OCR official repo](https://github.com/zai-org/GLM-OCR) | Official repository/README | Usage, supported inference runtimes and SDK workflow |
| 34 | [dots.mocr](https://arxiv.org/html/2603.13032) | Full paper body, arXiv 2603.13032v2 | §§3–5; SVG and chart/illustration figures |
| 35 | [dots.mocr official repo](https://github.com/studio-dots-ai/dots.mocr) | Official repository/README | Models, inference and SVG use cases |
| 36 | [Real5-OmniDocBench](https://arxiv.org/html/2603.04205) | Full paper body, arXiv 2603.04205v2 | §§2–5; physical reconstruction, scenario groups and evaluation |
| 37 | [OCRBench v2](https://papers.neurips.cc/paper_files/paper/2025/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf) | Full NeurIPS 2025 paper PDF | §§1–3 and Tables 1–2; 31 scenarios, 23 tasks, 10,000 QA pairs |

**Search-log access note:** the browser could not render Apple’s JavaScript documentation page body initially; its official Markdown view was opened through the developer documentation link and the canonical article JSON was then fetched with `curl`. The PaddleOCR documentation host URL `https://docs.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html` failed in the browser tool, and the required `curl` fallback failed DNS resolution for `docs.paddleocr.ai`. I therefore used the full PaddleOCR-VL papers and official PaddleOCR repository README as primary sources; no claim in this report depends on the inaccessible docs page.
