# Magazine OCR enrichment plan v1

**Review date:** 2026-10-20
**Scope:** z-archive OCR/document-understanding integration, current open OCR systems, and a bounded Nintendo Power scan pilot.
**Owner direction:** “Scrape anyway, with conservative and randomized settings. Work with z-archive project to improve state of the art OCR enrichment.”

## Recommendation

**HYPOTHESIS:** Run a later, same-pages comparison of DeepSeek-OCR 2, PaddleOCR-VL 1.6, and Surya 2, with Apple Vision and Tesseract as local baselines. DeepSeek-OCR 2 is the strongest magazine-shaped candidate in the sources reviewed: its OmniDocBench v1.5 evaluation includes magazines and reports reading-order results. PaddleOCR-VL 1.6 is the compact, permissively licensed accuracy candidate. Surya 2 is the only reviewed model with published full-page throughput on both an NVIDIA card and Apple Silicon. The different test protocols do not establish a winner for Nintendo Power pages.

**LOCAL PILOT:** Fetching the five planned JP2 derivatives was low-rate and checksum-verified. A CPU-only Tesseract run over 20 stratified pages took 19.65 seconds of OCR time at 1.018 pages/s on four threads. Its 4,357 recognized words exceed the 367 words present in the matched DjVuXML pages, but half the sample pages have no DjVu words and the extra Tesseract output has not been human-checked. This shows OCR coverage opportunity, not useful-text gain or accuracy.

**ANALYTIC:** The five selected issues contain 649 pages. Using their 129.8-page mean across the 156-issue item gives about 20,249 pages; this is an extrapolation, not a verified collection total. Published single-GPU analogues imply roughly 1.1–10.4 raw inference hours over 20,249 pages at 5.35–0.54 pages/s. A middle 2.3–2.9 pages/s case is 1.9–2.4 GPU-hours. No reviewed source reports a comparable page rate on an RTX 4090. Surya 2 reports 0.108 pages/s on an unspecified Apple Silicon system, or about 52 hours at that rate. Cropping, output review, retries, and ingestion are excluded.

Evidence labels in this note: **REPORTED** means a source’s stated result and hardware; **LOCAL AUDIT** means inspected repository or local pilot evidence; **ANALYTIC** means arithmetic from reported or measured inputs; **HYPOTHESIS** means a recommendation to validate.

## z-archive audit

**LOCAL AUDIT:** z-archive main was clean at commit 7827dd6 during this read-only review. No z-archive files were edited. The reviewed code and docs identify no named OCR feature owner. The closest recorded owner lane is catalog enrichment C7 in the catalog research plan; that slice is part of V10. The gaps document still marks discovery/extraction/enrichment as awaiting V10 evidence, and the prior-art matrix says OCR quality is unmeasured.

| Existing piece | What it does | Gap for magazine pages |
|---|---|---|
| Architecture and catalog contract | ADR-030 makes durable metadata-root records canonical; SQLite/FTS is rebuildable. Each enrichment pass carries producer/model/config identity and coexists for comparison/preferred selection. See z-archive ARCHITECTURE.md §5.4 and docs/contracts/catalog.md §4. | Reuse this contract; do not make a PDF-specific OCR table the authority. |
| Rust catalog enrichment | crates/zarchive/src/catalog/enrich.rs is a local-only V10 probe. It uses PDF text before OCR and supports image OCR through a subprocess probe. Legacy results are stored in catalog enrichment rows; enrichment_migrate.rs converts these rows to ADR-030 records. | The current path is per-file and outputs one text field. It does not enumerate ZIP members as magazine pages or preserve layout blocks. Prefer a page-member adapter that writes durable records directly. |
| Apple helper | helpers/zarchive-apple/Sources/ZArchiveAppleCore/OCR.swift exposes Vision output as OCR lines, line confidence, normalized boxes, mean confidence, request revision, duration, and producer config hash. It requests the accurate recognition level and language correction. | No semantic block roles, explicit magazine reading-order score, or measured layout/text accuracy. Coordinate origin should be normalized and documented at the adapter boundary. |
| ADR-030 records | docs/contracts/records.md defines content-bound SHA-256 plus byte length, producer author/version/model/config hash, derived-from links, and immutable compressed JSONL segments. Catalog contract says failed is not empty and local work has no silent cloud fallback. | A page-level record can fit this shape without introducing a second persistence format. |
| Search and screened corpus | z-archive’s N64 pilot keeps source bytes outside Git and records provenance/citations. The screened Nintendo Power JSONL top-level shape is id, meta, n_chars, sig, source_group, text with types string, object, integer, list, string, string respectively (shape only was inspected; OCR text was not read from screened input). | Add a converter from page records to that exact row shape; preserve page/block provenance under meta and use the screened pipeline’s existing signature producer. |
| Research and decisions | GOALS.md prefers enrichment quality, custom words, multiple retained passes, and comparison. PRIOR-ART.md lists Apple Vision, Tesseract, local VLMs, Docling and Unstructured, but calls OCR quality unmeasured. | Update the z-archive prior-art disposition and C7 evidence after the candidate comparison; no OCR-specific maintainer is named in the reviewed files. |

Relevant z-archive locators: ARCHITECTURE.md lines 250–273; docs/contracts/catalog.md lines 137–166; docs/contracts/records.md sections 2–3; crates/zarchive/src/catalog/enrich.rs lines 1–58 and 134 onward; crates/zarchive/src/catalog/enrichment_migrate.rs record_from_row; helpers/zarchive-apple/Sources/ZArchiveAppleCore/OCR.swift lines 17–120; research/CATALOG-RESEARCH-PLAN.md row C7; research/COVERAGE-AND-GAPS.md “Discovery, extraction, enrichment”; research/PRIOR-ART.md lines 51 and 167–171; docs/N64-CORPUS-PILOT-2026-10-08.md.

## Candidate survey and ranking

Scores below are vendor/research-team reported unless identified as local. Parameter count is not a VRAM guarantee. Where sources did not give VRAM, the rough BF16 weight floor is parameters × 2 bytes and excludes visual activations, KV cache, layout models, runtime buffers, and concurrency.

| Pilot rank | Candidate | Size, license, memory evidence | Reported accuracy and throughput | Magazine fit |
|---:|---|---|---|---|
| 1 | DeepSeek-OCR 2 | 3B total MoE decoder, about 0.5B active; Apache-2.0. BF16 weight floor ≈6 GB; no source VRAM minimum. | OmniDocBench v1.5 overall 91.09%; text edit distance 0.048 and reading-order edit distance 0.057. Paper says this benchmark includes magazines. It reports text ED above 0.13 for newspapers, a warning about dense text. Repository says PDF concurrency is on par with the original model but gives no same-hardware page rate. | Strongest source evidence for magazine-like documents and reading order. Test dense sidebars, game maps, and stylized display type directly. |
| 2 | PaddleOCR-VL 1.6 | 0.9B VLM plus layout pipeline; Apache-2.0 for repo and model. VLM BF16 weight floor ≈1.8 GB; no reviewed 4090/Apple VRAM minimum. | 96.33% on OmniDocBench v1.6 and reported SOTA on Real5-OmniDocBench. This is a newer benchmark version and is not directly comparable to the 91.09% v1.5 DeepSeek-OCR 2 result. The official docs point to v1.5 throughput; this review found no common 4090 or Apple page rate. | Compact and broad page parsing, with layout analysis and text/table/chart elements. Best permissively licensed candidate to compare against DeepSeek-OCR 2. |
| 3 | Surya 2 | 0.65B; Apache-2.0 code, but weights use a modified AI Pubs OpenRAIL-M license with narrower commercial terms. BF16 weight floor ≈1.3 GB; no universal VRAM minimum. | 83.3 on olmOCR-Bench; old-scan subscore 41.8 and multicolumn 82.4. At 96 DPI and about 2,400 output tokens/page: 5.35 pages/s on one RTX 5090 (32 GB, concurrency 128) and 0.108 pages/s on Apple Silicon via llama.cpp/Metal (parallelism 8; device model not named). | Includes layout and reading order and has the clearest published Apple/NVIDIA speed comparison. The old-scan score makes its magazine scan result an open question. |
| 4 | dots.ocr | 1.7B; MIT repo/model card plus an additional model license agreement. BF16 weight floor ≈3.4 GB; no official memory minimum found. | OmniDocBench v1.5 reports 0.177 overall edit distance (lower is better) using its documented normalization. No comparable 4090 or Apple rate found. Official output asks for boxes, categories, and human reading order. | Its structured layout output suits sidebars and captions. Its agreement prohibits unauthorized publication digitization, document scanning, or bulk scraping; use on this magazine collection requires the relevant permissions under that agreement. |
| 5 | olmOCR 2 | 7B FP8; Apache-2.0 model card. FP8 weights are roughly 7 GB before runtime memory. Official project says local inference was tested on RTX 4090 and requires at least 12 GB GPU RAM; no 4090 pages/s figure found. | 82.4 on olmOCR-Bench; official breakdown includes 83.7 multicolumn, 47.7 old scans, and 82.3 old math scans. AI2 reports 3,400 output tokens/s on one H100, not pages/s. | Strong natural-order Markdown output for multi-column pages and insets, but it does not supply a native region/block schema suitable for layout indexing without an added parser. |
| 6 | Marker | Apache-2.0 software; balanced/fast modes use a Surya inference server, so weight terms follow the selected model. VRAM depends on that server and concurrency. | On one B200, the current benchmark README reports balanced 76.0 and 2.9 pages/s; fast 66.6 and 7.4 pages/s. These are pipeline results on B200, not single-model 4090 rates. | Good PDF conversion pipeline with selective OCR and reading-order output. Magazine ZIP pages would need an image-to-PDF or direct image path and a check that selective OCR does not omit captions. |
| 7 | Docling + Granite Docling | Apache-2.0 pipeline and 258M Granite Docling model; BF16 weight floor ≈0.52 GB for the VLM. No universal VRAM minimum found. | Docling publishes GPU pipeline throughput for several GPUs and test sets, but no apples-to-apples Nintendo Power or 4090 comparison was identified in this review. Granite’s published model card does not give a directly comparable OCR accuracy score. | Useful modular pipeline and compact model candidate. Compare only if its page parser emits the same block/order schema; do not treat pipeline throughput as model-only throughput. |
| 8 | Qwen3-VL 4B class | 4B; Apache-2.0 model card. BF16 weight floor ≈8 GB; no minimum VRAM or pages/s found for document parsing. | Official repository says OCR supports 32 languages and better blur/tilt/long-document parsing. No directly comparable document benchmark score found for the 4B card reviewed. | General VLM fallback for hard crops or contextual page questions, not the first bulk OCR choice. Require verbatim extraction and validate against hallucinated captions. |
| 9 | GOT-OCR 2.0 | About 0.6B; Apache-2.0 model card, 1.44 GB published model files. | Surya’s published olmOCR-Bench comparison gives 48.3. No directly comparable current 4090/Apple rate found. | Small historical baseline, below the current shortlist on the reported benchmark. |
| Baseline | Tesseract 5.5.3 | Apache-2.0; local CPU, no GPU memory. Uses four CPU threads by default when built with multithreading; hOCR and TSV carry boxes/confidence. | **LOCAL:** 1.018 pages/s for our mixed 20-page sample, four OMP threads. This is throughput only; see pilot caveats below. No comparable benchmark accuracy is established for these issues. | Reproducible low-cost baseline. Page segmentation and layout tuning matter; it does not provide semantic roles for headings, captions, sidebars, or map labels. |
| Commercial baseline | ABBYY FineReader Engine | Proprietary/commercial; model size and GPU requirement not exposed in the cited guide. | Vendor guide’s older test used an Intel i5-4440, four cores, 8 GB RAM, and 300 English documents; sequential one-page-document throughput was 60 pages/minute. This hardware and task are not comparable to our scan workload or current GPU systems. | Include only as a separately licensed quality baseline if an ABBYY evaluation license is available. |

### Accuracy and runtime interpretation

**REPORTED:** The strongest near-common set is olmOCR-Bench: Surya 2 83.3, olmOCR 2 82.4, Marker balanced 76.0, and GOT-OCR 2.0 48.3. These figures are from the projects’ own reports and should be reproduced with one pinned benchmark version before deciding. Surya’s old-scan 41.8 and olmOCR 2’s old-scan 47.7 show why overall scores should not stand in for old colorful magazine scans.

**REPORTED:** OmniDocBench v1.5 reports DeepSeek-OCR 2 at 91.09% and reading-order edit distance 0.057. dots.ocr reports 0.177 overall edit distance on v1.5, lower-is-better; its card describes a normalization that removes page headers and footers. PaddleOCR-VL 1.6 reports 96.33% on v1.6. These numbers are version/protocol-specific and are not one leaderboard.

**REPORTED:** OmniDocBench itself notes pipeline/VLM differences and points out that VLMs can miss dense-page content or hallucinate difficult text. PureDocBench’s audit reported 2,580 errors among 21,353 OmniDocBench evaluator-scored blocks. Real5-OmniDocBench adds physical distortions such as warping, binding, lighting, and skew. None of these benchmarks is Nintendo Power ground truth. A small, manually transcribed in-domain set is required.

**ANALYTIC:** A BF16 parameter-count floor can fit several candidate model weights inside the RTX 4090’s 24 GB GDDR6X memory configuration ([NVIDIA specification](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)), but it cannot guarantee inference fits: vision patches, page crops, KV cache, batch concurrency, and co-resident layout networks add memory. olmOCR is the only reviewed candidate with an explicit “at least 12 GB” project requirement and 4090 testing statement. Benchmark throughput is concurrent pages/s, not single-page latency, where the source says so.

## Five-issue Internet Archive pilot

The chosen sample spans early, middle, and later Nintendo Power page designs: issues 001, 040, 080, 100, and 180. Page counts come from the downloaded JP2 ZIP central directories. SHA-1 below is the Internet Archive metadata checksum and was rechecked locally after download.

| Issue and date | JP2 ZIP bytes | Pages | Existing DjVuTXT bytes / words | IA SHA-1 |
|---|---:|---:|---:|---|
| 001, July–August 1988 | 41,343,582 | 114 | 6,162 / 874 | 8d62272d22d49a27b73fef8d367a50dd12d85503 |
| 040, September 1992 | 47,575,867 | 127 | 10,696 / 1,576 | 35691c5019c6d1b9af44a2c55c6a02ea37049092 |
| 080, January 1996 | 54,580,286 | 144 | 8,160 / 1,343 | 582fc0c1c251d969c447f03815a5001451764cc0 |
| 100, September 1997 | 50,105,992 | 129 | 3,313 / 481 | 124a4e729fda68248b25809fda3409968f9dac83 |
| 180, June 2004 | 96,258,604 | 135 | 90,343 / 13,245 | f98f3f02cba4537fc283f6639ad5bd77c40fd256 |
| **Total** | **289,864,331** | **649** | **118,674 / 17,519** | — |

Exact page-image derivative URLs:

1. https://archive.org/download/NintendoPower1988-2004/Nintendo%20Power%20Issue%20001%20%28July-August%201988%29_jp2.zip
2. https://archive.org/download/NintendoPower1988-2004/Nintendo%20Power%20Issue%20040%20%28September%201992%29_jp2.zip
3. https://archive.org/download/NintendoPower1988-2004/Nintendo%20Power%20Issue%20080%20%28January%201996%29_jp2.zip
4. https://archive.org/download/NintendoPower1988-2004/Nintendo%20Power%20Issue%20100%20%28September%201997%29_jp2.zip
5. https://archive.org/download/NintendoPower1988-2004/Nintendo%20Power%20Issue%20180%20%28June%202004%29_jp2.zip

**LOCAL PILOT:** The 20 pages were selected with a fixed seed (20261020), one random page from each issue quartile, excluding the first and last two pages: #001 pp. 27, 44, 81, 105; #040 pp. 29, 43, 70, 110; #080 pp. 6, 69, 78, 117; #100 pp. 4, 44, 81, 109; #180 pp. 7, 50, 95, 106. Existing page-level DjVuXML was used for numeric comparison. OCR used Tesseract 5.5.3, English, PSM 3, TSV output, CPU only, OMP thread limit 4, macOS utility/low-priority scheduling.

| Metric | Result |
|---|---:|
| OCR elapsed time over 20 pages | 19.65 s |
| OCR throughput | 1.018 pages/s |
| Tesseract words on sample pages | 4,357 |
| Existing DjVuXML words on same pages | 367 |
| Pages with zero DjVuXML words | 10 / 20 |
| Median Tesseract page mean-word confidence | 89.49 / 100 across 18 pages with accepted TSV words |

Do not interpret the 11.9× word-count ratio as text gain. The matched reference is sparse, especially in issues 001–100, and a single full-page OCR pass also returns word-like output from art and background. A case-folded character edit distance against incomplete DjVuXML has a 280% median on the 10 pages with reference text; this is not a valid accuracy score because the two systems do not cover the same content. The next evaluation should manually transcribe a held-out subset and score character error, region recall, box overlap, and reading-order pair accuracy. No raw scan, OCR text, or TSV output is in Git.

### Size and GPU-hour estimate

**LOCAL AUDIT:** Internet Archive metadata lists 156 issue JP2 ZIP files totaling 8,407,591,812 bytes. Other overlapping derivatives include Comic Book RAR (13,318,781,816 bytes), EPUB (8,648,531,658 bytes), and Text PDF (1,467,226,609 bytes). Together with JP2 these formats total 31,842,131,895 bytes (~31.84 GB decimal). Therefore the task’s ~31.7 GB is not the JP2 page-image ZIP total; avoid OCRing all formats as independent scans.

**ANALYTIC:** The selected issue sample averages 129.8 pages/issue. Applied to 156 issues, that estimates 20,249 pages. The rate-derived raw inference time is:

| Published rate analogue | Arithmetic over 20,249 pages | Qualification |
|---|---:|---|
| Surya 2, RTX 5090, 5.35 pages/s | 1.05 GPU-hours | 96 DPI, concurrent inference; not an RTX 4090 measurement. |
| Marker balanced, B200, 2.9 pages/s | 1.94 GPU-hours | End-to-end PDF pipeline on B200. |
| DeepSeek-OCR original, A100 claim, 200,000 pages/day ≈2.31 pages/s | 2.43 GPU-hours | Paper’s claim is token/page-workload dependent; not an OCR 2 rate. |
| MinerU pipeline, B200, 0.54 pages/s | 10.42 GPU-hours | Slow pipeline comparator, not a projected model rate. |
| Surya 2, Apple Silicon, 0.108 pages/s | ~52.1 elapsed hours | Published device model is unspecified; not a measured Mac Pro rate. |

These are rate analogues, not a commitment or estimate for the shared 4090. Actual page count, DPI, image cropping, concurrency, and quality-driven retries can change the total materially. Wait for the WRX80 Lead’s GPU window before any GPU work.

### Private artifacts

Scans, the five XML references, 20 extracted sample pages, TSV outputs, and numeric metrics are under:

/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/ocr_enrichment_pilot_20261020_v1/

The sample manifest records the deterministic page list. metrics.json contains per-page counts, confidence, elapsed time, and edit-distance diagnostics; quality_summary.json gives corrected standard medians and notes that the reference is incomplete. TSV files contain OCR text and remain private. The pre-existing IA corpus and screened JSONL were read only.

## Proposed z-archive patch / PR

**Title:** Add a page-image OCR producer that retains ordered layout blocks as ADR-030 enrichment records.

**Proposed scope:**

1. Add a read-only page source adapter for page-image ZIP members. It streams each member, hashes the exact page bytes, and retains the parent ZIP content ID, Internet Archive identifier, issue, member name, and ordinal as provenance. Do not duplicate or move the source corpus bytes.
2. Keep the existing producer boundary and local-only default. Add model producers as subprocess/service adapters with explicit checkpoint, runtime, prompt, resize/crop, DPI, language, and configuration hash. Record failure separately from empty output. Never add silent cloud fallback.
3. Persist one page-level content-bound ADR-030 record per producer pass. Use the SHA-256 and byte length of the exact page image as the content subject; link the parent archive content ID and member identity in derived-from/source fields. Retain each model pass for comparison and preferred-view selection.
4. Preserve block geometry in fields and flatten block text in reading order into the searchable record body. Suggested block fields: stable block ID; integer reading_order; role (headline, body, caption, sidebar, map_label, table, or unknown); text; raw confidence plus scale; bbox in normalized top-left coordinates; optional parent/line ID and language. Record page width, height, rotation, source DPI, and transform/crop provenance. Preserve original engine boxes and coordinate conversion metadata.
5. Add a screened JSONL export adapter with its existing top-level names and types: id:string, meta:object, n_chars:integer, sig:list, source_group:string, text:string. Use a stable page/producer ID, page text ordered by reading_order, block details and citations in meta, and the screened pipeline’s established sig generation. Keep OCR-derived text out of Git.
6. Add tests only with the implementation PR: a fixture with two columns, a sidebar/caption, unknown order, duplicate model passes, changed page bytes, failed-vs-empty producer, box normalization, and exact JSONL shape. Pin generated outputs to synthetic fixture text.

**Acceptance evidence:** same frozen page sample for every producer; manually checked page/block ground truth; character error and coverage, block-role recall, bounding-box IoU, reading-order pair accuracy, blank-page false positives, peak VRAM, and sustained pages/s. Separate vendor-reported from locally reproduced scores. Store only metrics and provenance in the report; keep copyrighted scans and OCR text in the private corpus.

This is a proposal only. z-archive files remain unchanged by this task.

## Primary sources opened

I opened more than 25 primary source pages (papers, official model cards, repositories, benchmarks, and vendor docs). Listed sources include the pages used in the comparisons above.

1. [olmOCR paper](https://arxiv.org/abs/2502.18443)
2. [olmOCR 2 paper](https://arxiv.org/abs/2510.19817)
3. [AI2 olmOCR 2 blog and benchmark results](https://allenai.org/blog/olmocr-2)
4. [olmOCR official repository and runtime requirements](https://github.com/allenai/olmocr)
5. [olmOCR-Bench source and test categories](https://github.com/allenai/olmocr/tree/main/olmocr/bench)
6. [DeepSeek-OCR paper](https://arxiv.org/abs/2510.18234)
7. [DeepSeek-OCR official repository](https://github.com/deepseek-ai/DeepSeek-OCR)
8. [DeepSeek-OCR model card](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
9. [DeepSeek-OCR 2 paper](https://arxiv.org/abs/2601.20552)
10. [DeepSeek-OCR 2 official repository](https://github.com/deepseek-ai/DeepSeek-OCR-2)
11. [DeepSeek-OCR 2 model card](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)
12. [dots.ocr paper](https://arxiv.org/abs/2512.02498)
13. [dots.ocr official repository](https://github.com/studio-dots-ai/dots.ocr)
14. [dots.ocr model card and benchmark tables](https://huggingface.co/dots-studio/dots.ocr)
15. [dots.ocr model license agreement](https://github.com/studio-dots-ai/dots.ocr/blob/master/dots.ocr%20LICENSE%20AGREEMENT)
16. [dots.mocr official repository](https://github.com/studio-dots-ai/dots.mocr)
17. [dots.mocr model license agreement](https://github.com/studio-dots-ai/dots.mocr/blob/main/dots.mocr%20LICENSE%20AGREEMENT)
18. [PaddleOCR official repository](https://github.com/PaddlePaddle/PaddleOCR)
19. [PaddleOCR-VL 1.6 official docs](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.6.md)
20. [PaddleOCR-VL 1.6 model card](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)
21. [Surya 2 official repository, scores, license and throughput](https://github.com/datalab-to/surya)
22. [Marker official README and benchmark results](https://github.com/datalab-to/marker/blob/master/README.md)
23. [Marker benchmark reproduction guide](https://github.com/datalab-to/marker/blob/master/benchmarks/README.md)
24. [Marker package license declaration](https://github.com/datalab-to/marker/blob/master/pyproject.toml)
25. [Docling GPU performance documentation](https://github.com/docling-project/docling/blob/main/docs/usage/gpu.md)
26. [Docling model catalog](https://github.com/docling-project/docling/blob/main/docs/usage/model_catalog.md)
27. [IBM Granite Docling model documentation](https://github.com/ibm-granite/docs/blob/main/granite/docs/models/docling.mdx)
28. [Granite Docling 258M model card](https://huggingface.co/ibm-granite/granite-docling-258M)
29. [Qwen3-VL official repository](https://github.com/QwenLM/Qwen3-VL)
30. [Qwen3-VL 4B model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
31. [GOT-OCR 2 official repository](https://github.com/Ucas-HaoranWei/GOT-OCR2.0)
32. [GOT-OCR 2 model card, size and license](https://huggingface.co/stepfun-ai/GOT-OCR2_0)
33. [Tesseract command and output-format manual](https://github.com/tesseract-ocr/tesseract/blob/main/doc/tesseract.1.asc)
34. [Tesseract page segmentation and quality guide](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
35. [ABBYY FineReader Engine performance guide](https://static1.abbyy.com/abbyycommedia/20728/abbyy-finereader-engine-performance-guide-en.pdf)
36. [OmniDocBench paper](https://arxiv.org/abs/2412.07626)
37. [PureDocBench paper](https://arxiv.org/abs/2605.07492)
38. [Real5-OmniDocBench paper](https://arxiv.org/abs/2603.04205)
39. [Internet Archive Item Metadata API documentation](https://doc-tools.readthedocs.io/en/ia-test-gsod/md-read.html)
40. [NVIDIA GeForce RTX 4090 memory specification](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)
