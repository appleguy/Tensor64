# Tensor64 / Ultra: private retro-magazine OCR and z-archive integration

Date: 2026-10-11. Owner cutoff: 2002-09-30. Workstream: Retro Magazine OCR and Enrichment.
Current bounded checkpoint: \`20261011T1644Z_audit3\`.
This report is metadata-only. No copyrighted magazine content is included in Git.

## Source and integrity checkpoint

Original directory (READ ONLY):
\`/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011/raw\`

Private run report:
\`/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011/derived_ocr/runs/20261011T1644Z_audit3/\`

The bounded ledger snapshot contained 74 acquisition rows and 160 selected source-manifest rows.
There were 69 unique successfully acquired sources in that snapshot. Every one matched
its final file byte count, signature and exact acquisition SHA-256: **69/69 verified**,
**1,950,203,507 source bytes**. No exact whole-scan duplicates. Four failed
acquisition attempts exist in the ledger but are not validated originals.
The 69 sources produced **8,541 stable physical-page ordinals** (not independently
verified printed magazine pagination): 66 PDF files, 2 CBZ, 1 CBR.
Title coverage: Nintendo Power 65; CGW 1; EGM 1; GamePro 1; Tips & Tricks 1.

The first inventory attempt counted 8,542 pages because a retromags branding
image within GamePro CBR was treated as a magazine page. The page-member filter
was corrected; the re-audit is authoritative at **8,541**, with original runs
preserved. ZIP/CBR page extraction is by natural filename order, not lexical
ordering. Exact printed-page numbers, missing interior leaves, doubled spreads
and visually duplicated pages are **not yet human-verified**. Page IDs bind
publication + issue, full source SHA-256 prefix, and 1-based file-page ordinal;
collision resolution uses full SHA-256 in every record.

Private immutable audit outputs:
- \`issues.jsonl\`: full source hash, byte length, original issue date and URL,
  image/archive type, read-only rights status and format metadata.
- \`pages.jsonl\`: page IDs and ordinals, reserved printed-page fields.
- \`audit.json\`: aggregate counts, failures and incomplete checks.
- \`resolution_sample_v2.jsonl\`: one-page cover raster survey per scan, not
  a substitute for full-page DPI assessment. The first resolution survey
  reported 57 medium / 9 high / 3 low **sampled cover** resolution candidates,
  with zero probe failures. Those are arbitrary *pixel-count bands*, NOT
  OCR accuracy, issue quality, certified DPI or cover validity.


Run IDs are stable opaque labels, not authoritative UTC timestamps; the UTC ISO timestamps embedded within audit and record files are authoritative.

## CPU-first OCR pilot

Private OCR documents are written ONLY to:
\`derived_ocr/<complete_original_sha256>/ocr/p0001-<engine>.json\`.

Ten issues across five represented publications were processed with
Tesseract 5.5.3, PSM 3, English, 1800px cover render, single CPU process.
All ten cover-page artifacts were written, including an explicit zero-word
output for one graphics-heavy Nintendo Power cover. Word boxes, confidence,
line/paragraph/block IDs, input geometry, engine configuration, original
source hash, native PDF text (when present), and exact page ID are retained.
Native PDF text is a *competing extraction*, not truth.

RapidOCR-ONNXRuntime was then compared on four of those same covers, also
CPU-first. Recorded wall durations were 3.768s, 1.679s, 1.870s and 1.031s
per image (startup/extraction included); region counts 20, 37, 58 and 27.
Compared to Tesseract, RapidOCR generated more characters for each sampled
page, but **more characters does not mean fewer recognition errors**.
Confidence scores of the two engines are on different scales and must not
be compared directly. True CER, WER, game-title correctness and cheat-code
accuracy remain **unmeasured** until human-verified transcriptions exist.
The current pages are primarily covers, not a validated multi-column,
review, advertisement or small-print-cheats benchmark.

Recorded initial failures and actual fixes:
1. Tesseract via absolute filesystem paths fails in the installed macOS
   Leptonica build. A relative path from a private temporary directory works.
2. A CBR archive branding entry beginning \`-x-x-\` was sorted before its
   actual magazine page; this is now excluded from page enumeration.
3. Tesseract prints its version to stdout on this host; a stderr-only
   lookup caused an IndexError. The tested pilot pins 5.5.3. All failed
   original pilot logs are retained as evidence; later successful run uses
   new report namespace without overwriting them.

## z-archive attachment

Use z-archive as the **authoritative durable provenance/metadata record
system and rebuildable search/catalog backbone**, never as a way to silently
move raw scans or enqueue tape jobs.

The verified z-archive CLI and ADR-030 record writer were invoked ONLY on
this private OCR namespace:
- \`zarchive-record create\` wrote a versioned, named immutable audit record
  to \`zarchive_ocr/metadata/records/tensor64_retro_ocr/\`.
- \`zarchive catalog scan --directory derived_ocr --db zarchive_ocr/catalog.sqlite\`
  produced a complete initial derivative-only scan of 25 files, zero
  scan errors or file changes. Rebuild the catalog whenever additional
  derivatives are created; SQLite is a projection, not archival authority.
- A follow-up post-benchmark `zarchive catalog scan` was complete on 34 derivative files, with 0 errors, 0 changed files; `zarchive catalog check` returned `ok`. An additional durable, metadata-only pilot record was created.
- The original scans remain at their original paths. No ZAS/tape/LTFS,
  z-sys, writer, archive GC, mount or ejection commands were executed.
- The z-archive checkout has unrelated dirty Rust changes and is behind
  remote main; no mutation, reset, stash, merge or commit was made there.
- A later content-bound ADR-030 record must refer to SHA-256+byte-length
  of the **preserved source** and derived output (separately). Currently
  the run-level named audit record is canonical; the page/region index is
  an independently regenerable private derivative.

## Review and knowledge boundaries

The private \`ground_truth_review_queue.jsonl\` contains ten review tasks
with blanks for human reference text, layout order, cheat-code exactness,
CER, WER and PII. It is **not** a manually reviewed reference set.
The \`entity_proposals_v2.jsonl\` records regex candidate tags with
source/issue/page/word-region bounding boxes; it is **not** a verified
historical knowledge graph. An entity tag could correspond to an ad,
rumor, opinion, fictional claim or false OCR. These categories must be
adjudicated before factual retrieval rankings.

Any reader letters/addresses, phone numbers, contest entries or other
personal details require redaction in outward-facing metadata. Private
OCR text must never be committed, published, sent to a hosted LLM,
or admitted to training by default. Copyright access does not imply
training, derivative redistribution or model-weight rights. The Ultra
female persona bible is a separate synthetic-dialogue authority;
magazine language is historical evidence, not character transcripts.
No magazine page automatically becomes an evaluation benchmark gold answer.

## Muse Glimmer 30B decision

The Mac Pro has an existing local 55 GiB Muse Glimmer 30B checkpoint
(\`models--meta-models--Muse-Glimmer-30B\` under the private NVM model cache).
The z-archive codebase already documents an independently successful
Muse Glimmer multimodal image-enrichment harness and provenance pattern.
**Use Muse Glimmer for the next visual-document adjudication increment**:
image regions / exact wording / typography / ad-editorial split and
historically bounded assertions, compared against Tesseract and RapidOCR.

Do NOT launch that full MPS model while the current Tensor64 MPS training
run is active, or compete with active inference. The ordinary Anaconda
transformers 4.50.3 environment lacks guaranteed Muse support; resolve
the known-working runtime, checkpoint revision, inference prompt digest,
resource budget and isolated deployment first. A text-only quantization
without the perception encoder cannot satisfy magazine visual extraction.

Model-generated corrections must be *separate proposed variants*, never
silent replacements for exact OCR, especially codes, dates or controller
notations. Preserve geometry and disagreement per region.

## Eight-increment work plan and honest checkpoint

1. **I01, completed:** ledger snapshot, complete-file SHA verification,
   format signatures, source provenance and rights checks.
2. **I02, bounded completed:** stable issue/page manifest, CBR natural order,
   sampled scan resolution and quality bands. Pending: full-page duplicate,
   foldout, cover, printed pagination and DPI verification.
3. **I03, bounded completed:** ten Tesseract issue-cover extractions plus
   four RapidOCR CPU comparisons, exact source/engine trace. Pending:
   actual difficult-page benchmarking and independently measured CER.
4. **I04, scaffold completed:** ten independent human-review assignments
   and explicit withheld reference fields. Pending: manual transcriptions
   and adjudication; none claimed to exist.
5. **I05, bounded completed:** page/region entity candidates, private
   z-archive ADR-030 run audit and independent derivative-only catalog.
   Pending: verified game reviews, relations, rumor/advertorial splits.
6. **I06, NEXT:** build and smoke-test isolated Muse Glimmer multimodal
   magazine harness, with a dry-run, exact checkpoint/prompt digests,
   and a canary packet of 8–12 difficult pages only when resources
   cannot interfere with MPS training/inference.
7. **I07:** create 60+ stratified human-reviewed regions/pages, including
   multi-column reviews, screenshots, small cheats, ads, odd fonts and
   Sega/Nintendo rival claims. Compute CER/WER, layout/column ordering
   accuracy, controller-code exactness, publication/scanner
   breakdown, and resolution improvement evidence.
8. **I08:** expand verified issue/page/region private retrieval and
   Sega Saturn/Dreamcast + PlayStation publication coverage. Implement
   provenance-aware ranked retrieval and independent historical
   fact verification for Ultra's 2002 worldview. A rights-approved
   training export is a separately gated future task, never default.

## Test and continuation commands

\`\`\`sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
./scripts/check_upstream_main_only.sh
/opt/anaconda3/bin/python3 -B -m unittest discover -s training_material -p test_retro_ocr_pipeline.py -v
\`\`\`

For test fixtures, use temporary PDFs or ZIPs; tests must not access the
private source corpus, tape, N64 or external services. The current
continuation cursor lives in the private run directory as
\`CONTINUATION_CURSOR.json\` and the next work package is I06.
