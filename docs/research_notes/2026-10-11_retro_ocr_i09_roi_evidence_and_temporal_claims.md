# Tensor64 Retro Magazine OCR I09: region evidence and historical claims

Date: 2026-10-11. Historical cutoff: 2002-09-30.

## Completed execution

The I06 original-source audit remains canonical: 73 complete
SHA-256-verified issues, 8,994 file-page ordinals, and two independent
acquisition-ledger snapshots. The original scans, ongoing acquisitions,
live inference, training, tape and physical N64 were untouched.

Twelve blinded, private reviewer regions are available under
derived_ocr/runs/20261011_i09_independent_roi01/roi_review.html.
They span nine individually rehashed original issue files totaling
1,190,846,059 bytes. Content types include Zelda lettering,
N64 boss tactics, publisher advertisements and cited review blurbs,
Dragon Warrior IV fact-file, Project Ares, Hydro Thunder, Half-Life
Dreamcast advertising, The Horde, Virtua Cop and Torico.

Every region binds full original source SHA-256, file-page ordinal,
normalized crop bounds, image geometry, normalized page raster SHA-256
and exact crop PNG SHA-256. All 12 re-rendered full-page rasters match
the two engines' earlier matched-raster inputs byte-for-byte.
The two OCR suggestions are hidden in the local HTML until after
independent picture-based transcription to limit reviewer anchoring.
Copyright-restricted images and text remain private, never Git.

The companion evaluator, training_material/retro_ocr_roi_eval.py,
refuses empty or model-only human references, changed crop bytes,
mismatched SHA/source/page/raster geometry, invalid reviewer evidence,
unreviewed personal information and accidental rights escalation.
Positive scorer tests are synthetic only: NO actual human-gold
transcription and NO empirical OCR accuracy estimate yet.

The private folio-alignment run 20261011_i09_folio_alignment01
links seven assistant-visually-observed printed page numbers to
five issues. Two have at least two consistent page-offset anchors.
No issue-wide offset has been silently applied and no human folio
gold is claimed. For Dreamcast Magazine US #1, source ordinals
30 and 89 correspond visibly to printed pages 26 and 85.

## Actual z-archive provenance writes

Nine complete-source SHA-256 rehashes were followed by NINE
durable zarchive-record CLI source metadata records, whose NAMED
record-subject key is the full source SHA-256. Original URLs, cover
dates, issue identity, byte lengths, scan page counts, source format,
rights and credit-page candidates are retained privately in
derived_ocr/runs/20261011_i09_zarchive_roi_sources/.

The existing CLI's named SHA subject is not native ADR-030 content
binding. This limitation is explicit. No z-archive Rust product code
or production tape operations changed.

An overly broad metadata field in the first nine records incorrectly
suggested that every source contains a scanner credit page. For the
six non-Nintendo sources this status is unknown, not true or false.
The writer was corrected and SIX append-only clarification records
with original record IDs were emitted under
derived_ocr/runs/20261011_i09_zarchive_source_clarifications/.
Original immutable records were preserved. Consumers must honor
these corrections.

## Seven typed historical claim leads

Metadata-only original paraphrases are stored in
derived_ocr/runs/20261011_i09_temporal_claims01/.
They resolve source SHA, physical page ordinal, review region,
kind (advertisement/editorial/rumor/release outcome) and publication
time. Human review and model-training admission remain blocked.

Notable contrast: a 2000 Half-Life Dreamcast advertisement projected
release but contemporary 2001 reporting established cancellation.
A 1999 Project Ares preview precedes its Skies of Arcadia identity.
Saturn's Virtua Cop 96% is a reviewer opinion, not an objective fact.
The visual Torico title conflicts with a later Torino index entry.

Period and cross-check references, not OCR ground truth:
https://www.gamespot.com/articles/skies-of-arcadia-preview/1100-2540019/
https://www.shacknews.com/article/14531/half-life-dreamcast-cancelled
https://www.gamespot.com/articles/half-life-for-the-dreamcast-officially-cancelled/1100-2776155/
https://shmuplations.com/skiesofarcadia/
https://outofprintarchive.com/catalogue/officialsegasaturnmagazine/OSSM19.html

A later translated interview is not equivalent to a 1999 publication
date for the translation. Period claims and eventual outcomes must
remain separated until as-of and source provenance are established.

## Next eight bounded increments (I10-I17)

I10. Obtain independent human-reviewed transcriptions for the frozen
12-ROI packet, including exact punctuation, controller glyphs,
author/time, and personal-data check. Do not promote assistant
visual annotations to human gold.

I11. Compute defensible region CER/WER and exact cheat-code accuracy,
report per publication, year, scan variant, DPI, page type and engine.
Introduce a second human review of disputed regions.

I12. Extend physical-ordinal / printed-folio audit across all 20
interior-packet pages. Propose constant offsets only when multiple
issue anchors agree, and never silently apply unverified offsets.

I13. Detect non-original scanner credits and inserts beyond last pages
and across Sega PDF/CBZ/CBR variants. Preserve archive pages as
provenance but exclude from period-worldview content.

I14. Run pinned Muse Glimmer 30B only once active MPS training and
GLM/DeepSeek/Colibri inference are fully idle. Model proposals
must remain separately labeled from human adjudication.

I15. Improve z-archive true content-bound source subject support
only in an isolated clean worktree if necessary; otherwise use
corrected named-SHA records. No production tape operations.

I16. Build compact, source-verified, independently written
2002-worldview notes with explicit dated claim types:
rumor, ad, editorial opinion, verified release outcome.
Do not export copyrighted scans or unlicensed OCR for training.

I17. Evaluate Ultra on adversarial historical timeline cases:
rumored Phantasy Star sequels, Project Ares, Dreamcast Half-Life,
publisher ad review quotes and Nintendo/Sega rivalry. Record
regressions against model persona and fact-retrieval baselines.

If owner replies Next, begin I10 and I12 (printed folios),
while retaining the GPU resource guard and maintaining clean main.
