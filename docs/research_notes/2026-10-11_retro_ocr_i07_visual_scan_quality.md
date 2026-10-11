# Retro magazine I07: visual audit and sample quality

Date: 2026-10-11. Historical cutoff: September 30, 2002.
Rights: not cleared for model training. Originals and tape untouched.

The latest two independently verified acquisition snapshots contain 73
complete issues and 8,994 physical page ordinals. I06 yielded 20 matched
OCR page pairs, with zero independent human ground-truth references.

I07 visually inspected 11 private page previews and saved assistant
classifications in the private corpus. These are *assistant* visual labels,
not human-reviewed OCR text, factual gold, or evidence of training rights.

Important examples:
- EGM #39 scanned page 47: Hook publisher advertisement using review quotes.
- Nintendo Power #115 scanned page 83: Fox Sports College Hoops advertisement.
- Official Dreamcast Magazine US #7 scan page 30: Half-Life marketing,
  projecting a fall 2000 Dreamcast release, not a shipping fact.
- Official Dreamcast Magazine US #1 scan page 30: Project Ares preview,
  printed folio 26. Its future identity is Skies of Arcadia.
- Sega Saturn Magazine #2 scan page 71: Virtua Cop review, overall 96%.
- Sega Saturn Magazine #19 scan page 72: Torico review, not Torino.
- Nintendo Power #1 scanned page 27: stylized Zelda Second Quest guide.

The visual checks revealed that PDF physical page ordinals and printed folios
are not interchangeable. A source's advertisement and quoted external reviews
are not the magazine's own independent editorial opinions.

## Independent historical triangulation

Period material is retained with its original claims and chronology.
A translated Dreamcast Magazine interview dated 1999-09-10 states that
Project Ares was renamed Eternal Arcadia:
https://shmuplations.com/skiesofarcadia/
A contemporary GameSpot preview (2000-10-06) identifies the earlier
Project Ares and the later Skies of Arcadia:
https://www.gamespot.com/articles/skies-of-arcadia-preview/1100-2540019/
A later Dreamcast development interview confirms the canceled Half-Life
port, despite earlier advertisements:
https://www.sega-dreamcast-info.com/en/unreleased-half-life-dreamcast-early-prototype-history

The Out-of-Print Archive index for Saturn Magazine 19 spells the
folio-72 review Torino. Direct page image reads Torico:
https://outofprintarchive.com/catalogue/officialsegasaturnmagazine/OSSM19.html
Third-party indexes can be OCR-derived and must not override image text.

## I10 reproducible sampled survey

Added training_material/retro_ocr_scan_quality.py. It operates only on
completed SHA-256-verified scans, and samples beginning, middle and end
pages per issue. For each sampled page it records exact source hash,
pixel dimensions, monochrome entropy/variance, gradient detail and dHash.
Near matches are flagged for review, never automatically declared duplicates.

Private run: derived_ocr/runs/20261011_i07_quality_3x73/
This is a sampled physical-image inspection, not a full 8,994-page
completeness or accurate printed-page folio verification.

## Completed I10 survey results

The full 73-source sampled run finished successfully, taking 499.3 s.
Source hashes reverified: 73/73. Sampled image renders: 219/219;
zero rendering/source failures. This is a sample of 3 pages per issue.
No within-issue dHash near-duplicate pairs were identified in the sample.

One low-contrast image candidate: Nintendo Power issue 56, page 1.
Fifty-five images had low grayscale entropy. All 55 were final-page
Nintendo Power PDF pages, forming only three near-identical dHash groups
(44 + 9 + 2 pages). The candidate groups' reference images were
independently viewed for issue 8, issue 9 and issue 12: all show the
same RetroMags preservation credit/colophon page, not original editorial.

### Provenance classification and reversible exclusion

New `training_material/retro_ocr_archive_filter.py` detects these
probable external digitizer-added colophon pages with the verified
last-page constraint, entropy threshold and reference image dHash.
55 page IDs are recorded under
`derived_ocr/runs/20261011_i07_archive_filter01/`.
These 55 are excluded from **period-knowledge admission**, not
deleted from original files or the archivist-provenance catalog.
Independent human confirmation of all 55 is still pending.

## I08 continuation: all four scanner-credit page templates

The original 55-page low-detail filter missed ten final-page archive credits.
Direct page inspection confirmed three additional credit templates:
Nintendo Power #1 final page shows a later digitizer's credit illustration;
#115 has a blue RetroMags layout; #128 has another blue RetroMags layout.
The earlier black RetroMags group is independently visible in #8, #9 and #12.

Extended detector version 2 now flags **65/65** Nintendo Power
final-page scan ordinals:
- black RetroMags credit: 55;
- early scanner/artist credit: 7;
- blue RetroMags collage: 1;
- alternative blue RetroMags text: 2.

New private audit:
derived_ocr/runs/20261011_i08_archive_filter_v2/
No scan is deleted and unreviewed per-issue exclusion flags are reversible.

A separate create-only temporal-admission manifest covers all **8,994**
previously indexed physical page ordinals in
derived_ocr/runs/20261011_i08_temporal_admission/.
Exactly 65 are flagged as probable non-original archive-credit pages;
the other 8,929 remain unreviewed. Exactly zero pages are automatically
authorized for factual period retrieval or model training.

Muse Glimmer path construction was corrected in the same continuation,
and a resident GLM/DeepSeek/Colibri workload detection guard added.
A live model-loading attempt refused *before weights were imported*.
No existing inference service or the active acquisition jobs was stopped.
