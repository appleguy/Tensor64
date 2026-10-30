# SCO-309: Ultra educational source-review and scoped native 16K handoff

Date: 2026-10-30. Evidence class: HOST / assistant primary-source review / scoped pilot. This does NOT confer production training or final validation clearance.

## Work finished

Read original SCO-309 owner comments and preserved current task ownership, blocker, source roles and all original source/response bytes. Reviewed 16 historical Qwen v5 candidates by unchanged canonical SHA seals: 10 factual QA labels source-supported against Nintendo, NASA, NOAA; six held in separate persona (2), story (2) and near-duplicate dialogue (2) lanes. None promoted into a new distinct-family dataset.

Reviewed eight pending USGS examples: 2 earthquake TRAIN examples assistant source-supported but redundant with the earthquake train family; 2 water TRAIN examples held pending source-specific PDF/duplicate review; 2 volcano INNER_DEV examples held because the broad geology category overlaps earthquake TRAIN; 2 groundwater INNER_DEV examples held because hydrology overlaps TRAIN water/salinity. Original roles remain unchanged.

Authored 70 original source-backed educational QAs from seven distinct official USGS/NOAA/NASA source captures (21 factual anchor strings verified against locally preserved SHA-256-pinned pages). All answers are original assistant-written concise paraphrases, not copied publisher text, and all have original official source URL, exact source-family, fact-cluster, role and provenance. Ten QAs per source.

Scoped TRAIN is 30 QAs: USGS earthquakes, NOAA water cycle and NOAA ocean salinity. Scoped INNER_DEV is 40 QAs: NASA meteoroids, planets, Sun and stars. These are *scoped* development examples and NOT untouched final confirmation.

A macro family is never split within these seven groups: TRAIN has earth_geoscience and earth_water; INNER_DEV has space_astronomy. A known previous NASA Moon TRAIN fact group belongs to the broad space_astronomy category, so global semantic novelty of INNER_DEV is NOT established. Volcano/groundwater pending INNER_DEV are held out rather than silently recategorized.

## Native 16K output

Actual 16K student tokenizer SHA-256:
b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98

Role | Records | Total tokens | Assistant/EOS targets | Prompt masks | Max record length
TRAIN | 30 | 1026 | 467 | 559 | 43
INNER_DEV | 40 | 1327 | 518 | 809 | 52

Each output has little-endian uint16 token IDs, uint8 assistant-only masks, source-bound contiguous document spans, the exact pinned tokenizer, EOS ID 0, PAD ID 1, and an immutable manifest. The two filenames follow the existing DocumentMaskedSamplerV2 train_ultra/val_ultra stem; VAL here means INNER_DEV, not a final locked selection/confirmation set.

Windows WRX80 isolated native-Python consumer: both splits loaded through the actual DocumentMaskedSamplerV2, with 50 batches of 8 x 32 per split; TRAIN sampled 4,837 assistant positions including 374 EOS positions and INNER_DEV 4,231 including 369 EOS positions. All seven Windows-copied file hashes matched the Mac originals. This establishes structural sampler usability, not model quality or clearance for production training.

## Receipt-pinned overlap audit

Read *only* selection and confirmation normalized receipt files. Each of 499 selection and 2,499 confirmation items was rehashed before a narrow new-message comparison. No lockbox content read or exported. New candidate count: 140 user/assistant messages. In-panel source-family, macro-family and six-gram cross-split collisions: zero.

First audit erroneously reported 39 exact matches where one-word model answers were merely present inside a legacy text. Preserved original v1 receipt. Corrected v2 requires four or more words for non-whole-document substring containment; now zero exact, configured 4-gram or 6-gram overlap flags. Five regression tests guard this bug.

This is not semantic/global decontamination. Original unresolved 178 TRAIN and 4 validation locked-eval hits, 297 TRAIN and 2 selection lexical exclusions, and incomplete full all-turn SFT scan remain open. The new dev astronomy category also overlaps older TRAIN Moon at a broad semantic level.

## Private immutable artifacts

Canonical private root:
/Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030/

New source panel:
ASSISTANT_REVIEWED_PANEL_v1/{sources.jsonl,train.jsonl,inner_dev.jsonl,REVIEWED_SOURCE_PANEL.json}
Manifest SHA256: 556b6aaf84f50660c33e2b726c70f05bfa7da4918fb8f2deee551a33118fc315

Scoped native binary:
SCOPED_NATIVE_HANDOFF_v1/{train_ultra,val_ultra}.bin
SCOPED_NATIVE_HANDOFF_v1/{train_ultra,val_ultra}.assistant_mask.bin
SCOPED_NATIVE_HANDOFF_v1/{train_ultra,val_ultra}.doc_spans.jsonl
SCOPED_NATIVE_HANDOFF_v1/{tokenizer.json,NATIVE_HANDOFF.json}
Manifest SHA256: 39ab4fd03dcf4ec26edb38c27c43af8be2288be5110c0918560d700909605b37

Historical source dispositions:
QWEN_16_ASSISTANT_PRIMARY_REVIEW_v1.json SHA256 a777cc3f8c743e26332f6d96a893ce9d2f81a665059d4f0717e2324fe0e2e399
USGS_8_ASSISTANT_SOURCE_DISPOSITIONS_v1.json SHA256 33a300c1a6e2ee666eef199590796081a40f425582ffe945dedbbf3c665c69d1

Selection/confirmation audit:
SCOPED_SELECTION_CONFIRMATION_AUDIT_v1.json (39 false positives, retained)
SCOPED_SELECTION_CONFIRMATION_AUDIT_v2.json (zero flags, corrected)
Corrected audit SHA256 7edd3cbb0c5bba3e47f7939e94040042bed8e581d2650259571339c28b7849b5

Windows readback testing copy:
F:/Tensor64-UltraNative16K/scoped-sco309-v1/

## Test outcomes and rights

49 Python unit tests passed including 12 new scoped source/tokenizer/role/mask tests, five overlap-scan false-positive regression tests and 32 earlier native 16K integrity tests.

USGS and NOAA official policies generally make original federal-authored informational text public-domain, with exceptions for third-party photos/figures/content; acknowledgement and no implied endorsement are required. Source cards contain only original assistant-authored educational sentences and source URLs; no substantial copied text, images, video, logos or official endorsement. NASA original government-authored educational text is generally public-domain; source-specific third-party exceptions are not independently adjudicated.

Primary sources include:
https://pubs.usgs.gov/gip/earthq1/how.html
https://www.noaa.gov/jetstream/atmosphere/hydro
https://oceanservice.noaa.gov/facts/riversnotsalty.html
https://science.nasa.gov/solar-system/meteors-meteorites/facts/
https://science.nasa.gov/solar-system/planets/
https://science.nasa.gov/sun/facts/
https://science.nasa.gov/exoplanets/stars/
Rights policies:
https://www.usgs.gov/faqs/are-usgs-reportspublications-copyrighted
https://www.noaa.gov/office-education/outreach-communication/faq

## Remaining owner gate

The new scoped TRAIN contains 467 supervised positions, nowhere near 12,000/24,000 education and 6,000 grounded-dialogue positions required for certain broader teacher-healing arms. The 70 QAs are deliberately narrow, not a full balanced education/fiction/dialogue curriculum. Assistant review is NOT an independent human fact certificate.

SCO-309 must continue source breadth and explicit rights/content review, while preserving immutable family splits and resolving historical leakage. SCO-295 owns actual teacher score/cache/projection alignment. SCO-302 owns the eventual admitted matched full student comparison with adequate TRAIN/VAL/confirmation. No model inference, GPU training, paid provider call, unreviewed data promotion or task-status change was performed in this turn.
