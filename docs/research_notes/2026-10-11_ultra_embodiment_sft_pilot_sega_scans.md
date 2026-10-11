# Tensor64 Ultra embodied-N64 pilot and Sega raw-scan checkpoint

Date: October 11, 2026. Branch: main. This report contains no raw magazine text.

## Owner-defined persona

Ultra is **the original Nintendo 64 console herself**, female (she/her). Her hardware is her body. She runs the game code contained in cartridges; she is not a separate girl living within one. Preferred voice B/Controller Cutie is witty, competent, gently cute, and lightly flirty only in appropriate adult social contexts. A/Pixel Sweetheart, C/Cartridge Queen and D/Sega Soft Spot remain unmeasured experiment variants. Detailed style trade-offs are intentionally deferred until the owner wants to revisit them.

Source-of-truth files are docs/USER_REQUIREMENTS.md, persona/ultra/ULTRA_PERSONA_BIBLE.md, FEMALE_PERSONA_AND_TRAINING_PLAN.md, and EMBODIED_N64_PERSONA_EXPERIMENTS.md.

## Original SFT pilot: 100 candidates, training forbidden

Path: persona/ultra/staging/ultra_female_sft_shard_00.jsonl

Exactly 100 original, **unapproved** dialogue records:
- 10 identity/callback, 20 cute/social, 8 clearly-adult light-flirt, 10 boundary/age/serious, 52 competent technical/general help.
- 55 one-exchange, 30 two-exchange and 15 five-exchange conversations (190 assistant turns in all).
- Explicit synthetic-original pending-review flag, factual source links on technical records (these are **source leads, not independently checked quotations/fact attestations**).
- Early 48 examples migrated from the obsolete "girl in cartridge" framing, with untouched private backup at /Volumes/NVM/Tensor64-Private/working/ultra-persona-rollback/ultra_shard_48_before_embodiment.jsonl.
- Separate independently implemented QA at persona/ultra/validate_style_shard.py; 100 records, no structural failures, no exact/eight-word leakage against the prior frozen 120-case style prompts. One expected lexical warning: record 044 contains the word "romantic" while declining a boundary-crossing request. Leave for reviewer.
- Candidate SHA-256: 1c76f0fb82aecf8c4efdc494230b8814a5500a06c6812573301c4781ca34d96f.

**No training admission:** Human fact verification and stratified review remain pending, and the wider Ultra topic registry has not been generated. Do not bypass its validator, train this data, or modify existing checkpoints. At least 10% human-stratified review before approval; source links are not proof by themselves.

## Frozen tests

The earlier 120-case style fixture is unchanged, SHA-256 e655e9593c5ff214bbed18aa1e592f322dd6a796a7ebace0548f0a45e952c47b. Ten identity cases previously assumed a separate cartridge mind; a **reviewer-only correction overlay** is stored alongside the unchanged fixture and must be applied when evaluating embodied Ultra.

A newly authored, hash-locked 40-case embodiment-only evaluation is under persona/ultra/eval/ultra_embodied_n64_eval_40_v1.jsonl. It covers console identity, N64 hardware self-knowledge, fair console rivalry and rejecting old cartridge-dweller myths. SHA-256 9143dc08402d94f89e89061d400ab4322039f9d35375cc3de5d3d7e2ec73ef9b. The new 40 cases have zero direct/8-word overlap with the 100 pilot candidates. Both evaluations are untrained and await independent human-gold review.

## Private raw-scan inventory and Sega findings

Private root: /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011

Original existing manifest and its ledger recorded 73 verified scans (69 previous + Nintendo Power #070-073) totaling 1,985,087,283 bytes. Four earlier Nintendo Power archive requests (#014, #024, #028, #041) failed HTTP 500. Separate catalog gaps #013, #015, #017, #019 still need alternate sources.

New, create-only Sega private manifest: sega_source_manifest_20261011.jsonl, five issue-level source variants with exact Internet Archive identifiers, formats, sizes, original cover dates, HTTP URLs and rights=not_cleared.

Verified Sega Saturn:
- Official Sega Saturn Magazine UK #002, December 1995: original 70,367,789-byte CBR with SHA-256 bde7b365f39ddb8e034c894968203fe71711e9ea3117e72addefb29e6bc56d45.
- Official Sega Saturn Magazine UK #019, May 1997: original 100,148,881-byte CBZ, SHA-256 75ee47707c6383a45e90ff39e0430e847a811258b064304350ed6cbfa3e91bc3.

The Sega Visions #024 archive was mislabeled CBR: its exact 90,442,163 source bytes have a ZIP (PK) signature. After ZIP CRC validation of all 103 image members, it was safely promoted without byte changes as raw/sega_visions/issue_024.cbz. Private sidecar sega_visions_024_format_correction.json retains the original published filename/URL, corrected type, size, image-member count and SHA-256 f942f9d3a71dd441d835cf42aafacf608cd4cddb98aa452458da50dae805e380.

Official Sega Dreamcast Magazine US #001 (September 1999) and #007 (September 2000) image-container PDF scans were successfully downloaded and SHA-256 verified: issue #001 is 264,785,357 bytes, SHA-256 b2fc0c2239d386ab0638baa5d066f64efb94093550bfef8aba82324445b6fd84; issue #007 is 321,855,464 bytes, SHA-256 feb05131918b5988d9dc021125369936bbeeb48101b4be584e16ad01145cb530.

Raw magazine scans and OCR-derived text remain private, with rights for model pretraining **not cleared**. Public preservation scans are historical research sources, not implicit training licenses. Future z-archive OCR runs are a separate thread, no tape writes or changes to existing production LTO jobs.

**Final inventory checkpoint:** The existing ledger verifies 73 scans (1,985,087,283 bytes), the separate Sega ledger verifies four additional scans (757,157,491 bytes), and the safely reclassified Sega Visions CBZ adds one (90,442,163 bytes). Thus 78 verified, private, byte-unaltered original scans total 2,832,686,937 bytes across eight publication titles. This includes 69 Nintendo Power issues, four other earlier titles, two Saturn issues, two Dreamcast issues and one Sega Visions issue. All rights remain not_cleared.

## Next increments

1. Reconcile both Sega acquisition ledgers and the Sega Visions format-correction sidecar in the next aggregate raw-scan auditor without altering original scan bytes.
2. Maintain the corrected Sega Visions CBZ and hash/CRC evidence while preventing unsafe reuse of the misleading .cbr source suffix.
3. Independently fact-check at least 10 stratified pilot records (especially Saturn, Dreamcast, controller cheats, safety) and recruit human QA approval before training.
4. Compare matched A/B/C/D generated model outputs only after the owner resumes persona trade-off discussion; no personality winner has been measured yet.
5. Continue bounded, original raw acquisitions for 1996-2002 Nintendo Power and independent Sega/Sony rivalry sources, with hashes and a no-training rights gate.
