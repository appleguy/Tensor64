# Tensor64 Ultra: raw magazine intake and female-style eval checkpoint

Date: October 11, 2026. Scope: Owner-directed acquisition and evaluation infrastructure. Working branch: main only.

## Raw-scans progress

Private collection location:
/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011

At this checkpoint, the existing append-only acquisition ledger contains:
- 53 attempts in two batches.
- 49 successfully retrieved and checksum-logged original scan files, totaling **1,784,577,724 bytes** (1.78 decimal GB).
- Four failed archive requests: Nintendo Power #014, #024, #028 and #041. All returned a public archive HTTP 500, with zero stored partial bytes. Do not treat them as verified and do not bypass an archive restriction.
- The baseline 10 successful files: Nintendo Power issues #001, #065, #097, #115, #128 and #160; full images or original PDFs for Computer Gaming World #131, Electronic Gaming Monthly #039, GamePro #086 and Tips & Tricks January 1997.
- A subsequent batch requested 32 Nintendo Power issues #002-#037 excluding #013, #015, #017 and #019 (no preferred IA selection). Of these, 29 succeeded and three failed (#014, #024 and #028). A newer #038-#069 batch has also begun; count/tally below is the ledger checkpoint, not a promise of future completion.

The original source manifest contains **160 candidate source records**: 156 preferred Nintendo Power issue PDFs covering #1-160 through September 2002, plus 4 non-Nintendo original magazine scans. A source candidate is not a verified download. The 4 preferred-scan catalog gaps #013, #015, #017 and #019 are documented on the Retromags Nintendo Power page, but downloadable preferred mirrors have not yet been selected. Source: https://www.retromags.com/files/category/97-nintendo-power/.

The private ledger contains exact URL, filename, timestamp-independent issue ID, status, SHA-256 and byte size for every attempt. Preserve it for the subsequent z-archive layout OCR project.

The downloader is at training_material/acquire_raw_magazines.py. The new verification module training_material/audit_raw_magazines.py implements full-file SHA-256 and signature checks, rejects source and rights mismatch, and emits aggregate statistics without any publication text. The auditor's synthetic tests pass. Full collection-wide rerun has not been certified yet in this checkpoint; do not claim its full audit output exists.

No model checkpoint, inference process, production tape, z-archive archive file, or stored N64 ROM was mutated. The current MPS Tensor64 training job continues independently. Magazine files remain private with training_rights=not_cleared.

## Ultra female-style evaluation: first executable deliverable

- 120 prompts in 12 separate behavioral lanes, generated from distinct original prompts. The fixture is at persona/ultra/eval/ultra_female_style_eval_120_v1.jsonl.
- Each case has a category, expected-positive behavior rubric, disallowed behavior, flirt policy, September 2002 date, and training-forbidden status.
- 20 cases allow optional gentle flirting in explicitly adult social contexts. The other 100 prohibit it.
- SHA-256 lock stored at persona/ultra/eval/ultra_female_style_eval_120_v1.lock.json; digest e655e9593c5ff214bbed18aa1e592f322dd6a796a7ebace0548f0a45e952c47b.
- Deterministic generator/checker is persona/ultra/generate_style_eval_v1.py; 7 focused tests in persona/ultra/test_style_eval_v1.py.
- It is a candidate rubric-driven evaluation, not human-gold-approved. Synthetic candidate SFT must **not read, reuse or train on this fixture**.
- Full style synthesis is still pending. The executable work order persona/ultra/ULTRA_FEM_01_EXECUTION_ORDER.md describes 10 shards of 100 original dialogue records each, sources, age controls, 2002 horizon, context/length mix, no-eval-leakage and human-review gates.
- The existing canonical Ultra validator still requires topics.jsonl, which is absent. Do not weaken the validator or claim existing persona training is ready.

## Next actions

1. Complete the currently requested download batch, verify final files, and create a private immutable inventory from the download ledger. Do not overwrite archives or ignore HTTP 500s.
2. Check alternate public issue scans for #013/#015/#017/#019 and failed #014/#024/#028/#041. Retromags is a catalog/source lead, not an authorization to bypass download restrictions.
3. Continue bounded acquisitions across the N64-era *Nintendo Power* issues #070-160 and additional high-resolution, period-authentic EGM/CGW/GamePro/Next Generation scans where source access is appropriate. Avoid unreviewed post-September-2002 issues.
4. Use the separate style-data work order to author the first 100 original dialogue candidates. Keep all candidate data out of the production training loader until review.
5. Prepare a distinct z-archive OCR handoff: original scan hashes, page count/resolution checks, multi-column layout, chart/caption preservation and confidence/review of cheat codes and issue/page references. No actual tape or z-archive operations in this workstream.

## Test commands

Run from repository root:

python3 -B persona/ultra/generate_style_eval_v1.py
python3 -B -m unittest discover -s persona/ultra -p test_style_eval_v1.py -q
python3 -B -m unittest discover -s persona/ultra -p test_validate_ultra_data.py -q
python3 -B -m unittest discover -s training_material -p test_raw_magazine_audit.py -q

Additional previous regression suites can run independently. Full Ultra data validation remains blocked by pre-existing missing topics.jsonl.
