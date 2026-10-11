# Tensor64 retro gaming magazine raw-scan acquisition

Date: October 11, 2026
Scope: ORIGINAL RAW SCANS ONLY. Do not run OCR, convert/crop/downsample, build training data, write an LTO tape or invoke z-archive/z-sys in this thread.
Owner direction: acquire Nintendo Power and other pre-October-2002 gaming magazines privately, then hand raw immutable artifacts to a separate z-archive OCR thread.

## Owner-controlled source location on Mac Pro

PRIVATE ROOT:
/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011

- source_manifest_safe_names.jsonl: 160 validated, URL-addressed source candidates; 156 Nintendo Power issue PDFs (#1-160 with four preferred-catalog gaps) and 4 full scans from Computer Gaming World (June 1995), EGM (October 1992), GamePro (September 1996) and Tips & Tricks (January 1997).
- source_manifest.jsonl: original preliminary manifest including one Internet Archive file with a nested path; prefer the safe_names manifest for download tooling. Original source URL and archive-relative filename are preserved.
- raw/{publication}/{issue_id}.{pdf,cbz,cbr}: verified raw bytes as downloaded, no OCR/processing, source filename and full URL in manifest and ledger.
- acquisition_ledger.jsonl: append-only record of every attempted file including actual size, sha256, status and partial failures.
- *.part: interrupted partial scans. Preserve and resume via downloader; never admit a partial as final.
- Preexisting Nintendo Power acquisition helpers and the separate OCR/private queue were intentionally not touched.

The manifest is a set of candidate accessions and not a blanket assertion of retrieval success. View the ledger and verify disk bytes before citing how many scans have been downloaded.

## Safe downloader

Script: training_material/acquire_raw_magazines.py
It accepts only HTTPS links on configured public archive origins, era date <= September 2002, capped file sizes, rights=not_cleared, and safe file names. It retrieves sequentially, checks exact declared bytes and PDF/CBZ/CBR magic, computes SHA-256 and renames a verified partial atomically. All content stays outside Git. Maximum 32 candidates per invocation; use small batches to protect other Mac Pro workloads.

Example dry run from repository root:

python3 -B training_material/acquire_raw_magazines.py \
 --manifest /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011/source_manifest_safe_names.jsonl \
 --private-root /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011/raw \
 --ledger /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_magazine_scans_20261011/acquisition_ledger.jsonl \
 --issue nintendo_power:issue_097 --max-total-mib 512

Add --execute only for a user-authorized download, e.g. the current batch. Failures retain parts for later resume; check curl/HTTP failure rather than bypassing login, access controls or archive dark states. Preserve publisher/scanner credits.

## Source strategy

P0: complete Nintendo Power to issue #160 (September 2002); the existing archive selection covers 156 preferred issue sources, and issues 13/15/17/19 need alternate source identification. Do not overwrite the other acquisition agent's private selection or untracked scripts.
P1: obtain full-page image scans for EGM, GamePro, CGW, Tips & Tricks and Next Generation, choosing CBZ/CBR image scans where available and manageable. Record quality/resolution per issue later; do not confuse small text-PDF derivatives with original high-resolution image masters.
P2: supplement Nintendo Fun Club News, Ultra Game Players, PC Gamer, N64 Magazine UK and Edge only from accessible/policy-permitted sources.
All raw magazine material remains rights_status=review_required / training_rights=not_cleared until a documented decision. Private research access does not automatically authorize ML training or broad redistribution.

## Handoff to independent future z-archive OCR and indexing thread

Do NOT operate on physical tape or active LTO-9 jobs while exploring OCR. In the future dedicated thread, start with a *read-only inventory* of this directory and the acquisition ledger:
1. Verify SHA-256 of every final file, check no symlinks or missing pages. Inventory PDF metadata/page count, CBZ image resolution/count and CBR decompressor capability, without modifying raw input.
2. Make derivative OCR output in a separate derived/ namespace, keyed by original SHA and extractor version. Never modify/repackage originals; keep source-to-page image provenance and re-run reproducibility metadata.
3. Calibrate a small labeled OCR test set for game titles, cheat codes, controller-button glyphs, column layout, platform names, N64 vs remakes, issue headers, editorial captions, tables, advertisements and personal data in letters sections.
4. Measure text/layout fidelity, word error rate and bounding-box/page references per publication and scan variant. Add exact/semantic cross-magazine dedup and contamination checks before any retrieval or training.
5. Keep retained scans, OCR output and derived intermediate indices private. No public Git source text or training data without rights approval. Retrieval for private study and model training are separate admission gates.
6. Build an issue/topic/page provenance index for fact verification and optional ROM retrieval only after licensing and factual/temporal reviews; do not invent claimed 2002 facts from post-era editorial OCR.
7. If integrating with z-archive/z-sys, read the tape owner's current OWNER-REQUIREMENTS.md and living hardening plan first. No eject, writer changes, throughput experiments, unmount, LTO tape writes, or other changes to a production tape job without specific owner approval. z-archive code/library is distinct from authorizing tape operations.

## Female Ultra persona connection

Canonical character is explicitly **female (she/her), smart, a little cute and gently flirty** under the separate persona addendum:
persona/ultra/FEMALE_PERSONA_AND_TRAINING_PLAN.md

Period gaming magazines are excellent for authentic 1988–September 2002 games/history/style references but are NOT a dataset of how female Ultra should converse. Work order ULTRA-FEM-01 requires an original synthetic candidate SFT style shard plus independently frozen held-out eval and human review. The new training data must not quote magazine OCR without licensing.

## Verification and known gap

The existing Ultra data validator currently reports missing topics.jsonl. That predates this persona change, and the schema/validator were not weakened. Track it as a prerequisite for future style-shard integration. Run the existing Ultra unit tests separately.

Repository is main-only; run ./scripts/check_upstream_main_only.sh before mutations, stage only files this thread owns, and do not stage the unrelated untracked Nintendo Power acquisition helper directory or existing untracked source scout files from another turn.
