# Tensor64 Retro Magazine OCR: I06, matched interior pilot and Sega intake

Date: 2026-10-11. Historical cutoff: 2002-09-30. Rights: private study only;
ML training **not cleared**. Status: **I06 CPU work complete; Muse vision execution
deferred because the physical Mac Pro still runs Tensor64 MPS training**.

## Executed results

All original magazine files and acquisition files remained untouched.
No tape, z-sys, MPS model or Nintendo 64 commands were run.

### Two independent acquisition-ledger snapshots

Existing general ledger run: \`20261011T1644Z_audit3\`
- 69 individually SHA-256-matched completed scan sources, 1,950,203,507 B.
- 8,541 file-page ordinals, not independently validated printed page numbers.
- 65 Nintendo Power + CGW, EGM, GamePro and Tips & Tricks each 1.
- 66 PDF, 2 CBZ, 1 CBR, no exact scan-hash duplicates.

New Sega ledger run: \`20261011_i06_sega01\`
- A *separate* 2026-10-11 live manifest/ledger was snapshotted **without modification**.
- Four SHA-256-matched completed sources, 757,157,491 B, 453 page ordinals:
  Sega Saturn Magazine issue 2 (1995-12) and issue 19 (1997-05);
  Official Sega Dreamcast Magazine US issue 1 (1999-09) and issue 7 (2000-09).
- Sega Visions issue 24 is recorded as an acquisition error; a .part file
  is not a completed source and never qualified for OCR.
- The two snapshots total **73 verified scans, 8,994 file-page ordinals, and
  2,707,360,998 verified original bytes**. This is an as-of snapshot,
  not an assertion that other live acquisition workers have stopped.
- The source IDs, full source SHA-256, dates and original URLs are preserved
  privately with strict rights markers.

### Interior-page OCR expansion

Packet \`20261011_i06_interior01\`: 12 non-cover pages from 8 issues:
EGM 2 pages; GamePro 2; CGW 2; Tips & Tricks 2; Nintendo Power 4.
The initial CPU passes succeeded for Tesseract and RapidOCR on all 12 pages,
with each underlying issue source independently re-hashed.

**Fair, matched-raster reruns** were then implemented:
each selected page is rendered once to a 1,800px-edge normalized RGB image;
the same exact PNG bytes, identified by SHA-256, are passed to both engines.
12/12 pairs completed with matching render digests and no failures.
The old initial OCR outputs are retained, not overwritten.

New packet \`20261011_i06_sega01\`: 8 interior pages across the four completed
Saturn and Dreamcast issues. 8/8 matched-raster Tesseract/RapidOCR pairs
finished without failures. All four original scans re-hashed.

**Combined fair comparison: 20 pages, 40 matched OCR artifacts,
20/20 identical input PNG hashes, 0 failed image/engine pairs.**
Original source SHA-256, engine version, page ID, region geometry,
OCR confidence and raw OCR text remain together only in the private tree.

The metadata-only triage measured engine token-set disagreement, **not**
character/word error rate. Across the 12 original interior pages the mean
lexical disagreement was 0.42701; across the eight Sega pages it was
0.62774. These are not accuracy scores and cannot establish which OCR
engine is better. Confidence scales are not comparable. Two Nintendo Power
pages showed particularly severe engine disagreement and are top candidates
for manual image-based review.

Tentative historical-topic proposals, fully private:
- Original packet: 17 exact region-coordinate candidates on 4 pages,
  covering Saturn/PlayStation/GBA/Pokémon and preview/cheat terminology.
- Sega packet: 19 region-coordinate candidates on 8 pages,
  including Saturn/Dreamcast/review and Mario terms.
- **36 candidates, zero fact-verified claims, zero benchmark-gold labels,
  zero training-approved excerpts.**
- Ad versus editorial, reviews versus advertisements, period rumors,
  reader correspondence and exact controller codes all need manual adjudication.

### Human reference preparation, not claimed completion

Private offline review pages were generated:
\`derived_ocr/runs/20261011_i06_interior01/review_packet/index.html\`
\`derived_ocr/runs/20261011_i06_sega01/review_packet/index.html\`

These contain **copyright-restricted** source previews, side-by-side OCR and
unfilled human-reference templates, and must never be copied into Git.
All 20 review pages are **pending**. No human reviewer has yet submitted
ground truth. The strict evaluation tool refuses empty, unverified, or
mis-attributed gold; it uses Unicode-NFC normalization only, preserves
punctuation/controller glyphs, computes CER/WER against independent
references, checks exact code strings, and reports layout accuracy as null
until independently annotated region order exists.

### Muse Glimmer 30B preparation and resource hold

Found and imported the exact, previously successful private Muse environment:
- Python executable:
  \`/Volumes/NVM/z-scratch/z-agent/ane-clip/20260929-m2-ultra/coreai-models/.venv/bin/python\`
- \`PYTHONPATH\`: \`/Volumes/NVM/z-scratch/z-agent/muse-photo-enrichment/deps\` and
  \`/Volumes/NVM/z-scratch/z-agent/muse-photo-enrichment/transformers/src\`
- Observed versions: torch 2.9.0, transformers 5.19.0.dev0.
- Transformers source commit:
  \`469230357aab0f2b303b0d638c1f8d06edb14184\`.
- Muse checkpoint revision:
  \`a4e59da52a7bc87ae7251dd5545c0dd437c44b68\`.
- Existing source-specific Muse review harness now supports \`--packet-run\`,
  \`--offset\`, \`--n 1..4\`, full page attribution and create-only output.
- Parser self-test and packet dry-run both PASS.
- An actual guarded \`--execute\` invocation **refused before model import**
  with \`MPS training active; Muse Glimmer loading forbidden\`, as intended.
- **No Muse magazine inference happened.** Do not claim a Muse accuracy result.
  The Muse program is an adjudicator, not a replacement for exact OCR.

### z-archive integration and caveat

Canonical evidence is in the private ADR-030 metadata root; SQLite is a
rebuildable observation/index, never the authority.

The initial z-archive derivative-only catalog scanned 34 files successfully.
A later raw-directory observation found 78 files **including two live .part
downloads** and therefore does **not** establish 78 completed scans.
A bounded z-archive hashing sweep reported 76 full hashes,
1 changed/skipped file, 2,180,501,594 bytes read and an exhausted
2.1-billion-byte budget. It did not verify every source, and these catalog
hash counts are NOT substitutes for the two SHA-256 acquisition-ledger audits.
Future z-archive source publication must filter to completed hash-verified
ledger items. Do not confuse filesystem occurrence catalogs with an
acquisition-approved source register; never promote partial downloads to
research citations.

No modification was made to the z-archive Rust checkout, which had unrelated
work-in-progress and was behind its remote main. No z-archive tape or z-sys
operations were invoked. All OCR and preview bytes remain in the private
derived_ocr namespace outside Git.

## Next eight bounded increments and continuation policy

I07. **Muse guarded interior canary**. Recheck training/inference before
any load; when inactive use the known working runtime and pinned revision
for 1–4 carefully selected images, then validate parser/source/render
attribution. If MPS training remains active, leave the gate closed and
continue I08 concurrently.

I08. **Independent human ground truth**. Review 20 selected pages in local
offline HTML; produce reviewer-identified source/region transcriptions,
unambiguous printed page numbers, cheat codes, controller glyphs, reading
order, ad flags, and PII disposition. Do not equate model agreement with gold.

I09. **True OCR accuracy evaluation**. Compute CER/WER and exact code
accuracy on those reviewed cases; report per publication, issue, DPI,
scan variant, and page type. Add held-out pages and layout/column order
metrics. All current error-rate values remain null.

I10. **Source image-quality expansion**. Detect visual duplicates,
missing leaves, spread alignment, cover identity and DPI for every
source page, and quantify high-res rescan benefit on a controlled subset.

I11. **Sega and Sony coverage**. Audit additional completed Sega Visions,
Dreamcast UK, PlayStation and Saturn sources as independent immutable
acquisition ledgers arrive. Never interact with active downloads or
replace source manifests.

I12. **z-archive content-bound durable records**. Publish per-source and
per-page/region OCR provenance with byte length, full source SHA,
render SHA, model/version and reviewer status, without duplicate
canonical records. Rebuild/catalog only completed sources; keep tape
operations separate.

I13. **Historically verified retrieval**. Validate magazine-derived
review, hardware comparison, rumor and release assertions against
independent contemporary evidence; add citation, publication date,
claim confidence and bias tags. No single editorial claim becomes gold.

I14. **Ultra 2002-worldview knowledge package**. Build compact,
sourced knowledge notes across Nintendo, Sega Saturn, Dreamcast and
PlayStation rivalry, with independently written Ultra persona responses.
Training export remains forbidden until specific rights approval.

If owner replies **Next**, start I07 if resource gate is open; otherwise
advance I08/I10 mechanically while waiting, without leaving an active
asynchronous GPU job. Never interrupt MPS training, inference, tape
or the physical Nintendo 64.
