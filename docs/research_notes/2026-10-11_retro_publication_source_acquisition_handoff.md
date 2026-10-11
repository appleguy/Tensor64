# Tensor64: Nintendo Power and retro-periodical source acquisition

Date: 2026-10-11. Workstream: user-directed private research sources for Ultra, historical cutoff September 2002.
Status: Implemented read-only metadata catalog, verified three private OCR retrieval probes, and staged a private review queue. This work confers NO rights to redistribute or use copyrighted content for ML training.

## Key finding: Nintendo Power is close to catalog-complete

The existing independently owned Nintendo Power helper was not modified. Its private discovery.json contains 1,160 broad Internet Archive candidate records; catalog.json contains 618 filtered candidates, of which 588 list a DjVu TXT file. The user's existing selection.json chooses 156 issues from #1–160 (July 1988 through September 2002). Four preferred-source gaps remain: #13, #15, #17 and #19. Seven entries are flagged weak text. The selected 156 listed OCR files total 33,966,257 bytes, a metadata-only estimate, not downloaded text or a token count.

An independent private, create-only review queue now lives at:
/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_periodical_review_queue_20261011.jsonl

The live public archive test fetched exactly three DjVu text originals into a separate private probe folder:
/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_periodical_ocr_probe_20261011/
Issue 1 (1988-07) 159,232 bytes and about 29,306 whitespace words.
Issue 97 (1997-06) 227,636 bytes and about 39,657 whitespace words.
Issue 160 (2002-09) 339,655 bytes and about 56,090 whitespace words.
All three files match their archive-listed byte sizes and decode as UTF-8 without replacement characters. They have been individually hashed. The probe does not validate text accuracy or any training permission.

Retromags lists all 285 Nintendo Power issue downloads. Video Game History Foundation documents its entire 285-issue run plus supplements. Thus the four local selection gaps do not imply those magazines are lost; they need preferred OCR matching. The archive's historic collection was taken down in 2016, so each metadata entry should be independently verified.

## Prioritized periodicals

| Tier | Title and evidence | Scope/status | Primary value |
| --- | --- | --- | --- |
| P0 | Nintendo Power, https://www.retromags.com/files/category/97-nintendo-power/ | 285 all-years issue files; target #1-160 | Native Nintendo dialogue and guides |
| P1 | Computer Gaming World, https://www.cgwmuseum.org/ | Museum says every issue 1981-2006 | Era DOS, PC gaming and computing |
| P1 | Tips & Tricks, https://www.retromags.com/magazines/usa/tips-and-tricks/ | 150 issue records, 148 preserved plus 2 rescan | Cheats and walkthroughs |
| P1 | EGM, https://www.retromags.com/files/category/99-electronic-gaming-monthly/ | 263 download issue files across all years | Reviews and gaming personality |
| P1 | GamePro, https://www.retromags.com/files/category/100-gamepro/ | 269 download issue files across all years | Friendly console voice |
| P1 | Next Generation, https://www.retromags.com/magazines/usa/next-generation/ | 56 early issues preserved | Technical/industry editorial depth |
| P2 | NextGen, https://www.retromags.com/magazines/usa/nextgen/ | 29 later issues | More 1999-2001 history |
| P2 | Nintendo Fun Club News, https://www.retromags.com/files/category/120-nintendo-fun-club-newsletter/ | All 7 files cataloged | 1987–88 Nintendo voice |
| P2 | Ultra Game Players, https://www.retromags.com/magazines/usa/ultra-game-players/ | 1996–98 issue records, total not verified | N64-centric enthusiasm |
| P2 | PC Gamer US, https://www.retromags.com/magazines/usa/pc-gamer/ | 412 records, 200 preserved, 97 marked not allowed | PC-era troubleshooting |
| P3 | N64 Magazine UK, https://www.retromags.com/magazines/uk/n64/ | 59 issue records; only 2 preserved and 5 scanning on this site | Deep N64 subject matter |
| P3 | Edge UK, https://www.retromags.com/magazines/uk/edge/ | 421 catalog entries, 173 marked not allowed | Permission-first |
| P3 | Mean Machines, https://www.retromags.com/magazines/uk/mean-machines/ | 24 issues shown missing | Alternate archives needed |

These site-wide counts are NOT the number of issues published by September 2002. Do not conflate preserved with downloadable, privately accessible, or approved for training.

## Independent research portals

VGHF https://archive.gamehistory.org/ provides searchable full text and a researcher agreement limited to research/private study by default. It generally does not own source copyright, so cannot grant blanket reproduction rights.
Hit Save! https://archive.hitsave.org/nintendo-power offers an independent nonprofit holdings list.
CGW Museum https://www.cgwmuseum.org/about/index.php publishes scans and links PDFs for the historic run; access is not a blanket ML training license.
Reetroz https://reetroz.com/ provides a browser-based viewer across many scanned magazines but disclaims owning those works; not a bulk-extraction license.

## Metadata-only Internet Archive expansion

A bounded eight-query search returned raw candidate counts: Computer Gaming World 473; EGM 431; GamePro 306; Tips and Tricks 297; Next Generation 3073 (very noisy); N64 Magazine 3; PC Gamer 168; Ultra Game Players 45. These are title-search hits NOT distinct issues or verified downloads. Detailed private candidate identifiers:
 /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_archive_candidates_20261011.json
Public aggregate: docs/research_notes/2026-10-11_retro_archive_candidate_counts.json

## Reproducibility and safety

New, non-mutating programs:
 training_material/retro_publication_scout.py
 training_material/retro_archive_candidates.py
 training_material/test_retro_periodical_scout.py
Public machine-readable registry:
 docs/research_notes/2026-10-11_retro_periodical_source_scout.json

Run the tests from the repo root using:
 python3 -B -m unittest discover -s training_material -p test_retro_periodical_scout.py -v

Do not modify or stage the preexisting untracked Nintendo Power helper directory. Do not commit copyrighted source text, reader-submitted private information or session cookies. User direction to source material does not transform copyrighted text into freely redistributable/training-licensed content.

## Next five increments

1. Resolve Nintendo Power preferred archive OCR sources #13, #15, #17 and #19 with alternative issue records, without overwriting the other agent's selection.
2. Build era-filtered CGW, EGM, GamePro, Tips & Tricks and Next Generation catalogs, deduplicating scan editions and recording OCR availability and actual source status.
3. Create a private OCR cleanliness analyzer with stable source citations, game/platform tags and exclusion of ad/reader private information. Never publish copyrighted text.
4. Separate private research/retrieval functionality from model pretraining rights; build a permission-request list for archives/publishers.
5. Improve source selection by diversity and quality rather than fixed title quotas, and benchmark factual retrieval on a source-withheld evaluation set.

Steering default: focus Nintendo Power 1988–September 2002, then diversify into CGW, Tips & Tricks, EGM, GamePro and Next Generation. User may change priority without repeating earlier context.
