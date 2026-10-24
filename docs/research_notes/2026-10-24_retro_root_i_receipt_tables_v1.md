# Retro root_i receipt (supersedes root_g)

Built with rg/jq/Rust/Go only (no Python in filter/build). Root: /Volumes/NVM/Tensor64-Data/retro_work/root_i (staged F:\Tensor64\g2\out\retro_root_i, 10/10). SHA manifest: /Volumes/NVM/Tensor64-Data/retro_work/root_i.sha256 (10 files). Build manifest sha: 5c09db19c236264a144874cb27a914c4f8c1e8e24357dace1ae24cc70d5759ed.

## Totals
| documents | tokens | locked-eval |
| --- | --- | --- |
| 130,181 | 423,349,296 | NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES (0 hits, locked_eval_root_i.log) |

## Per source (Go tool go/srctok over length.npy + docmeta)
| source | documents | tokens |
| --- | --- | --- |
| retro_datacrystal | 1607 | 1986489 |
| retro_gamefaqs | 45271 | 188951049 |
| retro_ia | 562 | 3034402 |
| retro_strategywiki | 33788 | 36416720 |
| retro_textfiles | 48953 | 192960636 |

## Filter funnel (rows)
| source | screened in | screen kept | after leak/foreign/low-function + dedup (root_g) | after persona + foreign-script rg -v (root_i) |
| --- | --- | --- | --- | --- |
| gamefaqs | 166003 | 166003 | 45619 | 45271 |
| textfiles | 53809 | 53809 | 49138 | 48953 |
| strategywiki | 34065 | 34065 | 33867 | 33788 |
| datacrystal | 6940 | 6940 | 1608 | 1607 |
| IA magazines/manuals (20 items) | see filter_counts.txt | all | 564 | 562 |

root_g -> root_i drops: 557 persona_marker=true docs and 58 foreign-script (20+ non-Latin run) docs (overlap counted once), 615 total. Dedup: exact+MinHash within family, cross-dedup vs G2/G3/G4a exact (112 dropped; 2,127 near candidates kept unverified). Screen stage rejected 0 rows (policy-screen-pretrain-v1, persona-flag-v2); the reductions come from the later rg/Go/Rust filters and dedup (counts in /Volumes/NVM/Tensor64-Data/retro_work/filter_counts.txt, final/dedup_counts.json).

## Provenance and rights
All 130,796 root_g rows carried meta.rights_note + origin_url; root_i rows are a subset of those rows (rg -v only removes lines).

## Python note
retro_screen_v2.py (agy-written) only reformatted rows and added MinHash sigs that Rust recomputes; the root_i filter, dedup and build used rg, jq, Go lshband and Rust.

## Screen stage series (screened/*.counts.json; screen rejected 0 rows)
| shard | rows in | rows kept | rejects |
| --- | --- | --- | --- |
| gamefaqs | 166003 | 166003 | {} |
| textfiles | 53809 | 53809 | {} |
| strategywiki | 34065 | 34065 | {} |
| datacrystal | 6940 | 6940 | {} |

## IA item row counts (screened jsonl lines -> final -> final_i)
| item | screened | final (root_g) | final_i (root_i) |
| --- | --- | --- | --- |
| Computer_Gaming_World_Issue_131 | 15 | 15 | 15 |
| GamePro_Issue_085_August_1996 | 9 | 8 | 8 |
| NintendoPower1988-2004 | 159 | 154 | 154 |
| Nintendo_Ultra64_Programming_Manual | 21 | 12 | 12 |
| Official_Sega_Saturn_Magazine_034 | 11 | 11 | 11 |
| Sega_Visions_Issue_23_February-March_1995 | 5 | 5 | 5 |
| Ultra-Game-Players-1997-01 | 8 | 8 | 8 |
| byte-magazine-1982-09-rescan | 76 | 71 | 71 |
| compute_0001_fal79 | 12 | 12 | 12 |
| creativecomputing-1978-11 | 24 | 24 | 23 |
| diddy-kong-racing-n64-manual-nus-ndye-usa | 2 | 2 | 2 |
| diddy-kong-racing-nintendo-players-guide_202603 | 9 | 9 | 9 |
| electronic-gaming-monthly-issue-157-august-2002 | 15 | 15 | 15 |
| game-informer-issue-18-september-october-1994 | 6 | 6 | 6 |
| game-players-issue-69-vol.-8-no.-3-march-1995 | 13 | 10 | 10 |
| official-us-play-station-ziff-davis-us-1999-02 | 11 | 11 | 11 |
| retro-gamer-uk-2019 | 185 | 183 | 182 |
| super-mario-64-official-players-guide | 9 | 8 | 8 |

Locked-eval for root_i was re-run by calling the Rust binary directly (no Python wrapper); same result, 0 hits.

## Go replication of the Python screen step (experiments/t64_quality/go/cleancheck)
retro_screen_v2.py clean_text = CRLF/CR->LF + NFC + strip. Go (no NFC) applied to the raw inputs and compared with every root_i row's text:
| source | root_i rows | text identical to Go clean | differ |
| --- | --- | --- | --- |
| gamefaqs | 45,271 | 45,268 | 3 (NFC-only candidates) |
| textfiles | 48,953 | 48,953 | 0 |
| strategywiki | 33,788 | 33,788 | 0 |
| datacrystal | 1,607 | 1,607 | 0 |
So 129,616 of 129,619 rows (99.998%) are reproduced by a Go step; the 562 IA rows come from different inputs and were not compared. The Python MinHash sig is recomputed by Rust pass A. No document selection depended on the Python step (0 screen rejects).

The 3 differing gamefaqs rows (ids gamefaqs:14de08f0..., 1ba28588..., d76bf226..., page p0002) have the same byte length as the Go-cleaned text and contain non-ASCII characters, consistent with NFC-only differences (Go has no NFC without x/text); not verified further.
