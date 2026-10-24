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
