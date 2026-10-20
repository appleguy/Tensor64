# Retro IA derivative screen results (2026-10-20)

## Method

- Input: `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/ia`; metadata: `experiments/t64_quality/retro_fetch_list_v1.json`.
- One derivative per filename-level issue was screened, preferring DjVuTXT, then hOCR, then OCR Search Text. Missing local derivatives were recorded and never substituted with a second copy of the same issue.
- Passage bounds: 500–20,000 characters, with an 8,000-character target. OCR line cleanup runs before segmentation.
- Policy: `g1_screen_v1.py normalized_g1_v1`, `--min-edu 0`; G1 signatures are retained. Persona markers are flagged by the existing screen and refusals are excluded.
- Token estimates: `frozen_tokenizers_tokenizer_json` (/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1/tokenizer.json). Counts are per passage with no added special tokens.
- OCR garbage ratio is the weighted share of non-whitespace characters classified as punctuation/replacement debris, measured after derivative text extraction and after OCR cleanup.
- Rights notes are copied into each screened passage's `meta.rights_note`; no licence gate was applied.

## Per-item results

| Item | Source group | Issues | Passages candidate/kept | Chars candidate/kept | Estimated kept tokens | Keep rate | OCR garbage before → after | Top policy exclusions |
|---|---|---:|---:|---:|---:|---:|---:|---|
|  Computer Gaming World Issue 131 (`Computer_Gaming_World_Issue_131`) | `retro_magazine` | 1 | 29/15 | 576,236/296,270 | 99,186 | 51.7% | 0.92% → 0.92% | math_latex_or_symbols (13), low_english_function_words (1) |
|  GamePro Issue 085 August 1996 (`GamePro_Issue_085_August_1996`) | `retro_magazine` | 1 | 11/9 | 212,426/172,428 | 56,416 | 81.8% | 0.71% → 0.71% | math_arithmetic_expressions (1), math_latex_or_symbols (1) |
| Nintendo Power 1988 - 2004 (`NintendoPower1988-2004`) | `retro_magazine` | 156 | 199/159 | 1,959,546/1,615,706 | 624,374 | 79.9% | 1.64% → 1.55% | math_arithmetic_expressions (24), math_latex_or_symbols (16), code_or_markup (1) |
| Manual: Nintendo Ultra-64 Programming Manual Plus Addendums (`Nintendo_Ultra64_Programming_Manual`) | `n64_manual` | 1 | 41/21 | 819,182/419,916 | 148,684 | 51.2% | 2.20% → 2.16% | code_or_markup (12), math_arithmetic_expressions (3), math_latex_or_symbols (3), code_topic_lexicon (2), low_english_function_words (2) |
| Official Sega Saturn Magazine Issue 34 (`Official_Sega_Saturn_Magazine_034`) | `retro_magazine` | 1 | 14/11 | 261,634/201,646 | 64,933 | 78.6% | 0.61% → 0.57% | code_or_markup (3) |
|  Sega Visions Issue 23   February March 1995 (`Sega_Visions_Issue_23_February-March_1995`) | `retro_magazine` | 1 | 6/5 | 102,838/82,838 | 27,085 | 83.3% | 0.76% → 0.75% | math_latex_or_symbols (1) |
| Ultra Game Players 1997-01 (`Ultra-Game-Players-1997-01`) | `retro_magazine` | 1 | 12/8 | 237,803/157,811 | 49,626 | 66.7% | 0.66% → 0.65% | math_latex_or_symbols (3), code_or_markup (1) |
| Byte Magazine Volume 07 Number 09 - Computers and the Disabled (RESCAN) (`byte-magazine-1982-09-rescan`) | `retro_computing_magazine` | 1 | 108/76 | 2,141,942/1,502,016 | 501,519 | 70.4% | 1.01% → 0.92% | math_latex_or_symbols (21), math_arithmetic_expressions (14), code_topic_lexicon (3), low_english_function_words (3), code_or_markup (2) |
| Compute! Magazine Issue 001 Fall 1979 (Fix) (`compute_0001_fal79`) | `retro_computing_magazine` | 1 | 22/12 | 438,445/238,488 | 73,365 | 54.5% | 0.74% → 0.75% | math_latex_or_symbols (6), math_arithmetic_expressions (4), low_english_function_words (1), math_lexicon_strict (1) |
| Creative Computing Magazine (November 1978) Volume 04 Number 06 (`creativecomputing-1978-11`) | `retro_computing_magazine` | 1 | 35/24 | 681,528/461,567 | 148,595 | 68.6% | 1.03% → 0.95% | math_arithmetic_expressions (7), code_or_markup (4), math_latex_or_symbols (4) |
| Diddy Kong Racing N64 Manual [NUS-NDYE-USA] (`diddy-kong-racing-n64-manual-nus-ndye-usa`) | `game_manual` | 1 | 2/2 | 32,528/32,528 | 9,997 | 100.0% | 0.37% → 0.37% | none |
| Diddy Kong Racing Nintendo Player's Guide (`diddy-kong-racing-nintendo-players-guide_202603`) | `game_guide` | 1 | 9/9 | 166,697/166,697 | 46,808 | 100.0% | 0.54% → 0.52% | none |
| Electronic Gaming Monthly Issue 157 ( August 2002) (`electronic-gaming-monthly-issue-157-august-2002`) | `retro_magazine` | 1 | 16/15 | 304,016/284,019 | 91,978 | 93.8% | 0.74% → 0.74% | code_or_markup (1) |
| Game Informer Issue 18 -- September-October 1994 (`game-informer-issue-18-september-october-1994`) | `retro_magazine` | 1 | 6/6 | 115,989/115,989 | 40,255 | 100.0% | 1.22% → 1.22% | none |
| Game Players Issue 69 Vol. 8 No. 3 ( March 1995) (`game-players-issue-69-vol.-8-no.-3-march-1995`) | `retro_magazine` | 1 | 14/13 | 265,106/245,108 | 85,780 | 92.9% | 1.25% → 1.23% | math_latex_or_symbols (1) |
| Official Playstation Magazine — 1999-02 (`official-us-play-station-ziff-davis-us-1999-02`) | `retro_magazine` | 1 | 13/11 | 258,168/218,171 | 66,377 | 84.6% | 0.65% → 0.65% | code_or_markup (2) |
| Retro Gamer UK 2019 (`retro-gamer-uk-2019`) | `retro_magazine` | 12 | 198/185 | 3,851,945/3,591,993 | 1,032,422 | 93.4% | 0.87% → 0.86% | code_or_markup (13) |
| Super Mario 64 Official Player's Guide (`super-mario-64-official-players-guide`) | `game_guide` | 1 | 9/9 | 167,498/167,498 | 49,595 | 100.0% | 0.34% → 0.34% | none |

## Totals

- Issues screened: 184; passages: 744 candidate, 590 kept (79.3%).
- Cleaned characters: 12,593,527 candidate, 9,970,689 kept; estimated kept tokens: 3,216,995.
- Missing listed derivatives: 0; no duplicate issue derivatives were included.

## OCR quality drop candidates

Items recommended for exclusion after OCR review:
- `Nintendo_Ultra64_Programming_Manual` (Manual: Nintendo Ultra-64 Programming Manual Plus Addendums): 9 of 10 deterministic random kept-passage excerpts show visible OCR corruption, including symbol/letter substitutions in API and prose text (for example passages 0002, 0004, 0005, 0013, 0019, 0020, 0023, 0027, and 0029); passage 0024 is the readable exception.
- `diddy-kong-racing-n64-manual-nus-ndye-usa` (Diddy Kong Racing N64 Manual [NUS-NDYE-USA]): Both kept passages (2 of 2) show pervasive OCR substitutions in the random excerpts, including the cover text and the first gameplay instructions.
The punctuation/replacement-character ratios do not measure alphabetic OCR substitutions; the recommendations above come from the random samples listed in the private report referenced below.

## Filename metadata gaps

Issue number and date stay null when the derivative filename does not encode them:
- `Computer_Gaming_World_Issue_131/Computer_Gaming_World_Issue_131_djvu.txt` — issue 131, date unknown.
- `Nintendo_Ultra64_Programming_Manual/Nintendo_Ultra64_Programming_Manual_and_Addendums_djvu.txt` — issue unknown, date unknown.
- `Ultra-Game-Players-1997-01/Ultra Game Players 1997-01_djvu.txt` — issue unknown, date 1997-01.
- `diddy-kong-racing-n64-manual-nus-ndye-usa/Diddy Kong Racing N64 Manual [NUS-NDYE-USA]_djvu.txt` — issue unknown, date unknown.
- `diddy-kong-racing-nintendo-players-guide_202603/Diddy Kong Racing Nintendo Player's Guide_djvu.txt` — issue unknown, date unknown.
- `official-us-play-station-ziff-davis-us-1999-02/official-us-play-station-ziff-davis-us-1999-02_djvu.txt` — issue unknown, date 1999-02.
- `retro-gamer-uk-2019/Retro Gamer UK 190_djvu.txt` — issue 190, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 191_djvu.txt` — issue 191, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 192_djvu.txt` — issue 192, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 193_djvu.txt` — issue 193, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 194_djvu.txt` — issue 194, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 195_djvu.txt` — issue 195, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 196_djvu.txt` — issue 196, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 197_djvu.txt` — issue 197, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 198_djvu.txt` — issue 198, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 199_djvu.txt` — issue 199, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 200_djvu.txt` — issue 200, date unknown.
- `retro-gamer-uk-2019/Retro Gamer UK 201_djvu.txt` — issue 201, date unknown.
- `super-mario-64-official-players-guide/Super Mario 64 Official Player's Guide_djvu.txt` — issue unknown, date unknown.

## Random kept passage excerpts

Verbatim excerpts are stored in the private sample report at `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/screened/retro_screen_results_v1_private_with_excerpts.md`; this report lists only the sampled passage IDs.

### `game_guide`

- `normalized_g1_v1:ia:super-mario-64-official-players-guide:super_mario_64_official_player_s_guide:passage-0002` — Super Mario 64 Official Player's Guide
- `normalized_g1_v1:ia:super-mario-64-official-players-guide:super_mario_64_official_player_s_guide:passage-0009` — Super Mario 64 Official Player's Guide
- `normalized_g1_v1:ia:super-mario-64-official-players-guide:super_mario_64_official_player_s_guide:passage-0006` — Super Mario 64 Official Player's Guide
- `normalized_g1_v1:ia:diddy-kong-racing-nintendo-players-guide_202603:diddy_kong_racing_nintendo_player_s_guide:passage-0004` — Diddy Kong Racing Nintendo Player's Guide
- `normalized_g1_v1:ia:super-mario-64-official-players-guide:super_mario_64_official_player_s_guide:passage-0005` — Super Mario 64 Official Player's Guide
- `normalized_g1_v1:ia:super-mario-64-official-players-guide:super_mario_64_official_player_s_guide:passage-0003` — Super Mario 64 Official Player's Guide
- `normalized_g1_v1:ia:diddy-kong-racing-nintendo-players-guide_202603:diddy_kong_racing_nintendo_player_s_guide:passage-0007` — Diddy Kong Racing Nintendo Player's Guide
- `normalized_g1_v1:ia:diddy-kong-racing-nintendo-players-guide_202603:diddy_kong_racing_nintendo_player_s_guide:passage-0008` — Diddy Kong Racing Nintendo Player's Guide
- `normalized_g1_v1:ia:diddy-kong-racing-nintendo-players-guide_202603:diddy_kong_racing_nintendo_player_s_guide:passage-0009` — Diddy Kong Racing Nintendo Player's Guide
- `normalized_g1_v1:ia:super-mario-64-official-players-guide:super_mario_64_official_player_s_guide:passage-0001` — Super Mario 64 Official Player's Guide

### `game_manual`

- `normalized_g1_v1:ia:diddy-kong-racing-n64-manual-nus-ndye-usa:diddy_kong_racing_n64_manual_nus-ndye-usa:passage-0001` — Diddy Kong Racing N64 Manual [NUS-NDYE-USA]
- `normalized_g1_v1:ia:diddy-kong-racing-n64-manual-nus-ndye-usa:diddy_kong_racing_n64_manual_nus-ndye-usa:passage-0002` — Diddy Kong Racing N64 Manual [NUS-NDYE-USA]

### `n64_manual`

- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0002` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0019` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0004` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0005` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0027` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0020` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0013` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0024` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0029` — Nintendo Ultra64 Programming Manual and Addendums
- `normalized_g1_v1:ia:Nintendo_Ultra64_Programming_Manual:nintendo_ultra64_programming_manual_and_addendums:passage-0023` — Nintendo Ultra64 Programming Manual and Addendums

### `retro_computing_magazine`

- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0097` — 1982 09 BYTE 07-09 Computers and the Disabled
- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0101` — 1982 09 BYTE 07-09 Computers and the Disabled
- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0026` — 1982 09 BYTE 07-09 Computers and the Disabled
- `normalized_g1_v1:ia:compute_0001_fal79:compute_0001_fal79_images:passage-0015` — compute 0001 fal79 images
- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0008` — 1982 09 BYTE 07-09 Computers and the Disabled
- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0108` — 1982 09 BYTE 07-09 Computers and the Disabled
- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0103` — 1982 09 BYTE 07-09 Computers and the Disabled
- `normalized_g1_v1:ia:compute_0001_fal79:compute_0001_fal79_images:passage-0006` — compute 0001 fal79 images
- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0035` — 1982 09 BYTE 07-09 Computers and the Disabled
- `normalized_g1_v1:ia:byte-magazine-1982-09-rescan:1982_09_byte_07-09_computers_and_the_disabled:passage-0065` — 1982 09 BYTE 07-09 Computers and the Disabled

### `retro_magazine`

- `normalized_g1_v1:ia:NintendoPower1988-2004:nintendo_power_issue_128_january_2000:passage-0001` — Nintendo Power Issue 128 (January 2000)
- `normalized_g1_v1:ia:retro-gamer-uk-2019:retro_gamer_uk_199:passage-0013` — Retro Gamer UK 199
- `normalized_g1_v1:ia:retro-gamer-uk-2019:retro_gamer_uk_197:passage-0001` — Retro Gamer UK 197
- `normalized_g1_v1:ia:retro-gamer-uk-2019:retro_gamer_uk_200:passage-0001` — Retro Gamer UK 200
- `normalized_g1_v1:ia:NintendoPower1988-2004:nintendo_power_issue_118_march_1999:passage-0003` — Nintendo Power Issue 118 (March 1999)
- `normalized_g1_v1:ia:retro-gamer-uk-2019:retro_gamer_uk_201:passage-0008` — Retro Gamer UK 201
- `normalized_g1_v1:ia:NintendoPower1988-2004:nintendo_power_issue_040_september_1992:passage-0001` — Nintendo Power Issue 040 (September 1992)
- `normalized_g1_v1:ia:NintendoPower1988-2004:nintendo_power_issue_003_november-december_1988:passage-0001` — Nintendo Power Issue 003 (November-December 1988)
- `normalized_g1_v1:ia:NintendoPower1988-2004:nintendo_power_issue_058_march_1994:passage-0001` — Nintendo Power Issue 058 (March 1994)
- `normalized_g1_v1:ia:electronic-gaming-monthly-issue-157-august-2002:electronic_gaming_monthly_issue_157_august_2002:passage-0012` — Electronic Gaming Monthly Issue 157 (August 2002)
