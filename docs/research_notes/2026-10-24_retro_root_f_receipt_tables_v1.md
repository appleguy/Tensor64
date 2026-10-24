# Dedup receipt tables v1

## Paths

| artifact | path |
| --- | --- |
| root | /Volumes/NVM/Tensor64-Data/retro_work/root_f |
| SHA256SUMS | /Volumes/NVM/Tensor64-Data/retro_work/root_f.sha256 |

## Root counts

| documents | tokens |
| --- | --- |
| 129,287 | 424,374,371 |

## Counts by source

| source | documents | tokens |
| --- | --- | --- |
| retro_gamefaqs | 45,619 | 190,738,252 |
| retro_textfiles | 49,235 | 193,987,632 |
| retro_strategywiki | 33,869 | 36,602,902 |
| retro_ia | 564 | 3,045,585 |

## Screened and deduped files

| source | screen_pass | screen_counts_file | deduped_file | screened_kept_docs | deduped_docs | dedup_dropped | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| retro_ia | regular | screened/Computer_Gaming_World_Issue_131.counts.json | final/Computer_Gaming_World_Issue_131.jsonl | 15 | 15 | 0 | 99,201 |
| retro_ia | regular | screened/GamePro_Issue_085_August_1996.counts.json | final/GamePro_Issue_085_August_1996.jsonl | 8 | 8 | 0 | 49,356 |
| retro_ia | regular | screened/NintendoPower1988-2004.counts.json | final/NintendoPower1988-2004.jsonl | 154 | 154 | 0 | 596,661 |
| retro_ia | regular | screened/Nintendo_Ultra64_Programming_Manual.counts.json | final/Nintendo_Ultra64_Programming_Manual.jsonl | 12 | 12 | 0 | 83,871 |
| retro_ia | regular | screened/Official_Sega_Saturn_Magazine_034.counts.json | final/Official_Sega_Saturn_Magazine_034.jsonl | 11 | 11 | 0 | 64,944 |
| retro_ia | regular | screened/Sega_Visions_Issue_23_February-March_1995.counts.json | final/Sega_Visions_Issue_23_February-March_1995.jsonl | 5 | 5 | 0 | 27,090 |
| retro_ia | regular | screened/Ultra-Game-Players-1997-01.counts.json | final/Ultra-Game-Players-1997-01.jsonl | 8 | 8 | 0 | 49,634 |
| retro_ia | regular | screened/byte-magazine-1982-09-rescan.counts.json | final/byte-magazine-1982-09-rescan.jsonl | 71 | 71 | 0 | 468,218 |
| retro_ia | regular | screened/compute_0001_fal79.counts.json | final/compute_0001_fal79.jsonl | 12 | 12 | 0 | 73,377 |
| retro_ia | regular | screened/creativecomputing-1978-11.counts.json | final/creativecomputing-1978-11.jsonl | 24 | 24 | 0 | 148,619 |
| retro_ia | regular | screened/diddy-kong-racing-n64-manual-nus-ndye-usa.counts.json | final/diddy-kong-racing-n64-manual-nus-ndye-usa.jsonl | 2 | 2 | 0 | 9,999 |
| retro_ia | regular | screened/diddy-kong-racing-nintendo-players-guide_202603.counts.json | final/diddy-kong-racing-nintendo-players-guide_202603.jsonl | 9 | 9 | 0 | 46,817 |
| retro_ia | regular | screened/electronic-gaming-monthly-issue-157-august-2002.counts.json | final/electronic-gaming-monthly-issue-157-august-2002.jsonl | 15 | 15 | 0 | 91,993 |
| retro_ia | regular | screened/game-informer-issue-18-september-october-1994.counts.json | final/game-informer-issue-18-september-october-1994.jsonl | 6 | 6 | 0 | 40,261 |
| retro_ia | regular | screened/game-players-issue-69-vol.-8-no.-3-march-1995.counts.json | final/game-players-issue-69-vol.-8-no.-3-march-1995.jsonl | 10 | 10 | 0 | 63,855 |
| retro_gamefaqs | regular | screened/gamefaqs.counts.json | final/gamefaqs.jsonl | 164,191 | 45,619 | 118,572 | 190,738,252 |
| retro_ia | regular | screened/official-us-play-station-ziff-davis-us-1999-02.counts.json | final/official-us-play-station-ziff-davis-us-1999-02.jsonl | 11 | 11 | 0 | 66,388 |
| retro_ia | regular | screened/retro-gamer-uk-2019.counts.json | final/retro-gamer-uk-2019.jsonl | 183 | 183 | 0 | 1,022,402 |
| retro_strategywiki | regular | screened/strategywiki.counts.json | final/strategywiki.jsonl | 34,030 | 33,869 | 161 | 36,602,902 |
| retro_ia | regular | screened/super-mario-64-official-players-guide.counts.json | final/super-mario-64-official-players-guide.jsonl | 8 | 8 | 0 | 42,899 |
| retro_textfiles | regular | screened/textfiles.counts.json | final/textfiles.jsonl | 53,125 | 49,235 | 3,890 | 193,987,632 |

## Dedup losses

| pre_dedup_docs | exact_dropped | minhash_dropped | total_dropped | kept_docs |
| --- | --- | --- | --- | --- |
| 251,910 | 119,480 | 3,143 | 122,623 | 129,287 |

## Dedup losses by file

| file | kept | dropped |
| --- | --- | --- |
| Computer_Gaming_World_Issue_131.jsonl | 15 | 0 |
| GamePro_Issue_085_August_1996.jsonl | 8 | 0 |
| NintendoPower1988-2004.jsonl | 154 | 0 |
| Nintendo_Ultra64_Programming_Manual.jsonl | 12 | 0 |
| Official_Sega_Saturn_Magazine_034.jsonl | 11 | 0 |
| Sega_Visions_Issue_23_February-March_1995.jsonl | 5 | 0 |
| Ultra-Game-Players-1997-01.jsonl | 8 | 0 |
| byte-magazine-1982-09-rescan.jsonl | 71 | 0 |
| compute_0001_fal79.jsonl | 12 | 0 |
| creativecomputing-1978-11.jsonl | 24 | 0 |
| diddy-kong-racing-n64-manual-nus-ndye-usa.jsonl | 2 | 0 |
| diddy-kong-racing-nintendo-players-guide_202603.jsonl | 9 | 0 |
| electronic-gaming-monthly-issue-157-august-2002.jsonl | 15 | 0 |
| game-informer-issue-18-september-october-1994.jsonl | 6 | 0 |
| game-players-issue-69-vol.-8-no.-3-march-1995.jsonl | 10 | 0 |
| gamefaqs.jsonl | 45,619 | 118,572 |
| official-us-play-station-ziff-davis-us-1999-02.jsonl | 11 | 0 |
| retro-gamer-uk-2019.jsonl | 183 | 0 |
| strategywiki.jsonl | 33,869 | 161 |
| super-mario-64-official-players-guide.jsonl | 8 | 0 |
| textfiles.jsonl | 49,235 | 3,890 |

## Filter counts by source and pass

| source | pass | screened_file_count | examined | kept | below_edu_threshold | policy_excluded | reason:code_or_markup | reason:code_topic_lexicon | reason:leak_or_foreign_script_filter | reason:low_english_function_words | reason:math_arithmetic_expressions | reason:math_latex_or_symbols | reason:math_lexicon_broad | reason:math_lexicon_strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retro_gamefaqs | regular | 1 | 166,003 | 164,191 | 0 | 1,812 | 0 | 0 | 1,812 | 0 | 0 | 0 | 0 | 0 |
| retro_textfiles | regular | 1 | 53,809 | 53,125 | 0 | 684 | 0 | 0 | 684 | 0 | 0 | 0 | 0 | 0 |
| retro_strategywiki | regular | 1 | 34,065 | 34,030 | 0 | 35 | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0 |
| retro_ia | regular | 18 | 744 | 564 | 0 | 180 | 39 | 5 | 26 | 7 | 53 | 69 | 2 | 2 |

## Locked eval

| result | documents_flagged | train_documents_flagged | val_documents_flagged | exact_occurrences | distinct_hit_sha256 | prompt_count | unique_encoded_variants |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Stage timings

| stage | seconds |
| --- | --- |
| pass_a_s | 0 |
| exact_s | 0 |
| verify_s | 0 |
| lsh_s | 0 |
| manifest_s | 0 |
| write_s | 3 |
| total_s | 4 |

## Verify-Jaccard histogram

| jaccard_bin | all | unflagged |
| --- | --- | --- |
| [0, 0.1) | 0 | 0 |
| [0.1, 0.3) | 3 | 3 |
| [0.3, 0.5) | 54 | 54 |
| [0.5, 0.6) | 98 | 98 |
| [0.6, 0.7) | 326 | 326 |
| [0.7, 1.01] | 3,143 | 0 |

## Dedup metrics

| metric | value |
| --- | --- |
| scratch_bytes | 32,259,894 |
| unflagged_by_verify | 481 |
| fp_sample_n | 50 |
| fp_sample_below_0.7 | 0 |
