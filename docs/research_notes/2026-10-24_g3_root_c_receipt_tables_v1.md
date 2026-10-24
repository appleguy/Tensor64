# Dedup receipt tables v1

## Paths

| artifact | path |
| --- | --- |
| root | /Volumes/NVM/Tensor64-Data/g3_work/root_c |
| SHA256SUMS | /Volumes/NVM/Tensor64-Data/g3_work/root_c.sha256 |

## Root counts

| documents | tokens |
| --- | --- |
| 8,662,761 | 9,552,223,522 |

## Counts by source

| source | documents | tokens |
| --- | --- | --- |
| dclm_edu0 | 935,513 | 1,346,328,349 |
| wikipedia_en0 | 509,092 | 533,625,647 |
| cosmopedia0 | 1,621,271 | 1,401,640,072 |
| fineweb_dedup0 | 5,596,885 | 6,270,629,454 |

## Screened and deduped files

| source | screen_pass | screen_counts_file | deduped_file | screened_kept_docs | deduped_docs | near_dup_dropped | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dclm_edu0 | regular | screened/007_00000.counts.json | final/007_00000.jsonl | 222,422 | 107,827 | 114,595 | 157,280,091 |
| dclm_edu0 | regular | screened/008_00000.counts.json | final/008_00000.jsonl | 221,412 | 104,498 | 116,914 | 149,916,237 |
| dclm_edu0 | regular | screened/009_00000.counts.json | final/009_00000.jsonl | 223,945 | 97,554 | 126,391 | 139,737,047 |
| dclm_edu0 | regular | screened/010_00000.counts.json | final/010_00000.jsonl | 223,397 | 103,676 | 119,721 | 147,918,425 |
| wikipedia_en0 | regular | screened/train-00012-of-00041.counts.json | final/train-00012-of-00041.jsonl | 126,982 | 126,055 | 927 | 110,413,119 |
| cosmopedia0 | regular | screened/train-00017-of-00104.counts.json | final/train-00017-of-00104.jsonl | 351,065 | 335,120 | 15,945 | 292,251,388 |
| cosmopedia0 | regular | screened/train-00022-of-00104.counts.json | final/train-00022-of-00104.jsonl | 350,878 | 331,407 | 19,471 | 287,717,752 |
| wikipedia_en0 | regular | screened/train-00028-of-00041.counts.json | final/train-00028-of-00041.jsonl | 118,954 | 118,356 | 598 | 86,923,927 |
| wikipedia_en0 | regular | screened/train-00033-of-00041.counts.json | final/train-00033-of-00041.jsonl | 124,793 | 124,310 | 483 | 93,736,221 |
| wikipedia_en0 | regular | screened/train-00038-of-00041.counts.json | final/train-00038-of-00041.jsonl | 143,198 | 140,371 | 2,827 | 242,552,380 |
| fineweb_dedup0 | regular | screened/train-00045-of-00234.counts.json | final/train-00045-of-00234.jsonl | 771,688 | 696,631 | 75,057 | 774,557,907 |
| fineweb_dedup0 | regular | screened/train-00055-of-00234.counts.json | final/train-00055-of-00234.jsonl | 770,553 | 705,189 | 65,364 | 794,016,037 |
| fineweb_dedup0 | regular | screened/train-00065-of-00234.counts.json | final/train-00065-of-00234.jsonl | 770,105 | 709,427 | 60,678 | 798,530,330 |
| dclm_edu0 | regular | screened/011_00009.counts.json | final/011_00009.jsonl | 222,214 | 68,917 | 153,297 | 99,233,145 |
| dclm_edu0 | regular | screened/012_00009.counts.json | final/012_00009.jsonl | 225,969 | 79,290 | 146,679 | 115,191,762 |
| dclm_edu0 | regular | screened/013_00009.counts.json | final/013_00009.jsonl | 222,242 | 76,626 | 145,616 | 109,150,848 |
| dclm_edu0 | regular | screened/014_00009.counts.json | final/014_00009.jsonl | 223,542 | 66,045 | 157,497 | 95,619,741 |
| dclm_edu0 | regular | screened/015_00009.counts.json | final/015_00009.jsonl | 220,089 | 61,354 | 158,735 | 88,212,650 |
| dclm_edu0 | regular | screened/016_00009.counts.json | final/016_00009.jsonl | 217,252 | 54,069 | 163,183 | 78,044,534 |
| dclm_edu0 | regular | screened/017_00009.counts.json | final/017_00009.jsonl | 225,305 | 62,390 | 162,915 | 88,498,325 |
| dclm_edu0 | regular | screened/018_00009.counts.json | final/018_00009.jsonl | 220,123 | 53,267 | 166,856 | 77,525,544 |
| cosmopedia0 | regular | screened/train-00034-of-00104.counts.json | final/train-00034-of-00104.jsonl | 351,225 | 324,134 | 27,091 | 279,915,223 |
| cosmopedia0 | regular | screened/train-00044-of-00104.counts.json | final/train-00044-of-00104.jsonl | 351,031 | 317,754 | 33,277 | 273,413,750 |
| cosmopedia0 | regular | screened/train-00054-of-00104.counts.json | final/train-00054-of-00104.jsonl | 350,901 | 312,856 | 38,045 | 268,341,959 |
| fineweb_dedup0 | regular | screened/train-00069-of-00234.counts.json | final/train-00069-of-00234.jsonl | 769,595 | 687,414 | 82,181 | 770,091,698 |
| fineweb_dedup0 | regular | screened/train-00079-of-00234.counts.json | final/train-00079-of-00234.jsonl | 768,121 | 692,825 | 75,296 | 764,675,727 |
| fineweb_dedup0 | regular | screened/train-00089-of-00234.counts.json | final/train-00089-of-00234.jsonl | 767,830 | 696,281 | 71,549 | 773,144,254 |
| fineweb_dedup0 | regular | screened/train-00099-of-00234.counts.json | final/train-00099-of-00234.jsonl | 766,744 | 703,648 | 63,096 | 800,734,303 |
| fineweb_dedup0 | regular | screened/train-00109-of-00234.counts.json | final/train-00109-of-00234.jsonl | 766,468 | 705,470 | 60,998 | 794,879,198 |

## Dedup losses

| pre_dedup_docs | exact_dropped | minhash_dropped | total_dropped | kept_docs |
| --- | --- | --- | --- | --- |
| 11,088,043 | 0 | 2,425,282 | 2,425,282 | 8,662,761 |

## Dedup losses by file

| file | kept | dropped |
| --- | --- | --- |
| 007_00000.jsonl | 107,827 | 114,595 |
| 008_00000.jsonl | 104,498 | 116,914 |
| 009_00000.jsonl | 97,554 | 126,391 |
| 010_00000.jsonl | 103,676 | 119,721 |
| train-00012-of-00041.jsonl | 126,055 | 927 |
| train-00017-of-00104.jsonl | 335,120 | 15,945 |
| train-00022-of-00104.jsonl | 331,407 | 19,471 |
| train-00028-of-00041.jsonl | 118,356 | 598 |
| train-00033-of-00041.jsonl | 124,310 | 483 |
| train-00038-of-00041.jsonl | 140,371 | 2,827 |
| train-00045-of-00234.jsonl | 696,631 | 75,057 |
| train-00055-of-00234.jsonl | 705,189 | 65,364 |
| train-00065-of-00234.jsonl | 709,427 | 60,678 |
| 011_00009.jsonl | 68,917 | 153,297 |
| 012_00009.jsonl | 79,290 | 146,679 |
| 013_00009.jsonl | 76,626 | 145,616 |
| 014_00009.jsonl | 66,045 | 157,497 |
| 015_00009.jsonl | 61,354 | 158,735 |
| 016_00009.jsonl | 54,069 | 163,183 |
| 017_00009.jsonl | 62,390 | 162,915 |
| 018_00009.jsonl | 53,267 | 166,856 |
| train-00034-of-00104.jsonl | 324,134 | 27,091 |
| train-00044-of-00104.jsonl | 317,754 | 33,277 |
| train-00054-of-00104.jsonl | 312,856 | 38,045 |
| train-00069-of-00234.jsonl | 687,414 | 82,181 |
| train-00079-of-00234.jsonl | 692,825 | 75,296 |
| train-00089-of-00234.jsonl | 696,281 | 71,549 |
| train-00099-of-00234.jsonl | 703,648 | 63,096 |
| train-00109-of-00234.jsonl | 705,470 | 60,998 |

## Filter counts by source and pass

| source | pass | screened_file_count | examined | kept | below_edu_threshold | policy_excluded | reason:code_or_markup | reason:code_topic_lexicon | reason:low_english_function_words | reason:math_arithmetic_expressions | reason:math_latex_or_symbols | reason:math_lexicon_broad | reason:math_lexicon_strict | reason:non_english | reason:non_english_accent_density |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dclm_edu0 | regular | 12 | 2,941,791 | 2,667,912 | 6,413,209 | 266,320 | 89,813 | 52,742 | 1,432 | 75,119 | 48,330 | 1,536 | 111,082 | 3,207 | 1,693 |
| wikipedia_en0 | regular | 4 | 625,152 | 513,927 | 0 | 27,425 | 1,291 | 836 | 15,414 | 4,712 | 541 | 49 | 5,231 | 893 | 432 |
| cosmopedia0 | regular | 5 | 1,881,444 | 1,755,100 | 0 | 124,471 | 71,784 | 57,875 | 285 | 29,692 | 29,302 | 3,240 | 62,405 | 220 | 85 |
| fineweb_dedup0 | regular | 8 | 6,501,472 | 6,151,104 | 0 | 340,697 | 23,608 | 36,928 | 3,265 | 81,626 | 20,007 | 1,303 | 211,820 | 5,755 | 2,649 |

## Locked eval

| result | documents_flagged | train_documents_flagged | val_documents_flagged | exact_occurrences | distinct_hit_sha256 | prompt_count | unique_encoded_variants |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HITS_FLAGGED | 29 | 29 | 0 | 30 | 29 | 48 | 288 |

## Stage timings

| stage | seconds |
| --- | --- |
| pass_a_s | 1 |
| exact_s | 9 |
| verify_s | 7 |
| lsh_s | 9 |
| manifest_s | 12 |
| write_s | 300 |
| total_s | 337 |

## Verify-Jaccard histogram

| jaccard_bin | all | unflagged |
| --- | --- | --- |
| [0, 0.1) | 1,783 | 1,783 |
| [0.1, 0.3) | 12,822 | 12,822 |
| [0.3, 0.5) | 329,686 | 329,686 |
| [0.5, 0.6) | 471,926 | 471,926 |
| [0.6, 0.7) | 1,214,572 | 1,214,572 |
| [0.7, 1.01] | 18,581,478 | 0 |

## Dedup metrics

| metric | value |
| --- | --- |
| scratch_bytes | 19,797,014,250 |
| unflagged_by_verify | 2,030,789 |
| fp_sample_n | 50 |
| fp_sample_below_0.7 | 0 |
