# Dedup receipt tables v1

## Paths

| artifact | path |
| --- | --- |
| root | /Volumes/NVM/Tensor64-Data/g3_work/root_c2 |
| SHA256SUMS | /Volumes/NVM/Tensor64-Data/g3_work/root_c2.sha256 |

## Root counts

| documents | tokens |
| --- | --- |
| 8,659,790 | 9,541,806,934 |

## Counts by source

| source | documents | tokens |
| --- | --- | --- |
| dclm_edu0 | 934,834 | 1,343,390,300 |
| wikipedia_en0 | 508,979 | 533,372,623 |
| cosmopedia0 | 1,621,184 | 1,401,542,186 |
| fineweb_dedup0 | 5,594,793 | 6,263,501,825 |

## Screened and deduped files

| source | screen_pass | screen_counts_file | deduped_file | screened_kept_docs | deduped_docs | near_dup_dropped | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dclm_edu0 | regular | screened/007_00000.counts.json | final/007_00000.jsonl | 222,422 | 107,749 | 114,472 | 156,988,202 |
| dclm_edu0 | regular | screened/008_00000.counts.json | final/008_00000.jsonl | 221,412 | 104,424 | 116,798 | 149,590,176 |
| dclm_edu0 | regular | screened/009_00000.counts.json | final/009_00000.jsonl | 223,945 | 97,487 | 126,288 | 139,456,062 |
| dclm_edu0 | regular | screened/010_00000.counts.json | final/010_00000.jsonl | 223,397 | 103,607 | 119,620 | 147,670,015 |
| wikipedia_en0 | regular | screened/train-00012-of-00041.counts.json | final/train-00012-of-00041.jsonl | 126,982 | 126,039 | 916 | 110,371,813 |
| cosmopedia0 | regular | screened/train-00017-of-00104.counts.json | final/train-00017-of-00104.jsonl | 351,065 | 335,101 | 15,797 | 292,230,460 |
| cosmopedia0 | regular | screened/train-00022-of-00104.counts.json | final/train-00022-of-00104.jsonl | 350,878 | 331,393 | 19,335 | 287,700,403 |
| wikipedia_en0 | regular | screened/train-00028-of-00041.counts.json | final/train-00028-of-00041.jsonl | 118,954 | 118,335 | 588 | 86,891,130 |
| wikipedia_en0 | regular | screened/train-00033-of-00041.counts.json | final/train-00033-of-00041.jsonl | 124,793 | 124,274 | 477 | 93,687,030 |
| wikipedia_en0 | regular | screened/train-00038-of-00041.counts.json | final/train-00038-of-00041.jsonl | 143,198 | 140,331 | 2,792 | 242,422,650 |
| fineweb_dedup0 | regular | screened/train-00045-of-00234.counts.json | final/train-00045-of-00234.jsonl | 771,688 | 696,417 | 74,813 | 773,790,341 |
| fineweb_dedup0 | regular | screened/train-00055-of-00234.counts.json | final/train-00055-of-00234.jsonl | 770,553 | 704,955 | 65,117 | 793,243,032 |
| fineweb_dedup0 | regular | screened/train-00065-of-00234.counts.json | final/train-00065-of-00234.jsonl | 770,105 | 709,175 | 60,402 | 797,715,377 |
| dclm_edu0 | regular | screened/011_00009.counts.json | final/011_00009.jsonl | 222,214 | 68,871 | 153,227 | 99,026,747 |
| dclm_edu0 | regular | screened/012_00009.counts.json | final/012_00009.jsonl | 225,969 | 79,232 | 146,578 | 114,896,558 |
| dclm_edu0 | regular | screened/013_00009.counts.json | final/013_00009.jsonl | 222,242 | 76,548 | 145,531 | 108,878,159 |
| dclm_edu0 | regular | screened/014_00009.counts.json | final/014_00009.jsonl | 223,542 | 65,987 | 157,419 | 95,368,600 |
| dclm_edu0 | regular | screened/015_00009.counts.json | final/015_00009.jsonl | 220,089 | 61,302 | 158,655 | 87,964,060 |
| dclm_edu0 | regular | screened/016_00009.counts.json | final/016_00009.jsonl | 217,252 | 54,038 | 163,115 | 77,926,562 |
| dclm_edu0 | regular | screened/017_00009.counts.json | final/017_00009.jsonl | 225,305 | 62,350 | 162,838 | 88,267,233 |
| dclm_edu0 | regular | screened/018_00009.counts.json | final/018_00009.jsonl | 220,123 | 53,239 | 166,799 | 77,357,926 |
| cosmopedia0 | regular | screened/train-00034-of-00104.counts.json | final/train-00034-of-00104.jsonl | 351,225 | 324,116 | 26,944 | 279,894,662 |
| cosmopedia0 | regular | screened/train-00044-of-00104.counts.json | final/train-00044-of-00104.jsonl | 351,031 | 317,736 | 33,134 | 273,392,222 |
| cosmopedia0 | regular | screened/train-00054-of-00104.counts.json | final/train-00054-of-00104.jsonl | 350,901 | 312,838 | 37,902 | 268,324,439 |
| fineweb_dedup0 | regular | screened/train-00069-of-00234.counts.json | final/train-00069-of-00234.jsonl | 769,595 | 687,169 | 81,928 | 769,299,767 |
| fineweb_dedup0 | regular | screened/train-00079-of-00234.counts.json | final/train-00079-of-00234.jsonl | 768,121 | 692,550 | 75,026 | 763,782,356 |
| fineweb_dedup0 | regular | screened/train-00089-of-00234.counts.json | final/train-00089-of-00234.jsonl | 767,830 | 696,011 | 71,282 | 772,203,976 |
| fineweb_dedup0 | regular | screened/train-00099-of-00234.counts.json | final/train-00099-of-00234.jsonl | 766,744 | 703,337 | 62,800 | 799,547,338 |
| fineweb_dedup0 | regular | screened/train-00109-of-00234.counts.json | final/train-00109-of-00234.jsonl | 766,468 | 705,179 | 60,724 | 793,919,638 |

## Dedup losses

| pre_dedup_docs | exact_dropped | minhash_dropped | total_dropped | kept_docs |
| --- | --- | --- | --- | --- |
| 11,081,107 | 0 | 2,421,317 | 2,421,317 | 8,659,790 |

## Dedup losses by file

| file | kept | dropped |
| --- | --- | --- |
| 007_00000.jsonl | 107,749 | 114,472 |
| 008_00000.jsonl | 104,424 | 116,798 |
| 009_00000.jsonl | 97,487 | 126,288 |
| 010_00000.jsonl | 103,607 | 119,620 |
| train-00012-of-00041.jsonl | 126,039 | 916 |
| train-00017-of-00104.jsonl | 335,101 | 15,797 |
| train-00022-of-00104.jsonl | 331,393 | 19,335 |
| train-00028-of-00041.jsonl | 118,335 | 588 |
| train-00033-of-00041.jsonl | 124,274 | 477 |
| train-00038-of-00041.jsonl | 140,331 | 2,792 |
| train-00045-of-00234.jsonl | 696,417 | 74,813 |
| train-00055-of-00234.jsonl | 704,955 | 65,117 |
| train-00065-of-00234.jsonl | 709,175 | 60,402 |
| 011_00009.jsonl | 68,871 | 153,227 |
| 012_00009.jsonl | 79,232 | 146,578 |
| 013_00009.jsonl | 76,548 | 145,531 |
| 014_00009.jsonl | 65,987 | 157,419 |
| 015_00009.jsonl | 61,302 | 158,655 |
| 016_00009.jsonl | 54,038 | 163,115 |
| 017_00009.jsonl | 62,350 | 162,838 |
| 018_00009.jsonl | 53,239 | 166,799 |
| train-00034-of-00104.jsonl | 324,116 | 26,944 |
| train-00044-of-00104.jsonl | 317,736 | 33,134 |
| train-00054-of-00104.jsonl | 312,838 | 37,902 |
| train-00069-of-00234.jsonl | 687,169 | 81,928 |
| train-00079-of-00234.jsonl | 692,550 | 75,026 |
| train-00089-of-00234.jsonl | 696,011 | 71,282 |
| train-00099-of-00234.jsonl | 703,337 | 62,800 |
| train-00109-of-00234.jsonl | 705,179 | 60,724 |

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
| HITS_FLAGGED | 29 | 0 | 0 | 0 | 29 | 0 | 0 |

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
