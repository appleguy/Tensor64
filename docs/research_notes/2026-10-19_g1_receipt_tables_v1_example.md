# Dedup receipt tables v1

## Paths

| artifact | path |
| --- | --- |
| root | /Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018 |
| SHA256SUMS | /Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018/SHA256SUMS.txt |

## Root counts

| documents | tokens |
| --- | --- |
| 4,001,395 | 4,594,601,985 |

## Counts by source

| source | documents | tokens |
| --- | --- | --- |
| fineweb_dedup0 | 1,737,475 | 1,846,480,730 |
| dclm_edu0 | 1,232,876 | 1,745,680,561 |
| cosmopedia0 | 516,657 | 451,569,794 |
| wikipedia_en0 | 514,387 | 550,870,900 |

## Screened and deduped files

| source | screen_pass | screen_counts_file | deduped_file | screened_kept_docs | deduped_docs | near_dup_dropped | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dclm_edu0 | regular | screened/000_00000_existing.counts.json | final/000_00000_existing.jsonl | 71,718 | 69,829 | 1,889 | 105,758,968 |
| fineweb_dedup0 | regular | screened/train-00000-of-00234_existing.counts.json | final/train-00000-of-00234_existing.jsonl | 238,681 | 223,690 | 14,991 | 266,277,282 |
| cosmopedia0 | regular | screened/train-00000-of-00104_existing.counts.json | final/train-00000-of-00104_existing.jsonl | 233,699 | 205,273 | 28,426 | 180,691,161 |
| wikipedia_en0 | regular | screened/train-00000-of-00041.counts.json | final/train-00000-of-00041.jsonl | 141,997 | 125,938 | 16,059 | 170,547,036 |
| dclm_edu0 | regular | screened/000_00000.counts.json | final/000_00000.jsonl | 149,010 | 130,683 | 18,327 | 187,631,485 |
| dclm_edu0 | persona_only | screened/000_00000_persona.counts.json | final/000_00000_persona.jsonl | 295 | 253 | 42 | 841,031 |
| dclm_edu0 | regular | screened/000_00001.counts.json | final/000_00001.jsonl | 224,423 | 191,553 | 32,870 | 271,911,985 |
| dclm_edu0 | regular | screened/000_00002.counts.json | final/000_00002.jsonl | 218,021 | 177,139 | 40,882 | 255,154,367 |
| dclm_edu0 | regular | screened/000_00003.counts.json | final/000_00003.jsonl | 221,182 | 174,220 | 46,962 | 247,016,394 |
| dclm_edu0 | regular | screened/000_00004.counts.json | final/000_00004.jsonl | 220,161 | 169,281 | 50,880 | 235,449,081 |
| dclm_edu0 | regular | screened/000_00005.counts.json | final/000_00005.jsonl | 220,047 | 164,428 | 55,619 | 225,624,708 |
| dclm_edu0 | regular | screened/000_00006.counts.json | final/000_00006.jsonl | 219,140 | 155,490 | 63,650 | 216,292,542 |
| fineweb_dedup0 | regular | screened/train-00000-of-00234.counts.json | final/train-00000-of-00234.jsonl | 533,288 | 404,754 | 128,534 | 423,943,793 |
| fineweb_dedup0 | persona_only | screened/train-00000-of-00234_persona.counts.json | final/train-00000-of-00234_persona.jsonl | 826 | 564 | 262 | 1,526,571 |
| fineweb_dedup0 | regular | screened/train-00001-of-00234.counts.json | final/train-00001-of-00234.jsonl | 773,185 | 565,583 | 207,602 | 601,960,437 |
| fineweb_dedup0 | persona_only | screened/train-00001-of-00234_persona.counts.json | final/train-00001-of-00234_persona.jsonl | 1,497 | 965 | 532 | 2,286,500 |
| fineweb_dedup0 | regular | screened/train-00002-of-00234.counts.json | final/train-00002-of-00234.jsonl | 771,424 | 541,162 | 230,262 | 548,449,081 |
| fineweb_dedup0 | persona_only | screened/train-00002-of-00234_persona.counts.json | final/train-00002-of-00234_persona.jsonl | 1,225 | 757 | 468 | 2,037,066 |
| cosmopedia0 | regular | screened/train-00000-of-00104.counts.json | final/train-00000-of-00104.jsonl | 116,930 | 79,739 | 37,191 | 69,386,585 |
| cosmopedia0 | persona_only | screened/train-00000-of-00104_persona.counts.json | final/train-00000-of-00104_persona.jsonl | 112 | 76 | 36 | 64,248 |
| cosmopedia0 | regular | screened/train-00001-of-00104.counts.json | final/train-00001-of-00104.jsonl | 350,289 | 231,569 | 118,720 | 201,427,800 |
| wikipedia_en0 | regular | screened/train-00001-of-00041.counts.json | final/train-00001-of-00041.jsonl | 141,000 | 99,255 | 41,745 | 102,487,568 |
| wikipedia_en0 | regular | screened/train-00002-of-00041.counts.json | final/train-00002-of-00041.jsonl | 140,664 | 97,762 | 42,902 | 95,603,420 |
| wikipedia_en0 | regular | screened/train-00003-of-00041.counts.json | final/train-00003-of-00041.jsonl | 140,255 | 97,442 | 42,813 | 94,882,830 |
| wikipedia_en0 | regular | screened/train-00004-of-00041.counts.json | final/train-00004-of-00041.jsonl | 137,288 | 93,990 | 43,298 | 87,350,046 |

## Dedup losses

| pre_dedup_docs | exact_dropped | minhash_dropped | total_dropped | kept_docs |
| --- | --- | --- | --- | --- |
| 5,266,357 | 0 | 1,264,962 | 1,264,962 | 4,001,395 |

## Dedup losses by file

| file | kept | dropped |
| --- | --- | --- |
| 000_00000_existing.jsonl | 69,829 | 1,889 |
| train-00000-of-00234_existing.jsonl | 223,690 | 14,991 |
| train-00000-of-00104_existing.jsonl | 205,273 | 28,426 |
| train-00000-of-00041.jsonl | 125,938 | 16,059 |
| 000_00000.jsonl | 130,683 | 18,327 |
| 000_00000_persona.jsonl | 253 | 42 |
| 000_00001.jsonl | 191,553 | 32,870 |
| 000_00002.jsonl | 177,139 | 40,882 |
| 000_00003.jsonl | 174,220 | 46,962 |
| 000_00004.jsonl | 169,281 | 50,880 |
| 000_00005.jsonl | 164,428 | 55,619 |
| 000_00006.jsonl | 155,490 | 63,650 |
| train-00000-of-00234.jsonl | 404,754 | 128,534 |
| train-00000-of-00234_persona.jsonl | 564 | 262 |
| train-00001-of-00234.jsonl | 565,583 | 207,602 |
| train-00001-of-00234_persona.jsonl | 965 | 532 |
| train-00002-of-00234.jsonl | 541,162 | 230,262 |
| train-00002-of-00234_persona.jsonl | 757 | 468 |
| train-00000-of-00104.jsonl | 79,739 | 37,191 |
| train-00000-of-00104_persona.jsonl | 76 | 36 |
| train-00001-of-00104.jsonl | 231,569 | 118,720 |
| train-00001-of-00041.jsonl | 99,255 | 41,745 |
| train-00002-of-00041.jsonl | 97,762 | 42,902 |
| train-00003-of-00041.jsonl | 97,442 | 42,813 |
| train-00004-of-00041.jsonl | 93,990 | 43,298 |

## Filter counts by source and pass

| source | pass | screened_file_count | examined | kept | below_edu_threshold | policy_excluded | reason:code_or_markup | reason:code_topic_lexicon | reason:low_english_function_words | reason:math_arithmetic_expressions | reason:math_latex_or_symbols | reason:math_lexicon_broad | reason:math_lexicon_strict | reason:non_english | reason:non_english_accent_density |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fineweb_dedup0 | regular | 4 | 2,438,052 | 2,316,578 | 0 | 114,326 | 9,000 | 12,377 | 786 | 26,572 | 6,682 | 486 | 72,149 | 1,288 | 655 |
| fineweb_dedup0 | persona_only | 3 | 2,187,552 | 3,548 | 0 | 213 | 57 | 27 | 0 | 54 | 23 | 0 | 86 | 0 | 1 |
| dclm_edu0 | regular | 8 | 1,707,367 | 1,543,702 | 3,725,633 | 155,795 | 53,178 | 30,923 | 887 | 43,990 | 28,702 | 915 | 64,918 | 1,728 | 963 |
| dclm_edu0 | persona_only | 1 | 164,464 | 295 | 360,436 | 56 | 33 | 14 | 0 | 13 | 11 | 0 | 10 | 0 | 0 |
| cosmopedia0 | regular | 3 | 752,578 | 700,918 | 0 | 49,864 | 28,727 | 23,319 | 93 | 11,907 | 11,884 | 1,313 | 25,170 | 91 | 29 |
| cosmopedia0 | persona_only | 1 | 125,789 | 112 | 0 | 26 | 24 | 18 | 0 | 3 | 10 | 2 | 4 | 0 | 0 |
| wikipedia_en0 | regular | 5 | 781,445 | 701,204 | 0 | 31,788 | 1,353 | 1,339 | 14,902 | 5,804 | 952 | 72 | 7,962 | 1,119 | 435 |

## Locked eval

| result | documents_flagged | train_documents_flagged | val_documents_flagged | exact_occurrences | distinct_hit_sha256 | prompt_count | unique_encoded_variants |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HITS_FLAGGED | 24 | 24 | 0 | 27 | 24 | 48 | 288 |
