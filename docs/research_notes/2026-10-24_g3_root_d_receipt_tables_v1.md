# Dedup receipt tables v1

## Paths

| artifact | path |
| --- | --- |
| root | /Volumes/NVM/Tensor64-Data/g3_work/root_d |
| SHA256SUMS | /Volumes/NVM/Tensor64-Data/g3_work/root_d.sha256 |

## Root counts

| documents | tokens |
| --- | --- |
| 13,885,522 | 15,843,776,954 |

## Counts by source

| source | documents | tokens |
| --- | --- | --- |
| dclm_edu0 | 1,379,240 | 1,971,769,269 |
| wikipedia_en0 | 0 | 0 |
| cosmopedia0 | 0 | 0 |
| fineweb_dedup0 | 12,506,282 | 13,872,007,685 |

## Screened and deduped files

| source | screen_pass | screen_counts_file | deduped_file | screened_kept_docs | deduped_docs | near_dup_dropped | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dclm_edu0 | regular | screened/007_00006.counts.json | final/007_00006.jsonl | 217,916 | 88,752 | 129,164 | 127,078,962 |
| dclm_edu0 | regular | screened/008_00003.counts.json | final/008_00003.jsonl | 226,489 | 106,615 | 119,874 | 151,259,273 |
| dclm_edu0 | regular | screened/008_00009.counts.json | final/008_00009.jsonl | 218,953 | 100,040 | 118,913 | 139,871,796 |
| dclm_edu0 | regular | screened/009_00006.counts.json | final/009_00006.jsonl | 224,088 | 92,157 | 131,931 | 130,504,930 |
| dclm_edu0 | regular | screened/010_00003.counts.json | final/010_00003.jsonl | 217,886 | 79,175 | 138,711 | 112,502,726 |
| dclm_edu0 | regular | screened/010_00009.counts.json | final/010_00009.jsonl | 224,755 | 96,283 | 128,472 | 135,342,161 |
| dclm_edu0 | regular | screened/011_00005.counts.json | final/011_00005.jsonl | 221,168 | 71,165 | 150,003 | 102,645,407 |
| dclm_edu0 | regular | screened/012_00002.counts.json | final/012_00002.jsonl | 220,241 | 78,829 | 141,412 | 114,187,224 |
| dclm_edu0 | regular | screened/012_00008.counts.json | final/012_00008.jsonl | 224,227 | 73,357 | 150,870 | 106,524,436 |
| dclm_edu0 | regular | screened/013_00005.counts.json | final/013_00005.jsonl | 222,193 | 74,137 | 148,056 | 106,648,148 |
| dclm_edu0 | regular | screened/014_00002.counts.json | final/014_00002.jsonl | 227,668 | 80,395 | 147,273 | 114,468,333 |
| dclm_edu0 | regular | screened/014_00008.counts.json | final/014_00008.jsonl | 221,474 | 68,560 | 152,914 | 99,761,540 |
| dclm_edu0 | regular | screened/015_00005.counts.json | final/015_00005.jsonl | 228,061 | 58,933 | 169,128 | 84,040,558 |
| dclm_edu0 | regular | screened/016_00002.counts.json | final/016_00002.jsonl | 222,180 | 65,521 | 156,659 | 93,039,934 |
| dclm_edu0 | regular | screened/016_00008.counts.json | final/016_00008.jsonl | 221,347 | 57,245 | 164,102 | 81,961,396 |
| dclm_edu0 | regular | screened/017_00005.counts.json | final/017_00005.jsonl | 226,412 | 66,276 | 160,136 | 94,365,976 |
| dclm_edu0 | regular | screened/018_00002.counts.json | final/018_00002.jsonl | 223,564 | 66,746 | 156,818 | 96,768,640 |
| dclm_edu0 | regular | screened/018_00008.counts.json | final/018_00008.jsonl | 221,509 | 55,054 | 166,455 | 80,797,829 |
| fineweb_dedup0 | regular | screened/train-00031-of-00234.counts.json | final/train-00031-of-00234.jsonl | 772,147 | 688,022 | 84,125 | 774,207,687 |
| fineweb_dedup0 | regular | screened/train-00035-of-00234.counts.json | final/train-00035-of-00234.jsonl | 771,879 | 688,001 | 83,878 | 760,726,830 |
| fineweb_dedup0 | regular | screened/train-00039-of-00234.counts.json | final/train-00039-of-00234.jsonl | 771,842 | 691,426 | 80,416 | 765,421,441 |
| fineweb_dedup0 | regular | screened/train-00043-of-00234.counts.json | final/train-00043-of-00234.jsonl | 771,633 | 695,046 | 76,587 | 772,933,280 |
| fineweb_dedup0 | regular | screened/train-00048-of-00234.counts.json | final/train-00048-of-00234.jsonl | 771,574 | 694,594 | 76,980 | 766,979,848 |
| fineweb_dedup0 | regular | screened/train-00052-of-00234.counts.json | final/train-00052-of-00234.jsonl | 770,009 | 700,774 | 69,235 | 781,296,682 |
| fineweb_dedup0 | regular | screened/train-00057-of-00234.counts.json | final/train-00057-of-00234.jsonl | 770,091 | 704,142 | 65,949 | 783,672,863 |
| fineweb_dedup0 | regular | screened/train-00061-of-00234.counts.json | final/train-00061-of-00234.jsonl | 769,482 | 702,413 | 67,069 | 767,028,225 |
| fineweb_dedup0 | regular | screened/train-00066-of-00234.counts.json | final/train-00066-of-00234.jsonl | 769,486 | 680,408 | 89,078 | 740,334,359 |
| fineweb_dedup0 | regular | screened/train-00071-of-00234.counts.json | final/train-00071-of-00234.jsonl | 769,495 | 687,670 | 81,825 | 769,437,304 |
| fineweb_dedup0 | regular | screened/train-00075-of-00234.counts.json | final/train-00075-of-00234.jsonl | 769,387 | 686,784 | 82,603 | 750,382,467 |
| fineweb_dedup0 | regular | screened/train-00080-of-00234.counts.json | final/train-00080-of-00234.jsonl | 768,067 | 692,865 | 75,202 | 770,148,740 |
| fineweb_dedup0 | regular | screened/train-00084-of-00234.counts.json | final/train-00084-of-00234.jsonl | 768,696 | 694,545 | 74,151 | 774,474,759 |
| fineweb_dedup0 | regular | screened/train-00088-of-00234.counts.json | final/train-00088-of-00234.jsonl | 767,442 | 695,472 | 71,970 | 774,954,134 |
| fineweb_dedup0 | regular | screened/train-00093-of-00234.counts.json | final/train-00093-of-00234.jsonl | 767,406 | 695,456 | 71,950 | 771,466,311 |
| fineweb_dedup0 | regular | screened/train-00097-of-00234.counts.json | final/train-00097-of-00234.jsonl | 766,771 | 702,713 | 64,058 | 787,000,084 |
| fineweb_dedup0 | regular | screened/train-00102-of-00234.counts.json | final/train-00102-of-00234.jsonl | 766,400 | 702,519 | 63,881 | 779,895,384 |
| fineweb_dedup0 | regular | screened/train-00106-of-00234.counts.json | final/train-00106-of-00234.jsonl | 766,218 | 703,432 | 62,786 | 781,647,287 |

## Dedup losses

| pre_dedup_docs | exact_dropped | minhash_dropped | total_dropped | kept_docs |
| --- | --- | --- | --- | --- |
| 17,858,156 | 0 | 3,972,634 | 3,972,634 | 13,885,522 |

## Dedup losses by file

| file | kept | dropped |
| --- | --- | --- |
| 007_00006.jsonl | 88,752 | 129,164 |
| 008_00003.jsonl | 106,615 | 119,874 |
| 008_00009.jsonl | 100,040 | 118,913 |
| 009_00006.jsonl | 92,157 | 131,931 |
| 010_00003.jsonl | 79,175 | 138,711 |
| 010_00009.jsonl | 96,283 | 128,472 |
| 011_00005.jsonl | 71,165 | 150,003 |
| 012_00002.jsonl | 78,829 | 141,412 |
| 012_00008.jsonl | 73,357 | 150,870 |
| 013_00005.jsonl | 74,137 | 148,056 |
| 014_00002.jsonl | 80,395 | 147,273 |
| 014_00008.jsonl | 68,560 | 152,914 |
| 015_00005.jsonl | 58,933 | 169,128 |
| 016_00002.jsonl | 65,521 | 156,659 |
| 016_00008.jsonl | 57,245 | 164,102 |
| 017_00005.jsonl | 66,276 | 160,136 |
| 018_00002.jsonl | 66,746 | 156,818 |
| 018_00008.jsonl | 55,054 | 166,455 |
| train-00031-of-00234.jsonl | 688,022 | 84,125 |
| train-00035-of-00234.jsonl | 688,001 | 83,878 |
| train-00039-of-00234.jsonl | 691,426 | 80,416 |
| train-00043-of-00234.jsonl | 695,046 | 76,587 |
| train-00048-of-00234.jsonl | 694,594 | 76,980 |
| train-00052-of-00234.jsonl | 700,774 | 69,235 |
| train-00057-of-00234.jsonl | 704,142 | 65,949 |
| train-00061-of-00234.jsonl | 702,413 | 67,069 |
| train-00066-of-00234.jsonl | 680,408 | 89,078 |
| train-00071-of-00234.jsonl | 687,670 | 81,825 |
| train-00075-of-00234.jsonl | 686,784 | 82,603 |
| train-00080-of-00234.jsonl | 692,865 | 75,202 |
| train-00084-of-00234.jsonl | 694,545 | 74,151 |
| train-00088-of-00234.jsonl | 695,472 | 71,970 |
| train-00093-of-00234.jsonl | 695,456 | 71,950 |
| train-00097-of-00234.jsonl | 702,713 | 64,058 |
| train-00102-of-00234.jsonl | 702,519 | 63,881 |
| train-00106-of-00234.jsonl | 703,432 | 62,786 |

## Filter counts by source and pass

| source | pass | screened_file_count | examined | kept | below_edu_threshold | policy_excluded | reason:code_or_markup | reason:code_topic_lexicon | reason:low_english_function_words | reason:math_arithmetic_expressions | reason:math_latex_or_symbols | reason:math_lexicon_broad | reason:math_lexicon_strict | reason:non_english | reason:non_english_accent_density |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dclm_edu0 | regular | 18 | 4,419,764 | 4,010,131 | 9,637,236 | 398,280 | 132,755 | 78,413 | 2,211 | 111,154 | 71,859 | 2,289 | 167,073 | 4,971 | 2,520 |
| fineweb_dedup0 | regular | 18 | 14,628,312 | 13,848,025 | 0 | 758,606 | 52,541 | 79,778 | 7,272 | 181,407 | 43,537 | 2,925 | 475,811 | 12,546 | 5,880 |

## Locked eval

| result | documents_flagged | train_documents_flagged | val_documents_flagged | exact_occurrences | distinct_hit_sha256 | prompt_count | unique_encoded_variants |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HITS_FLAGGED | 56 | 55 | 1 | 57 | 56 | 48 | 288 |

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
