# MERGE_DIFF_v1 — SCO-636 merge-level diagnostic: native English 16K/12K vs Mellum16K by probe category

**Evidence label: HOST / ANALYTIC.** CPU-only host analysis on `Scotts-Mac-Pro.local`
(Python 3.14.8, tokenizers 0.23.2). No GPU, no training, no refit, no tokenizer
replacement. All numbers below are recomputed host measurements, not model outputs.

Script: `merge_diff_by_category_v1.py` (SHA-256 `c3964b91f175dc684077022f86d1d8ad44080a39d421622d33f8f460737f97fd`)
Tests:  `test_merge_diff_by_category_v1.py` (SHA-256 `2e55adc3290464a031f6150bfb555ac275821fbd8cf8e685364383c3eb8163d7`) → **7/7 PASS**

## Method

- Reuses `study.py` loading/measuring helpers (`PROBES`, `probe_rows`, `measure`,
  `encode_text`, `read_pin`, `corpus`, `piece_bytes`, `sha`).
- **Isolated word encoding**: each probe word (whitespace-split, leading-space form
  kept) is encoded alone under each candidate tokenizer; piece lists recorded.
- **Loss word**: a probe word where the native candidate (16K or 12K) uses strictly
  more pieces than Mellum16K.
- **Missing Mellum piece**: a Mellum piece used on a loss word that is absent from the
  native vocabulary; with the **merge-rank window** the piece's own merge would need to
  enter the native merge stream at (rank floor = first position after which the merge
  could still be selected; capacity = native merge count: 16277 for 16K, 12181 for 12K).
- **Class breakdown** (priority order): markdown → number formatting →
  contraction/apostrophe → common function word → capitalized/proper-name → other.
- Full-text per-category totals are recomputed with `study.measure` and reconciled
  against the recorded `synthetic_probes.by_source.<category>.tokens` in each
  candidate's `*.result.json` (run01 + Mellum2_existing16K). Isolated word encoding
  keeps the leading-space form; full-text totals reconcile with recorded values via
  cross-boundary merges.

## Inputs (pinned by SHA-256)

| input | SHA-256 |
|---|---|
| native16K tokenizer | `dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552` |
| native12K tokenizer | `76b5734f70f971e3cca847578f7c6850942bdca7b630bb30bc20633e15a889aa` |
| teacher16K tokenizer | `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98` |
| mellum16K tokenizer | `cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582` |
| fit corpus (for substring counts) | `33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94` |

## Acceptance (HOST): recomputed per-category probe tokens — exact match required

| candidate | prose | dialogue | factual_prompts | names | numbers | punctuation | markdown | long_tail | literal_teacher_markers | all_match |
|---|---|---|---|---|---|---|---|---|---|---|
| native16K | 62 | 75 | 77 | 140 | 111 | 93 | 115 | 104 | 61 | True |
| native12K | 64 | 79 | 78 | 144 | 116 | 96 | 115 | 106 | 62 | True |
| teacher16K | 57 | 68 | 64 | 120 | 168 | 87 | 103 | 114 | 56 | True |
| mellum16K | 57 | 72 | 63 | 123 | 167 | 82 | 108 | 113 | 58 | True |

Recomputed equals recorded for **every cell, every candidate** (see JSON `acceptance`:
recorded/recomputed/match per category). Acceptance **PASSED**.

Test suite (7/7 PASS): `test_acceptance_exact_match`,
`test_category_piece_totals_match_recorded`, `test_determinism`,
`test_loss_words_consistent`, `test_merge_simulation_matches_encoder`,
`test_missing_piece_seen_in_loss_words`, `test_word_span_coverage`.

## Where the natives lose: recorded per-category probe tokens (full text)

| category | native16K | native12K | teacher16K | mellum16K | n16 loses | n12 loses |
|---|---|---|---|---|---|---|
| prose | 62 | 64 | 57 | 57 | True | True |
| dialogue | 75 | 79 | 68 | 72 | True | True |
| factual_prompts | 77 | 78 | 64 | 63 | True | True |
| names | 140 | 144 | 120 | 123 | True | True |
| numbers | 111 | 116 | 168 | 167 | False | False |
| punctuation | 93 | 96 | 87 | 82 | True | True |
| markdown | 115 | 115 | 103 | 108 | True | True |
| long_tail | 104 | 106 | 114 | 113 | False | False |
| literal_teacher_markers | 61 | 62 | 56 | 58 | True | True |

Both native candidates lose to Mellum16K in the **same seven categories** (prose,
dialogue, factual_prompts, names, punctuation, markdown,
literal_teacher_markers) and win in `numbers` and `long_tail`. Note the trade-off:
Mellum is markedly worse on number formatting (167 tokens vs 111/116 native).

## Loss words and class breakdown (isolated word encoding)

### native16K vs mellum16K

| category | loss_words | excess_pieces | class breakdown (words) |
|---|---|---|---|
| prose | 3 | 3 | capitalized=1, other=2 |
| dialogue | 8 | 11 | capitalized=2, function_word=2, other=4 |
| factual_prompts | 9 | 11 | capitalized=5, other=4 |
| names | 15 | 22 | capitalized=14, function_word=1 |
| numbers | 2 | 3 | other=2 |
| punctuation | 12 | 16 | capitalized=5, markdown=1, other=6 |
| markdown | 7 | 11 | capitalized=2, markdown=5 |
| long_tail | 2 | 5 | capitalized=1, other=1 |
| literal_teacher_markers | 5 | 7 | function_word=1, markdown=2, other=2 |

### native12K vs mellum16K

| category | loss_words | excess_pieces | class breakdown (words) |
|---|---|---|---|
| prose | 4 | 4 | capitalized=1, function_word=1, other=2 |
| dialogue | 12 | 15 | capitalized=2, function_word=2, other=8 |
| factual_prompts | 9 | 11 | capitalized=5, other=4 |
| names | 15 | 23 | capitalized=14, function_word=1 |
| numbers | 6 | 7 | capitalized=1, function_word=2, other=3 |
| punctuation | 12 | 16 | capitalized=5, markdown=1, other=6 |
| markdown | 7 | 11 | capitalized=2, markdown=5 |
| long_tail | 2 | 5 | capitalized=1, other=1 |
| literal_teacher_markers | 6 | 8 | function_word=1, markdown=2, other=3 |

## Top-30 missing Mellum pieces per losing category

Up to 30 pieces per category; every category has fewer than 30 distinct missing
pieces (max 18, names/native12K), so the tables below are complete lists.
`count` = loss words containing the piece; `excess(shared)` = excess pieces shared by
the losing candidate(s); `merge rank window` = where the piece's own merge would need
to be selected in the native merge stream (capacity 16277 for 16K, 12181 for 12K);
`fit-corpus count` = substring occurrences of the piece in the pinned fit corpus
(SHA `33047ee5…322c94`).

### prose — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `apped` | 1 | 1 | other:1 | after 4283, <= 16277 | 61 |
| `state` | 1 | 1 | other:1 | after 547, <= 16277 | 1630 |
| `Although` | 1 | 1 | capitalized:1 | after 8442, <= 16277 | 42 |

### dialogue — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `tom` | 1 | 2 | other:1 | after 47, <= 16277 | 2568 |
| `orrow` | 1 | 2 | other:1 | after 461, <= 16277 | 68 |
| `have` | 1 | 1 | function_word:1 | after 334, <= 16277 | 6166 |
| `tw` | 1 | 2 | other:1 | after 0, <= 16277 | 6078 |
| `enty` | 1 | 2 | other:1 | after 41, <= 16277 | 79 |
| `before` | 1 | 1 | other:1 | after 1389, <= 16277 | 883 |
| `this` | 1 | 1 | function_word:1 | after 39, <= 16277 | 6159 |
| `Thanks` | 1 | 2 | capitalized:1 | after 2562, <= 16277 | 7 |
| `One` | 1 | 1 | capitalized:1 | after 133, <= 16277 | 1170 |
| `more` | 1 | 1 | other:1 | after 957, <= 16277 | 8709 |

### factual_prompts — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `zes` | 1 | 1 | other:1 | after 14, <= 16277 | 335 |
| `temperature` | 1 | 2 | other:1 | after 2455, <= 16277 | 340 |
| `Who` | 1 | 1 | capitalized:1 | after 342, <= 16277 | 47 |
| `rote` | 1 | 1 | other:1 | after 4239, <= 16277 | 581 |
| `Pre` | 1 | 2 | capitalized:1 | after 23, <= 16277 | 153 |
| `jud` | 1 | 2 | capitalized:1 | after 214, <= 16277 | 204 |
| `ice` | 1 | 2 | capitalized:1 | after 34, <= 16277 | 5476 |
| `century` | 1 | 1 | other:1 | after 10467, <= 16277 | 100 |
| `Aust` | 1 | 1 | capitalized:1 | after 275, <= 16277 | 39 |
| `intendo` | 1 | 1 | capitalized:1 | after 7856, <= 16277 | 0 |

### names — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `abel` | 3 | 3 | capitalized:3 | after 218, <= 16277 | 139 |
| `Mc` | 2 | 5 | capitalized:2 | after 0, <= 16277 | 24 |
| `Don` | 2 | 6 | capitalized:2 | after 8, <= 16277 | 156 |
| `ald` | 2 | 6 | capitalized:2 | after 20, <= 16277 | 37 |
| `oe` | 1 | 1 | capitalized:1 | after 0, <= 16277 | 2118 |
| `ister` | 1 | 2 | capitalized:1 | after 161, <= 16277 | 174 |
| `rin` | 1 | 2 | capitalized:1 | after 4, <= 16277 | 9176 |
| `asa` | 1 | 2 | capitalized:1 | after 68, <= 16277 | 54 |
| `Che` | 1 | 1 | capitalized:1 | after 318, <= 16277 | 93 |
| `han` | 1 | 1 | capitalized:1 | after 17, <= 16277 | 8196 |
| `Mac` | 1 | 3 | capitalized:1 | after 42, <= 16277 | 25 |
| `So` | 1 | 1 | function_word:1 | after 0, <= 16277 | 1722 |
| `Anna` | 1 | 2 | capitalized:1 | after 8529, <= 16277 | 4 |
| `Bel` | 1 | 2 | capitalized:1 | after 38, <= 16277 | 26 |
| `AM` | 1 | 1 | capitalized:1 | after 0, <= 16277 | 32 |
| `SP` | 1 | 1 | capitalized:1 | after 0, <= 16277 | 35 |
| `AS` | 1 | 1 | capitalized:1 | after 0, <= 16277 | 48 |

### numbers — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `oice` | 1 | 1 | other:1 | after 34, <= 16277 | 964 |
| `te` | 1 | 2 | other:1 | after 0, <= 16277 | 85702 |
| `phone` | 1 | 2 | other:1 | after 5210, <= 16277 | 285 |

### punctuation — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `one` | 2 | 2 | capitalized:1,other:1 | after 8, <= 16277 | 8361 |
| `two` | 2 | 3 | capitalized:1,other:1 | after 6264, <= 16277 | 2860 |
| `Line` | 2 | 2 | capitalized:2 | after 2332, <= 16277 | 18 |
| `Yes` | 1 | 1 | capitalized:1 | after 14, <= 16277 | 65 |
| `),` | 1 | 1 | other:1 | after 0, <= 16277 | 1292 |
| `ck` | 1 | 2 | markdown:1 | after 0, <= 16277 | 9810 |
| `ets` | 1 | 2 | markdown:1 | after 69, <= 16277 | 1797 |
| `],` | 1 | 2 | markdown:1 | after 0, <= 16277 | 115 |
| `ces` | 1 | 1 | other:1 | after 14, <= 16277 | 12094 |
| `alpha` | 1 | 3 | other:1 | after 102, <= 16277 | 18 |
| `beta` | 1 | 3 | other:1 | after 3208, <= 16277 | 27 |
| `more` | 1 | 1 | other:1 | after 957, <= 16277 | 8709 |
| `Ind` | 1 | 2 | capitalized:1 | after 986, <= 16277 | 116 |
| `ented` | 1 | 2 | capitalized:1 | after 55, <= 16277 | 498 |
| `Two` | 1 | 1 | capitalized:1 | after 6264, <= 16277 | 20 |

### markdown — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `---` | 2 | 8 | markdown:2 | after 0, <= 16277 | 0 |
| `Second` | 1 | 1 | capitalized:1 | after 5004, <= 16277 | 72 |
| `line` | 1 | 1 | markdown:1 | after 432, <= 16277 | 2890 |
| `code` | 1 | 1 | markdown:1 | after 5451, <= 16277 | 196 |
| ``.` | 1 | 1 | markdown:1 | after 0, <= 16277 | 0 |
| `Name` | 1 | 1 | capitalized:1 | after 10059, <= 16277 | 46 |
| `ttps` | 1 | 1 | markdown:1 | after 7758, <= 16277 | 0 |
| `://` | 1 | 1 | markdown:1 | after 0, <= 16277 | 0 |
| `org` | 1 | 1 | markdown:1 | after 12, <= 16277 | 1498 |
| `python` | 1 | 2 | markdown:1 | after 8826, <= 16277 | 0 |

### long_tail — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `seud` | 2 | 8 | other:2 | after 214, <= 16277 | 10 |
| `athy` | 1 | 4 | other:1 | after 1946, <= 16277 | 183 |
| `roid` | 1 | 4 | other:1 | after 58, <= 16277 | 79 |
| `Mc` | 1 | 1 | capitalized:1 | after 0, <= 16277 | 24 |

### literal_teacher_markers — top missing Mellum pieces for native16K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `IN` | 2 | 2 | markdown:2 | after 0, <= 16277 | 15 |
| `this` | 1 | 1 | function_word:1 | after 39, <= 16277 | 6159 |
| `native` | 1 | 2 | other:1 | after 530, <= 16277 | 896 |
| `ken` | 1 | 2 | other:1 | after 10, <= 16277 | 548 |
| `</` | 1 | 2 | other:1 | after 0, <= 16277 | 0 |

### prose — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `The` | 1 | 1 | function_word:1 | after 67, <= 12181 | 12860 |
| `apped` | 1 | 1 | other:1 | after 4283, <= 12181 | 61 |
| `state` | 1 | 1 | other:1 | after 547, <= 12181 | 1630 |
| `Although` | 1 | 1 | capitalized:1 | after 8442, <= 12181 | 42 |

### dialogue — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `ternoon` | 2 | 2 | other:2 | after 229, <= 12181 | 49 |
| `tom` | 1 | 2 | other:1 | after 47, <= 12181 | 2568 |
| `orrow` | 1 | 2 | other:1 | after 461, <= 12181 | 68 |
| `have` | 1 | 1 | function_word:1 | after 334, <= 12181 | 6166 |
| `tw` | 1 | 2 | other:1 | after 0, <= 12181 | 6078 |
| `enty` | 1 | 2 | other:1 | after 41, <= 12181 | 79 |
| `before` | 1 | 1 | other:1 | after 1389, <= 12181 | 883 |
| `ished` | 1 | 1 | other:1 | after 666, <= 12181 | 385 |
| `this` | 1 | 1 | function_word:1 | after 39, <= 12181 | 6159 |
| `Thanks` | 1 | 2 | capitalized:1 | after 2562, <= 12181 | 7 |
| `One` | 1 | 1 | capitalized:1 | after 133, <= 12181 | 1170 |
| `more` | 1 | 1 | other:1 | after 957, <= 12181 | 8709 |
| `change` | 1 | 1 | other:1 | after 652, <= 12181 | 2443 |

### factual_prompts — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `free` | 1 | 1 | other:1 | after 2230, <= 12181 | 756 |
| `zes` | 1 | 1 | other:1 | after 14, <= 12181 | 335 |
| `temperature` | 1 | 2 | other:1 | after 2455, <= 12181 | 340 |
| `Who` | 1 | 1 | capitalized:1 | after 342, <= 12181 | 47 |
| `rote` | 1 | 1 | other:1 | after 4239, <= 12181 | 581 |
| `Pre` | 1 | 2 | capitalized:1 | after 23, <= 12181 | 153 |
| `jud` | 1 | 2 | capitalized:1 | after 214, <= 12181 | 204 |
| `ice` | 1 | 2 | capitalized:1 | after 34, <= 12181 | 5476 |
| `century` | 1 | 1 | other:1 | after 10467, <= 12181 | 100 |
| `Aust` | 1 | 1 | capitalized:1 | after 275, <= 12181 | 39 |
| `intendo` | 1 | 1 | capitalized:1 | after 7856, <= 12181 | 0 |

### names — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `abel` | 3 | 3 | capitalized:3 | after 218, <= 12181 | 139 |
| `Mc` | 2 | 5 | capitalized:2 | after 0, <= 12181 | 24 |
| `Don` | 2 | 6 | capitalized:2 | after 8, <= 12181 | 156 |
| `ald` | 2 | 6 | capitalized:2 | after 20, <= 12181 | 37 |
| `oe` | 1 | 1 | capitalized:1 | after 0, <= 12181 | 2118 |
| `ister` | 1 | 2 | capitalized:1 | after 161, <= 12181 | 174 |
| `rin` | 1 | 2 | capitalized:1 | after 4, <= 12181 | 9176 |
| `asa` | 1 | 2 | capitalized:1 | after 68, <= 12181 | 54 |
| `Che` | 1 | 1 | capitalized:1 | after 318, <= 12181 | 93 |
| `han` | 1 | 1 | capitalized:1 | after 17, <= 12181 | 8196 |
| `Mac` | 1 | 3 | capitalized:1 | after 42, <= 12181 | 25 |
| `So` | 1 | 1 | function_word:1 | after 0, <= 12181 | 1722 |
| `Anna` | 1 | 2 | capitalized:1 | after 8529, <= 12181 | 4 |
| `Bel` | 1 | 2 | capitalized:1 | after 38, <= 12181 | 26 |
| `AM` | 1 | 1 | capitalized:1 | after 0, <= 12181 | 32 |
| `SP` | 1 | 1 | capitalized:1 | after 0, <= 12181 | 35 |
| `AS` | 1 | 2 | capitalized:1 | after 0, <= 12181 | 48 |
| `II` | 1 | 2 | capitalized:1 | after 0, <= 12181 | 35 |

### numbers — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `The` | 2 | 2 | function_word:2 | after 67, <= 12181 | 12860 |
| `oice` | 1 | 1 | other:1 | after 34, <= 12181 | 964 |
| `change` | 1 | 1 | other:1 | after 652, <= 12181 | 2443 |
| `ID` | 1 | 1 | capitalized:1 | after 0, <= 12181 | 49 |
| `te` | 1 | 2 | other:1 | after 0, <= 12181 | 85702 |
| `phone` | 1 | 2 | other:1 | after 5210, <= 12181 | 285 |

### punctuation — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `one` | 2 | 2 | capitalized:1,other:1 | after 8, <= 12181 | 8361 |
| `two` | 2 | 3 | capitalized:1,other:1 | after 6264, <= 12181 | 2860 |
| `Line` | 2 | 2 | capitalized:2 | after 2332, <= 12181 | 18 |
| `Yes` | 1 | 1 | capitalized:1 | after 14, <= 12181 | 65 |
| `),` | 1 | 1 | other:1 | after 0, <= 12181 | 1292 |
| `ck` | 1 | 2 | markdown:1 | after 0, <= 12181 | 9810 |
| `ets` | 1 | 2 | markdown:1 | after 69, <= 12181 | 1797 |
| `],` | 1 | 2 | markdown:1 | after 0, <= 12181 | 115 |
| `ces` | 1 | 1 | other:1 | after 14, <= 12181 | 12094 |
| `alpha` | 1 | 3 | other:1 | after 102, <= 12181 | 18 |
| `beta` | 1 | 3 | other:1 | after 3208, <= 12181 | 27 |
| `more` | 1 | 1 | other:1 | after 957, <= 12181 | 8709 |
| `Ind` | 1 | 2 | capitalized:1 | after 986, <= 12181 | 116 |
| `ented` | 1 | 2 | capitalized:1 | after 55, <= 12181 | 498 |
| `Two` | 1 | 1 | capitalized:1 | after 6264, <= 12181 | 20 |

### markdown — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `---` | 2 | 8 | markdown:2 | after 0, <= 12181 | 0 |
| `Second` | 1 | 1 | capitalized:1 | after 5004, <= 12181 | 72 |
| `line` | 1 | 1 | markdown:1 | after 432, <= 12181 | 2890 |
| `code` | 1 | 1 | markdown:1 | after 5451, <= 12181 | 196 |
| ``.` | 1 | 1 | markdown:1 | after 0, <= 12181 | 0 |
| `Name` | 1 | 1 | capitalized:1 | after 10059, <= 12181 | 46 |
| `ttps` | 1 | 1 | markdown:1 | after 7758, <= 12181 | 0 |
| `://` | 1 | 1 | markdown:1 | after 0, <= 12181 | 0 |
| `org` | 1 | 1 | markdown:1 | after 12, <= 12181 | 1498 |
| `python` | 1 | 2 | markdown:1 | after 8826, <= 12181 | 0 |

### long_tail — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `seud` | 2 | 8 | other:2 | after 214, <= 12181 | 10 |
| `athy` | 1 | 4 | other:1 | after 1946, <= 12181 | 183 |
| `roid` | 1 | 4 | other:1 | after 58, <= 12181 | 79 |
| `Mc` | 1 | 1 | capitalized:1 | after 0, <= 12181 | 24 |
| `yl` | 1 | 1 | capitalized:1 | after 0, <= 12181 | 919 |

### literal_teacher_markers — top missing Mellum pieces for native12K (count = loss words containing the piece)

| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |
|---|---|---|---|---|---|
| `IN` | 2 | 2 | markdown:2 | after 0, <= 12181 | 15 |
| `this` | 1 | 1 | function_word:1 | after 39, <= 12181 | 6159 |
| `tag` | 1 | 1 | other:1 | after 132, <= 12181 | 1401 |
| `native` | 1 | 2 | other:1 | after 530, <= 12181 | 896 |
| `ken` | 1 | 2 | other:1 | after 10, <= 12181 | 548 |
| `</` | 1 | 2 | other:1 | after 0, <= 12181 | 0 |

## Findings (HOST, analytic)

1. **names is a proper-name-merge gap, not a capacity gap.** 14 of 15 loss words are
   capitalized/proper-name. The dominant missing pieces are surname fragments
   `abel` (3 loss words), `Mc` (2), `Don` (2), `ald` (2) — Mellum merges
   `Mc`+`Don`+`ald`-style name fragments while both native vocabularies split them.
   Every rank floor is tiny (0–218) relative to capacity (16277/12181): these merges
   were simply never selected in the native fit.
2. **markdown losses are web/Markdown surface the fit corpus does not contain at all.**
   Pieces `---` (2 loss words, 8 excess pieces — the single largest excess in the
   study), `://`, `ttps`, ``.` ``, `python`, `</` all have **0** substring occurrences
   in the pinned fit corpus, yet Mellum's vocabulary covers them.
3. **dialogue/factual losses are mostly capitalized word-starts and common fragments**
   (`Who`, `Pre`, `One`, `Thanks`, `this`, `have`) — same pattern: available merge
   slots exist (floors well under capacity) but the merges were not made.
4. **Trade-off is visible, not just loss.** Mellum is much worse on number formatting
   (167 tokens vs 111 native16K / 116 native12K); the natives keep `numbers` and
   `long_tail` wins. A refit that buys names/markdown pieces risks displacing
   number-formatting merges.

## Fit-corpus fix hypothesis (HYPOTHESIS — not tested, no refit performed)

Add two strata to the native fit corpus before any future refit:

1. **Proper-name/dialogue stratum** — capitalized full names and name-bearing dialogue
   at a frequency high enough that surname fragments (`Mc`, `Don`, `ald`, `abel`,
   `Mac`, `Che`, `Bel`) enter the merge stream early. Targets: the names-category loss
   pieces (14/15 capitalized loss words) and the capitalized pieces in
   dialogue/factual_prompts/punctuation.
2. **Web/Markdown stratum** — URLs (`https://…`, `…org`), horizontal rules `---`,
   code fences and inline code markers, language tags (`python`), and tag fragments
   (`</`). Targets: the zero-fit-corpus-count markdown pieces
   (`---`, `://`, `ttps`, ``.` ``, `python`, `</`).

Expected effect (predicted, unmeasured): reduced excess pieces in names, markdown and
literal_teacher_markers. Risk: displacement pressure on number-formatting merges, the
category where the natives currently win. Verification would require a refit and
re-probe, which is explicitly out of SCO-636 scope (no training/refit here).

## Outputs (private, write-once — already generated; the script refuses an existing output dir)

Base dir: `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/026a0d7d-ee85-44f9-b138-8dd2794bb34b/`

| file | bytes | SHA-256 |
|---|---|---|
| `merge_diff_summary_v1.json` | 1312562 | `8e747bf3a18783a2a565506a2ea3475aee48c9de92869f6eafb451f4fb7aafce` |
| `report_tables_v1.md` | 16492 | `0181343987ba2a68f300def4e74fa5a4008b6aeb89fcf2859e7e77e56416d4e1` |
| `word_segmentations_v1.csv` | 52461 | `c595ca8483e790ea054a1e6c3b1cc4de3dad0d223401508f3636a77c2bf817b9` |

`merge_diff_summary_v1.json` holds the full machine-readable result (acceptance with
recorded/recomputed/match per category, reconciliation, per-word segmentations,
per-category `top30_missing_mellum_pieces` with merge-rank windows and fit-corpus
counts, vocab pins). The tables above are embedded verbatim from
`report_tables_v1.md`.

## Next step

Diagnostic only — no refit, no tokenizer change. Decision point for the lead: whether
the names/markdown merge gaps justify a refit experiment (would be a separate,
GPU/training-gated issue), given the numbers-category trade-off.
