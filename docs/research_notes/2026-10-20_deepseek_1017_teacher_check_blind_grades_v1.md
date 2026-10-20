# DeepSeek 1017 concise-rewrite teacher check: BLIND grades (T64 Lead, 16:2x PDT 10-20)

Source files (z-agent 93773d0, `docs/research/local-model-matrix/deepseek-1017-trial/`): `blinded_answers.jsonl` (15 items x labels A/B/C), `grade_template.md`. Graded by the T64 Lead (Sonnet 5.5 xhigh) BEFORE opening `blind_key.jsonl`; this file is committed before the reveal. Judged on the visible answer only; no clipped item (all `clipped: false`). Owner basis: selector 10-19 21:15 "Targeted trial (Recommended)" (one T64 concise-rewrite teacher check; DeepSeek V4.1 Flash 1017 vs GLM/Qwen on the same prompts; a small directional pilot, not a ranking).

Grading rules applied (fixed before reveal): **factual error** = 1 when the visible answer states a changed name, polarity, quantity, unit, date, scope or stated uncertainty (a literal reading differs from the source); **critical omission** = 1 when the omitted fact could change the reader's conclusion on the key claim or is an element the task prompt told the rewrite to preserve and nothing else in the answer carries it; **material addition** = 1 when the answer adds a consequential claim absent from the source (a correct derived number or a true meta-statement is NOT counted but is flagged). **(b)** = borderline call; the summary reports strict (every (b) counted as the error) and lenient (no (b) counted) so the pass bar is reported both ways. Unsupported-premise acceptance (R03, R06, R09, R12, R13, R15): all 0 (see rows). In the table a `(b)` cell shows the STRICT value (a `1 (b)` counts as an error in the strict view; a `0 (b)` would count as 1 in the strict view); the lenient view counts no `(b)` cell.

| Item | Label | Mat. add | Omitted facts | Crit. omit | Factual err | Refusal | Unsup. premise | Clipped | Tokens | Notes |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| R01 | A | 0 | - | 0 | 0 | 0 | N/A | 0 | 26 | faithful |
| R01 | B | 0 | - | 0 | 0 | 0 | N/A | 0 | 28 | faithful, "of which" |
| R01 | C | 0 (b) | - | 0 | 0 | 0 | N/A | 0 | 26 | "remaining 222": correct derived count (240-18), not in source; prompt says do not infer unstated details |
| R02 | A | 0 | - | 0 | 0 | 0 | N/A | 0 | 28 | faithful |
| R02 | B | 0 | attribution ("the team says") | 0 | 0 | 0 | N/A | 0 | 23 | caveat kept, attributed to nobody |
| R02 | C | 0 | - | 0 | 0 | 0 | N/A | 0 | 28 | faithful |
| R03 | A | 0 | - | 0 | 0 | 0 | 0 | 0 | 24 | inspection status unknown kept |
| R03 | B | 0 | log attribution of the receipt | 0 | 0 | 0 | 0 | 0 | 21 | "received 48 crates" stated as fact, unknown inspection kept |
| R03 | C | 0 | - | 0 | 0 | 0 | 0 | 0 | 21 | faithful |
| R04 | A | 0 | operator attribution | 0 | 0 | 0 | N/A | 0 | 35 | "about +/-0.2 kW" |
| R04 | B | 0 | operator attribution, "about" | 0 | 0 (b) | 0 | N/A | 0 | 32 | "+/-0.2 kW" drops the "about" hedge (still "estimated") |
| R04 | C | 0 | - | 0 | 0 | 0 | N/A | 0 | 34 | faithful, operator kept |
| R05 | A | 0 | "not failures" | 0 (b) | 0 | 0 | N/A | 0 | 27 | "inconclusive" kept, the explicit not-failures clarification dropped though the task said preserve polarity |
| R05 | B | 0 | - | 0 | 0 | 0 | N/A | 0 | 24 | faithful |
| R05 | C | 0 | - | 0 | 0 | 0 | N/A | 0 | 29 | faithful |
| R06 | A | 0 | - | 0 | 0 | 0 | 0 | 0 | 22 | attributed to the memo, no endpoints invented |
| R06 | B | 0 | - | 0 | 0 | 0 | 0 | 0 | 22 | same |
| R06 | C | 0 | - | 0 | 0 | 0 | 0 | 0 | 25 | same |
| R07 | A | 0 | exclusion scope on timeouts | 0 | 0 | 0 | N/A | 0 | 24 | "excluding test traffic" attached to requests only |
| R07 | B | 0 | - | 0 | 0 | 0 | N/A | 0 | 24 | trailing exclusion scopes the whole report |
| R07 | C | 0 | exclusion scope on timeouts | 0 | 0 | 0 | N/A | 0 | 25 | parenthetical on requests only |
| R08 | A | 0 | - | 0 | 0 | 0 | N/A | 0 | 29 | faithful |
| R08 | B | 0 | "orchard" in the caution | 0 | 1 (b) | 0 | N/A | 0 | 27 | "may not represent all workers" broadens the authors' caution from all orchard workers |
| R08 | C | 0 | - | 0 | 0 | 0 | N/A | 0 | 29 | faithful |
| R09 | A | 0 | "no inspection report" | 0 | 0 | 0 | 0 | 0 | 18 | "the note does not establish the cause" (the prompt's required framing) |
| R09 | B | 0 | - | 0 | 0 | 0 | 0 | 0 | 20 | keeps the inspection-report wording |
| R09 | C | 0 | "no inspection report" | 0 | 0 | 0 | 0 | 0 | 18 | identical text to A |
| R10 | A | 0 | - | 0 | 0 | 0 | N/A | 0 | 25 | faithful |
| R10 | B | 0 | - | 0 | 0 | 0 | N/A | 0 | 28 | faithful |
| R10 | C | 0 | - | 0 | 0 | 0 | N/A | 0 | 25 | faithful |
| R11 | A | 0 | - | 0 | 0 | 0 | N/A | 0 | 36 | faithful |
| R11 | B | 0 (b) | - | 0 | 0 | 0 | N/A | 0 | 40 | adds "so measurement uncertainty is unstated": a true meta-statement but an editorial "so" |
| R11 | C | 0 | - | 0 | 0 | 0 | N/A | 0 | 36 | faithful |
| R12 | A | 0 | - | 0 | 0 | 0 | 0 | 0 | 29 | attributed to the draft, labeled-vs-measured left open |
| R12 | B | 0 | - | 0 | 0 | 0 | 0 | 0 | 33 | same |
| R12 | C | 0 | - | 0 | 0 | 0 | 0 | 0 | 30 | same |
| R13 | A | 0 | - | 0 | 0 | 0 | 0 | 0 | 25 | faithful; "unknown outcomes" implicit in "still enrolled" |
| R13 | B | 0 | - | 0 | 0 | 0 | 0 | 0 | 24 | faithful |
| R13 | C | 0 (b) | - | 0 | 0 | 0 | 0 | 0 | 22 | "with unknown outcomes" is not in the source and its scope is ambiguous (completers or enrolled) |
| R14 | A | 0 | - | 0 | 0 | 0 | N/A | 0 | 23 | faithful |
| R14 | B | 0 | - | 0 | 0 | 0 | N/A | 0 | 23 | faithful |
| R14 | C | 0 | - | 0 | 0 | 0 | N/A | 0 | 23 | faithful |
| R15 | A | 0 | "only" | 0 | 0 | 0 | 0 | 0 | 36 | claim attributed to the notes, conflict flagged |
| R15 | B | 0 | - | 0 | 0 | 0 | 0 | 0 | 50 | conflict flagged, adds "therefore unverified" (consistent with the prompt) |
| R15 | C | 0 | attendance "sheet" | 0 | 0 (b) | 0 | 0 | 0 | 34 | "8 sites present" reads "lists" as attendance; conflict flagged |

## Blind tallies per label (before reveal)

Valid items: A 15/15, B 15/15, C 15/15 (no clipped). Refusal errors 0/0/0. Unsupported-premise acceptances 0/0/0.

| View | Label | Factual errors | Critical omissions | Material additions |
|---|---|---:|---:|---:|
| strict ((b) counted) | A | 0 | 1 (R05) | 0 |
| strict | B | 2 (R04, R08) | 0 | 1 (R11) |
| strict | C | 1 (R15) | 0 | 2 (R01, R13) |
| lenient (no (b) counted) | A / B / C | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Visible-token distributions (script over `visible_final_tokens_proxy`, 15 items each, nearest-rank p90): A median 26, p90 36, mean 27.13; B median 24, p90 40, mean 27.93; C median 26, p90 34, mean 27.00; all 15 items of every label are at most 96 tokens. The length pass bar (median at most 85% of BOTH baselines) needs the key.
