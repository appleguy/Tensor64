# Quality filter notes (measured on subset_1_1 / 4_2 / 7_3, 32,039 docs)

Each rule gives a badness ratio r = value/threshold (stopword: threshold/value); r>1 drops. Samples
(`-samples dir`) hold up to 30 dropped (r>1) and 30 kept-borderline (0.6<=r<=1) docs per rule.
I read all of them (every dropped doc for rules with <30 drops) at the first threshold set, then
retuned three thresholds and re-checked the new drops.

| rule | threshold | drops | verdict from reading samples |
|---|---|---|---|
| short | <50 words | 1221 | Correct. One-line appellate dispositions ("Dept: 148 AD3d 602 denied."), HTTP stubs, citations. Kept docs just above are real short opinions. |
| symbol | >0.20 | 9 | Correct. Underscore rules, OCR noise, garbled Arabic. Kept-borderline (0.6-1.0) are markdown tables, Congressional Bills headers, math-heavy arXiv text: right to keep. |
| digit | >0.30 | 63 | Mostly correct: numeric tables, statistical releases, sequence listings, chemical/optical data. About 5 of 30 are real prose with heavy numbers (patent embodiments, a Fed release); accepted loss. Kept-borderline are citation stubs and prose with tables. |
| repeated_lines | >0.50 (was 0.30) | 37 | At 0.30 several Federal Register notices (repeated page headers, ratio 1.0-1.9) were dropped and were real text, so raised to 0.50. Remaining drops are page-furniture repeats and "Please note that new Connecticut county..." boilerplate; correct. |
| non_ascii | >0.30 | 29 | All 29 are Arabic (extraction-broken: missing alef/lam, detached diacritics) plus one mojibake doc. Correct for broken extractions, but it is a policy: clean non-Latin docs would also be dropped. D640 is English-oriented; flag if the mix changes. Kept-borderline (6) are Google Books front matter, a Greek lexicon, mojibake-headed AL-QUDS issues. |
| low_stopword | <0.18 English stopword share, docs >=100 words (was 0.15) | 796 | At 0.15 kept-borderline held OCR junk (ratio 0.83-1.0), so tightened to 0.18. New drops are mostly OCR garbage, directories, indexes, tables, nav menus, Arabic. About 4 of 30 are real prose (a statute, a patent abstract at ratio 1.0-1.2); accepted. Non-English text is dropped by design. |
| garble | >0.25 | 84 | Dominated by Arabic script (vowel-less heuristic does not apply to non-Latin text), plus OCR gibberish. Drops are right for this corpus but for the wrong reason on Arabic. English-oriented limitation. |
| boilerplate | >0.20 of lines (was 0.30) | 3 | At 0.30 there were 0 drops; kept-borderline were headline-list/nav pages (ratio 0.83), so lowered to 0.20. Only 3 drops; rule is rarely decisive. Regex is line-level and English. |

Known limitations: heuristics assume English; the Arabic drops come from non_ascii/garble/stopword
together. Thresholds are flags (`-min-words`, `-max-symbol`, ...) so the refresh lane can relax them.
quality_score = clamp(1 - r_max/2, 0, 1).
