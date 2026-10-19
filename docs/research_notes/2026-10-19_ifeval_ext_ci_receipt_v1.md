# IFEval ext + prompt bootstrap receipt

## Fixture counts

| Measure | n |
|---|---:|
| Lite rows | 120 |
| Ext candidates before English/code/math gate | 218 |
| Ext rows after all gates | 197 |
| Lite + ext rows | 317 |
| Ext excluded by English/code/math gate | 21 |

## Instruction-type counts

| Instruction type | Lite n | Ext n |
|---|---:|---:|
| change_case:capital_word_frequency | 12 | 7 |
| change_case:english_capital | 9 | 9 |
| change_case:english_lowercase | 14 | 15 |
| combination:repeat_prompt | 12 | 24 |
| combination:two_responses | 9 | 9 |
| detectable_content:number_placeholders | 9 | 0 |
| detectable_content:postscript | 9 | 9 |
| detectable_format:constrained_response | 3 | 0 |
| detectable_format:multiple_sections | 5 | 0 |
| detectable_format:number_bullet_lists | 9 | 9 |
| detectable_format:number_highlighted_sections | 14 | 16 |
| detectable_format:title | 16 | 16 |
| keywords:existence | 13 | 10 |
| keywords:forbidden_words | 12 | 16 |
| keywords:frequency | 12 | 10 |
| keywords:letter_frequency | 12 | 11 |
| length_constraints:number_paragraphs | 9 | 0 |
| length_constraints:number_sentences | 13 | 5 |
| length_constraints:number_words | 8 | 0 |
| punctuation:no_comma | 16 | 26 |
| startend:end_checker | 9 | 10 |
| startend:quotation | 13 | 14 |

## Per-arm means and 95% prompt-bootstrap CIs

| Arm | Seeds | Prompts | Prompt-strict mean (95% CI) | Instruction-strict mean (95% CI) | Seed prompt-strict min–max | Seed instruction-strict min–max |
|---|---:|---:|---:|---:|---:|---:|
| L97g | 5 | 120 | 0.0533 (0.0250, 0.0850) | 0.2277 (0.1878, 0.2685) | 0.0333–0.0667 | 0.2185–0.2563 |
| L97i | 5 | 120 | 0.0650 (0.0383, 0.0967) | 0.2563 (0.2175, 0.2966) | 0.0333–0.0833 | 0.2353–0.2857 |
| L97j | 5 | 120 | 0.0867 (0.0533, 0.1250) | 0.2630 (0.2204, 0.3068) | 0.0583–0.1083 | 0.2437–0.2899 |
| L97k | 5 | 120 | 0.0917 (0.0550, 0.1317) | 0.2622 (0.2201, 0.3086) | 0.0583–0.1083 | 0.2437–0.2983 |
| L97l | 5 | 120 | 0.0633 (0.0300, 0.1000) | 0.2210 (0.1825, 0.2610) | 0.0417–0.0917 | 0.2017–0.2353 |
| L231 | 1 | 120 | 0.0500 (0.0167, 0.0917) | 0.2143 (0.1660, 0.2638) | 0.0500–0.0500 | 0.2143–0.2143 |
| L255 | 1 | 120 | 0.0417 (0.0083, 0.0833) | 0.1639 (0.1176, 0.2112) | 0.0417–0.0417 | 0.1639–0.1639 |

## Paired differences (A−B)

| A | B | Shared prompts | Prompt-strict mean (95% CI) | P(diff ≤ 0) | Instruction-strict mean (95% CI) | P(diff ≤ 0) |
|---|---|---:|---:|---:|---:|---:|
| L97g | L97i | 120 | -0.0117 (-0.0300, 0.0050) | 0.9226 | -0.0286 (-0.0573, -0.0000) | 0.9763 |
| L97g | L97j | 120 | -0.0333 (-0.0600, -0.0083) | 0.9951 | -0.0353 (-0.0702, -0.0008) | 0.9773 |
| L97g | L97k | 120 | -0.0383 (-0.0633, -0.0150) | 0.9997 | -0.0345 (-0.0715, 0.0024) | 0.9647 |
| L97g | L97l | 120 | -0.0100 (-0.0383, 0.0167) | 0.7719 | 0.0067 (-0.0253, 0.0394) | 0.3434 |
| L97g | L231 | 120 | 0.0033 (-0.0333, 0.0367) | 0.4118 | 0.0134 (-0.0318, 0.0567) | 0.2793 |
| L97g | L255 | 120 | 0.0117 (-0.0233, 0.0433) | 0.2258 | 0.0639 (0.0199, 0.1072) | 0.0022 |
| L97i | L97j | 120 | -0.0217 (-0.0417, -0.0017) | 0.9834 | -0.0067 (-0.0360, 0.0223) | 0.6814 |
| L97i | L97k | 120 | -0.0267 (-0.0500, -0.0033) | 0.9874 | -0.0059 (-0.0363, 0.0231) | 0.6473 |
| L97i | L97l | 120 | 0.0017 (-0.0233, 0.0250) | 0.4322 | 0.0353 (0.0077, 0.0623) | 0.0058 |
| L97i | L231 | 120 | 0.0150 (-0.0217, 0.0483) | 0.1880 | 0.0420 (-0.0009, 0.0840) | 0.0267 |
| L97i | L255 | 120 | 0.0233 (-0.0050, 0.0500) | 0.0449 | 0.0924 (0.0483, 0.1377) | 0.0001 |
| L97j | L97k | 120 | -0.0050 (-0.0300, 0.0200) | 0.6726 | 0.0008 (-0.0279, 0.0294) | 0.4620 |
| L97j | L97l | 120 | 0.0233 (-0.0067, 0.0517) | 0.0613 | 0.0420 (0.0136, 0.0706) | 0.0016 |
| L97j | L231 | 120 | 0.0367 (-0.0050, 0.0800) | 0.0439 | 0.0487 (0.0041, 0.0926) | 0.0155 |
| L97j | L255 | 120 | 0.0450 (0.0133, 0.0767) | 0.0031 | 0.0992 (0.0565, 0.1410) | 0.0000 |
| L97k | L97l | 120 | 0.0283 (-0.0033, 0.0583) | 0.0400 | 0.0412 (0.0159, 0.0672) | 0.0015 |
| L97k | L231 | 120 | 0.0417 (-0.0033, 0.0867) | 0.0312 | 0.0479 (0.0034, 0.0926) | 0.0168 |
| L97k | L255 | 120 | 0.0500 (0.0183, 0.0833) | 0.0017 | 0.0983 (0.0540, 0.1439) | 0.0000 |
| L97l | L231 | 120 | 0.0133 (-0.0267, 0.0517) | 0.2427 | 0.0067 (-0.0379, 0.0511) | 0.3691 |
| L97l | L255 | 120 | 0.0217 (-0.0200, 0.0600) | 0.1303 | 0.0571 (0.0120, 0.0992) | 0.0071 |
| L231 | L255 | 120 | 0.0083 (-0.0333, 0.0500) | 0.4223 | 0.0504 (0.0000, 0.1013) | 0.0263 |

## Prompt-strict gate

| Quantity | Value |
|---|---:|
| Bootstrap resamples | 10000 |
| RNG seed | 20261019 |
| Five-seed arms | 5 |
| Pooled prompt variance | 0.036640 |
| n | Minimum true prompt-strict mean for lower bound > 0.15 |
| 120 | 0.1842 |
| 317 | 0.1711 |

## Commit

| Scope | Commit |
|---|---|
| Builder, runner, grader, ext fixture, tests | 077bf7a |
