# S2-IF constraint-following SFT dataset: build receipt (2026-10-17)

Data dir `data_sft_english_screened_s2if_c96` (same format and frozen 8192 tokenizer `1e2fcb26...` as the S1 v3 c96 arm). Candidate only: no GPU job launched, nothing appended to the queue, nothing written to E:. Research-only (raw-source rights unreviewed, as for S1).

## Sources and licences
| source | revision | file SHA256 | licence |
|---|---|---|---|
| HuggingFaceTB/smoltalk config `smol-constraints` (train 34,424 + test 1,812 = 36,236 rows; the standalone repo name does not exist, it is a smoltalk config) | `5feaf2fd3ffca7c237fc38d1861bc30365d48ffa` | train `3369eaff911d3511...`, test `318f76c556e1d25a...` | Apache-2.0 |
| allenai/tulu-3-sft-personas-instruction-following (29,980 rows; already in the Private raw archive) | `fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e` | `19a16c5f1649d367...` | ODC-BY (attribution required if ever redistributed; generated with GPT-4o per the Tulu paper) |
| S1 v3 screened train rows (existing; c96 recipe) | screened_existing_v3, train file SHA `02eb7cac517d1388...` | | mixed (as S1) |
| IFEval input_data.jsonl (541 prompts) | google-research @ `e6890f85757dd84e27ca6df2dd30651dafad28e0` | `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49` (local Private copy fetched and found byte-identical) | Apache-2.0 |

## Method (existing Lane M code reused, not rewritten)
`build_s2if_candidate_v1.py prep` -> `screen_existing_sft_v1.py` -> `refine_screened_v2.py` -> `refine_screened_v3.py` (unmodified: refusal/safety/persona, English/ASCII-alpha/no-code/no-math/PII, locked-48 + factual-700 8-gram/exact, external SmolTalk test-prompt hash lock, dedup, then the pretraining policy screen and extra math vocabulary) -> `build_s2if_candidate_v1.py finish` (constraint-aware c96 truncation via `build_selection_corpus_v1.truncate`, 1:1 S1 mix, `build_document_disjoint_corpus_v2.build`, val_ppm 50000 split by prompt group) -> `audit_s2if_candidate_v1.py` (independent re-read of the final rows).

Constraint handling. smol-constraints prompts are parsed by `s2if_constraints_v1.py` into constraints checked with the OFFICIAL IFEval checkers (langdetect seeded for determinism). A prompt is kept only if every constraint sentence was recognised (residual constraint-cue words reject it). Order: original response must satisfy all constraints; after truncation to <=96 tokens at a paragraph/sentence boundary the same checks are re-run and the row is dropped if any fails or no clean cut exists. Tulu rows carry free-form constraints, so only rows whose declared tags are all prefix-invariant under truncation (no comma, lowercase, all caps, exclude words, title) and whose text has no count/ending/structure cue are admitted; title/case/comma are re-checked after truncation. Tulu role framing (As a / You are / Imagine / Act as / pretend / assume the / role of / from the perspective of ...) at the prompt opening is dropped first.

## Funnel (rows)
| stage | smol-constraints | Tulu IF |
|---|---|---|
| input | 36,236 | 29,980 |
| role-framed opener | n/a | -2,976 |
| IFEval-541 8-gram hard drop (any turn) | -29,591 (user turn 29,168; assistant-only 423) | -1,835 (user 1,832; assistant-only 3) |
| constraint parse / tag allowlist / cue | -1,972 (residual cue 1,514, unrecognised 160, unfilled template slot 165, bad keyword list 84, bad quantity 49) | -23,580 (tags not truncation-safe 23,019; text cue 561) |
| original response violates its constraint | -262 | n/a |
| Lane M screen (examined) | 4,411 -> 3,486 (-925: external test prompt 331, duplicates 143, math 171, code 116, non-ASCII alpha 26, refusal/safety 95, too long 38, too short 4, PII 1) | 1,589 -> 1,319 (-270: math 83, code 60, non-ASCII alpha 42, refusal/safety 65, language 9, too long 4, too short 6, PII 1) |
| refine v2 (joined-dialogue language) | 0 | -2 |
| refine v3 (math/code hardening, current refusal rules) | -4 | -13 |
| rows entering truncation | 3,482 | 1,304 |
| cannot cut cleanly within 96 tokens | see below | see below |
| truncation breaks a constraint | see below | see below |
| **kept** | **1,518** | **931** |

Truncation stage totals (both sources): 4,786 in; 264 no clean cut; 2,073 truncation breaks a constraint; 2,449 kept (1,789 unchanged because already <=96 tokens, 660 truncated). The strict 8-gram rule is the dominant loss: smol-constraints prompts reuse the verbatim IFEval instruction sentences, so 82% share an 8-gram with an IFEval prompt. The kept rows are those phrased with non-IFEval templates (mostly "at least N sentences", "less than N words", keyword, forbidden-word, word-frequency). Dropping that rule only for pure instruction boilerplate would keep far more rows but was not done (owner rule: hard-drop). No row of types sections, JSON, quotation, title (smol), or repeat-prompt survived.

## Constraint type table (a row counts once per type it contains)
| source | type | parsed | original violates | lost in screen/dedup | dropped by c96 | kept |
|---|---|---|---|---|---|---|
| smolcon | bullets:at_least | 69 | 7 | 14 | 29 | 19 |
| smolcon | bullets:exact | 6 | 1 | 1 | 2 | 2 |
| smolcon | change_case:capital | 1 | 0 | 0 | 1 | 0 |
| smolcon | change_case:lowercase | 58 | 1 | 16 | 24 | 17 |
| smolcon | end_phrase | 171 | 65 | 13 | 47 | 46 |
| smolcon | highlight | 362 | 38 | 74 | 196 | 54 |
| smolcon | keyword_frequency | 1573 | 55 | 239 | 728 | 551 |
| smolcon | keywords:forbidden | 308 | 37 | 40 | 48 | 183 |
| smolcon | keywords:include | 2113 | 169 | 272 | 942 | 730 |
| smolcon | length_sentences | 2954 | 122 | 443 | 1370 | 1019 |
| smolcon | length_words | 1690 | 153 | 473 | 575 | 489 |
| smolcon | letter_frequency | 64 | 4 | 10 | 25 | 25 |
| smolcon | paragraphs:at_least | 43 | 0 | 8 | 25 | 10 |
| smolcon | paragraphs:exact | 1 | 1 | 0 | 0 | 0 |
| smolcon | paragraphs:exact_divider | 571 | 4 | 208 | 296 | 63 |
| smolcon | placeholders | 104 | 10 | 20 | 40 | 34 |
| smolcon | postscript | 474 | 13 | 126 | 280 | 55 |
| smolcon | punctuation:no_comma | 3 | 1 | 2 | 0 | 0 |
| tulu_if | case:in english and lowercase | 255 | 0 | 79 | 90 | 86 |
| tulu_if | format:title | 179 | 0 | 73 | 96 | 10 |
| tulu_if | in english and capital | 439 | 0 | 35 | 216 | 188 |
| tulu_if | keywords:exclude words | 521 | 0 | 85 | 73 | 363 |
| tulu_if | punctuation:use no comma | 465 | 0 | 59 | 70 | 336 |

## Mix and ratio
2,449 constraint dialogues (1,518 smol + 931 Tulu) : 2,449 S1 v3 c96 dialogues = **1:1 by dialogue count** (by assistant tokens the constraint half is lighter: Tulu rows are very short). S1 half is a deterministic hash-ordered sample from the S1 v3 c96 pool (32,534 reproduced exactly, 10.23M tokens) after removing 4,322 rows with an IFEval-541 8-gram and 8,013 rows whose prompt contains an explicit length/format request that a 96-token cut would contradict (pool 20,199). Total 4,898 dialogues in the source; 4,648 train + 235 validation documents were compiled (4.8% validation, split by prompt group at val_ppm 50000; the builder removed 15 exact-duplicate dialogues that became identical after truncation, leaving 4,883 documents).

## Tokens, lengths, EOS (from the compiled .bin files and an independent re-tokenisation)
- train 1,064,212 tokens (559,426 assistant-target); validation 53,919 tokens (28,144 assistant-target); 4,648 train + 235 validation documents; 4,648 / 235 train/val prompt groups, overlap 0.
- clean EOS: 4,883 / 4,883 documents end in `<|endoftext|>` and the EOS is an assistant loss target (100%). Truncated turns end at a sentence or paragraph boundary (the shared \`truncate\` rule); untruncated turns are original text.
- assistant tokens (no EOS): smol-constraints n=1,518 median 78, mean 70.9, p90 93, max 96; Tulu IF n=931 median 48, mean 46.0, p90 88, max 96; S1 v3 c96 half n=2,449 median 72, mean 67.1, p90 92, max 96; none over 96.
- Note: 1.06M train tokens at 200 steps x 131,072 positions (26.2M positions) is about 25 epochs of this set, versus about 2.6 for the c96 arm. Held-out NLL on this arm must be read with that in mind.

## Decontamination and disjointness (audit `audit.json`, final rows re-read)
- IFEval-541 (pinned commit; lowercased whitespace tokens, 8-gram, user and assistant turns): hard drops 31,426 rows before screening (smol 29,591 + Tulu 1,835) plus 4,322 S1 pool rows; **final hits 0**. The 120-prompt IFEval-lite file is verified to be a subset of the 541 (all its keys present), so it is covered.
- locked 48 + factual 700 (+ freeform) questions (748 reference items, 8-gram + exact-question): 0 hits in the final rows. The repo's `certify_sft_external_prompt_disjoint_v1.py` is specific to the 300k SFT v2 corpus (needs its compiled input and 20k+ test groups); the equivalent external SmolTalk test first-prompt SHA lock (23,478 hashes, SHA of file `df8c70da...`) built into the screen dropped 331 smol-constraints rows and the final rows show 0 matches.
- re-check of all smol-constraints rows against their parsed constraints on the final text: 0 failures. Tulu role-framed openers in final rows: 0. Non-ASCII characters (typographic punctuation such as curly quotes and dashes) are present in 440 rows as in the S1 arm (the screen rejects non-ASCII alphabetic text, not punctuation).
- Not done: semantic/paraphrase contamination review (same status as S1).

## Samples
### 15 random kept rows (first 200 chars)
- `smoltalk_train0` (S1 v3 c96 mix)
  - U: How do you utilize concision in your response when editing a document to make sentences more impactful and clear?
  - A: When editing a document to make sentences more impactful and clear, I focus on eliminating unnecessary words and phrases while preserving the original message. This can be achieved by using active voi...
- `ultrachat_sft0` (S1 v3 c96 mix)
  - U: How do you make the dressing for the watermelon salad, and how can you adjust the flavor to your liking? Answer according to: A characteristically bright, zingy salad from the Australian chef and food...
  - A: To make the dressing for this watermelon salad, you will need garlic, chilli, sugar, lime juice, fish sauce, and oil. First, pound the garlic, chilli, and sugar in a pestle and mortar to create a coar...
- `smolcon` types=keyword_frequency,keywords:include,length_sentences
  - U: Your response should contain at least 3 sentences. Include keywords [nature, beauty, peace] in the response. In your response, the word [nature] should appear at least 2 times.  /  / What is the signi...
  - A: Nature plays a vital role in our daily lives by providing us with essential resources such as air, water, and food. Beyond its practical value, nature also brings beauty and peace into our lives, enha...
- `smolcon` types=bullets:exact,end_phrase,keywords:include,length_sentences
  - U: Your response should contain at least 3 sentences. The response must contain exactly 2 bullet points. Include keywords [travel, vacation, destination]. Finish your response with this exact phrase "Loo...
  - A: When planning a *travel* experience, it's important to choose the right *destination* that suits your interests and preferences. A well-chosen *vacation* spot can make your trip truly memorable and re...
- `ultrachat_sft0` (S1 v3 c96 mix)
  - U: How does the idea of the Astral Plane relate to the concept of imagination?: The Astral Plane is the land of dreams and the world of imagination. It is a timeless place where all things are possible a...
  - A: The Astral Plane and imagination are closely related because both involve the ability to create and visualize something that doesn't necessarily exist in the physical world. In the Astral Plane, peopl...
- `smolcon` types=length_words
  - U: I would like to know more about the history of the Internet. Can you provide a brief overview, but make sure your response is less than 100 words?
  - A: The Internet originated from ARPANET, a project funded by the U.S. Department of Defense in 1969. It aimed to create a network that could maintain communications during a nuclear attack. Over time, th...
- `oasst1` (S1 v3 c96 mix)
  - U: Could you list the three largest countries in Europe for me?
  - A: The three largest countries in Europe by area are Russia, France and Sweden.
- `smoltalk_train0` (S1 v3 c96 mix)
  - U: How do I develop a main character's backstory without it feeling forced?
  - A: Developing a main character's backstory can be a delicate process, as you want to create depth and richness without overwhelming the reader or feeling like you're info-dumping. One approach is to thin...
- `smolcon` types=length_sentences
  - U: I need to write a summary of a recent article I read about climate change. The article discussed the impact of rising temperatures on global ecosystems and the urgent need for international cooperatio...
  - A: Certainly! The article highlights the significant impact of rising global temperatures on ecosystems worldwide. It emphasizes how increased temperatures are leading to habitat loss, species extinction...
- `tulu_if` types=punctuation:use no comma
  - U: Write a four-bar chord progression using jazz chords that includes a diminished seventh chord and a dominant seventh chord. Use no comma in your notation.
  - A: Dm7 G7 Cmaj7 Bdim7
- `tulu_if` types=in english and capital
  - U: Create a catchy headline for my blog post about the new sushi bar that I will use to captivate my followers, ensuring the headline is in ENGLISH AND ALL CAPITAL LETTERS.
  - A: SAVOR THE SENSATION: DISCOVER THE NEW SUSHI BAR TAKING THE TOWN BY STORM!
- `smoltalk_train0` (S1 v3 c96 mix)
  - U: What are business competencies.
  - A: Business competencies refer to the skills, abilities, and knowledge that an organization or an individual within that organization possesses, which enable them to perform specific business functions e...
- `ultrachat_sft0` (S1 v3 c96 mix)
  - U: Explain the political message of the film V for Vendetta.
  - A: V for Vendetta is a political thriller film about a dystopian future where the UK has become the fascist Norsefire party. The movie is a brilliant commentary on the importance of individual freedom an...
- `ultrachat_sft0` (S1 v3 c96 mix)
  - U: That mimosas are inherently messy. For those who look down. The last line was powerful and said it all, discreetly and softly hidden within your poem Thanks! The last line brought a chuckle. This beau...
  - A: The poem suggests that mimosas are messy, but it does not give any specific examples or reasons why. However, some readers may have personal experiences or observations that lead them to agree with th...
- `ultrachat_sft0` (S1 v3 c96 mix)
  - U: Can you explain the difference between major traditions and ethno-logical cultures, and how they are defined? / Generate according to: The Encyclopedia of Prehistory represents also defined by a somew...
  - A: Major traditions and ethno-logical cultures are two different approaches to categorizing societies and cultures in the past.

### 10 dropped rows (first 160 chars)
- `2_role_framing` / tulu_prompt_opens_with_role_framing
  - U: As a car salesman who works closely with an auto repair shop for pre-sale inspections and tune-ups, I need a summary of the last month's service records. Please...
  - A: ```json / { /   "Monthly Summary": { /     "Total number of cars inspected": 120, /     "Total number of cars tuned-up":...
- `4_constraint_parse` / tulu_tags_not_truncation_safe:keywords:frequency
  - U: Analyze the given corpus of economic news articles and identify sentences where the word "inflation" appears at least twice, the word "market" appears at least ...
  - A: To fulfill the instruction, I would need access to a corpus of economic news articles. However, as I am unable to browse...
- `3_ifeval_8gram` / user_turn_shares_8gram_with_ifeval_key_3001:is there anything else i can help wi
  - U: Your response should contain at least 4 sentences. Include keywords: birthday, balloons, cake, party. Also, the word "balloons" should appear at least 3 times. ...
  - A: Certainly! To make your birthday party truly special, consider decorating the venue with colorful balloons. Balloons can...
- `3_ifeval_8gram` / assistant_turn_shares_8gram_with_ifeval_key_3001:is there anything else i can he
  - U: Your response should contain at least 3 sentences. Include keywords [summer, vacation, beach] in the response. In your response, the word [beach] should appear ...
  - A: During a summer vacation at the beach, you can engage in a variety of fun and relaxing activities. You can build sandcas...
- `4_constraint_parse` / unfilled_template_slot
  - U: Answer with [relation] [num_words] words. The relation is "at least" and the number of words is 150. /  / The prompt is: "Explain the concept of artificial inte...
  - A: Artificial intelligence AI refers to the simulation of human intelligence in machines that are programmed to think and l...
- `4_constraint_parse` / no_constraint_recognised
  - U: What are the benefits of regular physical activity? Your response should contain at least 5 keywords: health, fitness, stress, energy, longevity. / 
  - A: Regular physical activity offers numerous benefits that significantly enhance overall health and fitness. Engaging in co...
- `4_constraint_parse` / tulu_fragile_text_cue:highlight
  - U: Write a brief summary of Kim Jong-un's leadership style and its impact on North Korean society, highlighting three key policies he has implemented. Ensure the s...
  - A: kim jong-un's leadership style is characterized by authoritarianism, a focus on military strength, and a centralized gov...
- `4_constraint_parse` / residual_cue:title
  - U: I need a response that includes a title and a postscript. The title should be <<Understanding the Basics>>, and the postscript should start with P.S. Also, the ...
  - A: <<Understanding the Basics>> /  / The fundamental principles of quantum mechanics include the wave-particle duality whic...
- `6_finish` / truncation_breaks:length_sentences
  - U: Can you provide a detailed explanation of the water cycle, including the major processes involved? Your response should contain at least 5 sentences. Include a ...
  - A: The water cycle, also known as the hydrological cycle, is a continuous process by which water circulates through the Ear...
- `5_original_violates_constraint` / violates:keywords:include
  - U: Can you please provide a brief summary of the benefits of using solar energy in [city] while ensuring your response is at least 100 words and contains at least ...
  - A: "Solar energy offers numerous benefits for [city] residents and businesses. Firstly, it is a clean and renewable resourc...

## Where things are
- Compiled dir (Mac): `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/compiled_s2if_c96`; WRX80: `T:\z-scratch\t64q1\data_sft_english_screened_s2if_c96` (not E:); copy verified SHA-identical to the Mac files.
- `build_manifest.json` SHA256 (the queue pin) = `a1b4c44e32c77d897fdfb0969026f9eaf40977690d78c5d2e5ea44fe41384a66`.
- Other file SHA256: train_dialogue.bin `25de729d2fd21d9a...`, train_dialogue.assistant_mask.bin `9d64ee831556ea9437...`, train_dialogue.doc_spans.jsonl `f6eb2662a9678f8b...`, val_dialogue.bin `6abdefc6d7afa218...`, val_dialogue.assistant_mask.bin `892623a21a336889...`, val_dialogue.doc_spans.jsonl `37f94e137fefbeb5...` (full values in `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/s2if_logs/mac_sha256.txt`).
- Raw logs (Private, not in git): `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/s2if_logs/` (prep_drops.jsonl and finish_drops.jsonl list every dropped row with reason; screen/refine logs; audit.json; type stats; the 541-prompt IFEval copy).
- Queue specs: `experiments/t64_quality/queue_long_v2_append_wave21_s2if.json` (L97f on L231, L97e on L220, each 200 steps, with eval_sampled, factual and ifeval companions; validated with validate_append_entry; not appended). Explicit `_factual` rows are included, so append WITHOUT `--with-factual-eval`.
- Environment: Python 3.12 venv with lingua-language-detector 2.2.0; the same data is byte-identical across two full rebuilds (langdetect seeded).


---

# v2 decontamination build (coordinator decision, 2026-10-17)

Rule: overlap with IFEval *prompts* is forbidden, overlap of constraint *types* is allowed. v1 above is kept as is. Dir \`data_sft_english_screened_s2if_v2_c96\`.

## Decontam v2 method
Template spans = (a) every 8-gram of every string constant in the official \`instruction_following_eval/instructions.py\` (instruction descriptions, with \`{placeholders}\` as split points) at the pinned commit, plus (b) every 8-gram occurring in >=5 distinct IFEval prompts. Template tokens are removed on both sides (rows and IFEval prompts); any remaining 8-gram shared inside the surviving runs, in any turn, hard-drops the row. Near-duplicates are also dropped: 5-gram-shingle Jaccard >= 0.5 of the normalized user prompt against any of the 541 prompts. Everything else is unchanged (same screens, 96-token clean-EOS truncation, constraint-survival rule, Tulu allowlist, 1:1 S1 c96 mix, S1 pool also v2-decontaminated). Code: \`Decon\` in \`build_s2if_candidate_v1.py\`.

## Hits under both rules (rows entering decontam, before parse)
| source | v1 hit and v2 hit | v1 hit, v2 clear | both clear |
|---|---|---|---|
| smol-constraints (36,236 minus nothing) | 18,910 | 10,681 | 6,645 |
| Tulu IF (27,004 after role-framing drop) | 1,313 | 522 | 25,169 |
Under v2 the drops are 18,897 topic-8-gram + 13 Jaccard (smol) and 1,299 + 14 (Tulu); the residual smol hits are mostly instruction-style sentences longer than the masked template spans (the IFEval prompts contain many task sentences such as "Write a response to the following user query ..."). Final v2 corpus: **0 rows hit under the v2 rule** (audit). 1,657 final rows still share a raw 8-gram with an IFEval prompt (the v1 rule), by design. Locked-48, factual-700 and SmolTalk test hashes: 0 hits (unchanged screen, re-audited).

## Boundary sample: 10 rows kept by v2 (at decontam) but dropped by v1 (400 saved in \`s2if2_logs/prep/boundary_kept_v2_dropped_v1.json\`; some are lost later by parse/truncation)
- shared v1 8-gram: `must contain a title, wrapped in double angular`
  - U: Your answer must contain a title, wrapped in double angular brackets, such as <<poem of joy>>. Your response should contain at least 3 sentences. The response must contain at least 2 placeholders repr
- shared v1 8-gram: `must contain a title, wrapped in double angular`
  - U: Your response should contain at least 4 sentences. Your ENTIRE response should be in lowercase letters. no capital letters are allowed. in your response, the word "i" should appear at least 3 times. i
- shared v1 8-gram: `must contain a title, wrapped in double angular`
  - U: Your ENTIRE response should be in English, and in all lowercase letters. no capital letters are allowed. your response should contain at least 150 words. answer with at least 10 sentences. your answer
- shared v1 8-gram: `must contain a title, wrapped in double angular`
  - U: Your response should contain at least 3 sentences. Include keywords [nature], [travel], and [adventure] in the response. In your response, the word [travel] should appear at least 2 times. Your answer
- shared v1 8-gram: `is there anything else i can help with?`
  - U: Write a response to the following user query, adhering to the specified constraints: /  / What are the top 5 most visited tourist attractions in [city]? Please provide the names and a brief descriptio
- shared v1 8-gram: `should be in english, and in all lowercase`
  - U: Your response should contain at least 3 sentences. At the end of your response, please explicitly add a postscript starting with "P.S." Your answer must contain a title, wrapped in double angular brac
- shared v1 8-gram: `must contain a title, wrapped in double angular`
  - U: Your response should contain at least 3 sentences. Include keywords [coffee, morning, ritual]. In your response, the word "coffee" should appear at least 2 times. Your answer must contain a title, wra
- shared v1 8-gram: `should be in english, and in all lowercase`
  - U: I need help organizing my study schedule for the upcoming exams. Can you provide some tips on how to manage time effectively while studying?  /  / Your response should contain at least 3 sentences. Yo
- shared v1 8-gram: `at least 2 placeholders represented by square brackets,`
  - U: Your response should contain at least 3 sentences. The response must contain at least 2 placeholders represented by square brackets, such as [address]. Provide a detailed explanation of how to [verb] 
- shared v1 8-gram: `must contain a title, wrapped in double angular`
  - U: Your response should contain at least 4 sentences. It should contain at least 2 placeholders represented by square brackets, such as [address]. Your answer must contain a title, wrapped in double angu

## Counts
Funnel after decontam: smol-constraints 6,645 + 10,681 = 17,326 pass; parse drops 4,889 (residual cue 3,734, unfilled slot 735, unrecognised 180, bad keywords 164, bad quantity 76); original-violates 768; 11,669 enter the Lane M screen. Tulu: 27,004 - 1,313 = 25,691; tags not truncation-safe 23,404; text cue 649; 1,638 enter the screen. Truncation stage: 9,961 in, 1,740 no clean cut, 4,116 truncation breaks a constraint, **4,105 kept** (3,166 smol-constraints + 939 Tulu; 3,260 unchanged, 845 truncated). Mix 4,105 constraint : 4,105 S1 v3 c96 (S1 pool 20,207 after removing 2,956 v2 hits and 9,371 length/format-cue prompts) = 1:1. Per-type tables: \`s2if2_logs/prep/prep_type_stats.json\`, \`s2if2_logs/finish/finish_type_stats.json\`.

Compiled: 7,783 train + 398 validation documents (4.9% validation, split by prompt group, overlap 0; the builder removed 22 exact duplicates); train 1,853,528 tokens (960,150 assistant-target), validation 92,927 (48,124); clean EOS 8,181 / 8,181 (100%); assistant tokens median 80 / mean 73.5 / max 96 (smol-constraints), median 48 / mean 46.1 (Tulu), median 71 / mean 66.6 (S1 half), none over 96.

**Held-out split (separately):** validation = 147 smol-constraints (template-style) + 48 Tulu IF (non-template) + 204 S1 c96 = 399 rows -> 398 documents; train = 3,019 + 891 + 3,901. **Non-template (Tulu-style) rows:** 939 total (891 train, 48 validation). These rows carry no IFEval template wording (only case/comma/exclude-words/title constraints), so any lift attributable to them is not template familiarity; report IFEval-lite for the arm together with the factual and sampled evals, and treat validation NLL per source (smol vs Tulu vs S1) rather than pooled.

## Eval caveat
v2 trains on IFEval-style wording (instruction templates are allowed overlap), so IFEval-lite gains partly measure template familiarity, not only constraint-following in general. The 541 IFEval prompts themselves (topic/task content) are excluded.

## Location, SHA, jobs
- Mac: \`/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/compiled_s2if_v2_c96\`; WRX80: \`T:\z-scratch\t64q1\data_sft_english_screened_s2if_v2_c96\` (SHA-identical, v1 untouched). \`build_manifest.json\` SHA256 \`aae0e8b986883def7e60ed8e9a673bce62c4a4b1de81089d63d3562ef784ad67\`; train_dialogue.bin \`43d0be0f1feda915...\`, val_dialogue.bin \`dca3be13f5e57d79...\` (all in \`s2if2_logs/mac_sha256.txt\`). Raw logs: \`/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/s2if2_logs/\`.
- Queue: \`experiments/t64_quality/queue_long_v2_append_wave21b_s2if_v2.json\`: L97g_s2if_v2_c96_on_L231 and L97h_s2if_v2_c96_on_L220, 43 steps each (3 x 1.85M tokens / 131,072 positions per step = 42.4, rounded up; far below the 800 cap, a few minutes each) with eval_sampled, factual and ifeval companions; validated, not appended; append without \`--with-factual-eval\`.
