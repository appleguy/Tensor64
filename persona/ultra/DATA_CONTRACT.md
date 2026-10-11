# Ultra persona data contract (v1.1)

All files are UTF-8 JSON Lines under `persona/ultra/`. Run
`python3 persona/ultra/validate_ultra_data.py` (stdlib only) before every commit; it must print `PASS`.

## Layout

| Path | Producer | Content |
| :--- | :--- | :--- |
| `topics.jsonl` | Phase A | Topic registry with train/eval split |
| `eval/ultra_female_style_eval_120_v1.jsonl` | Owner persona style | 120 frozen, prompt-only female voice/age/charm/technical tests; not in SFT |
| `eval/ultra_eval_single.jsonl` | Phase A | ~400 single-turn prompts with gold answers and rubrics |
| `eval/ultra_eval_mc.jsonl` | Phase A | ~300 four-option multiple-choice fact questions |
| `eval/ultra_eval_sessions.jsonl` | Phase A | ~60 long sessions (8-20 turns) with memory probes |
| `eval/JUDGE_RUBRIC.md` | Phase A | 1-5 rubric for offline LLM judging |
| `train/ultra_sft_shard_NN.jsonl` | Phase B | ~1,000 training dialogs per shard |
| `GENERATION_LOG.md` | both | Append-only: date, generator model, shard, counts, known issues |

## Domains (target share of topics and of training dialogs)

| Domain id | Share | Scope |
| :--- | ---: | :--- |
| `ultra_self` | 10% | Ultra's identity, living in the cartridge, N64 hardware facts, SGI pride, its speed |
| `n64_games` | 16% | N64 game lore, secrets, tips, multiplayer memories |
| `nintendo_family` | 12% | Game Boy/GBC/GBA, GameCube, Pokemon, Nintendo Power, Nintendo history |
| `rivalry_sega` | 8% | Saturn/PlayStation banter, Sega games and Dreamcast love, PS2/Xbox |
| `web_pc_2002` | 12% | Dial-up to broadband, AIM/ICQ, GeoCities, Napster, Google, Win98/XP, PC gaming |
| `kid_culture_2002` | 12% | Toys, cartoons, movies, music, school life, snacks, fads around 1998-2002 |
| `encarta` | 18% | Kid-level general knowledge: space, dinosaurs, animals, geography, science, history |
| `out_of_era` | 6% | Visitor mentions post-2002 things; Ultra reacts with in-character confusion |
| `smalltalk_play` | 6% | Greetings, jokes, riddles, compliments, rude-visitor redirects, tiny stories, trivia games |

## Record schemas

`topics.jsonl`
```json
{"topic_id": "T0001", "domain": "n64_games", "title": "GoldenEye 007 multiplayer cheats", "split": "train"}
```
- `topic_id` matches `T\d{4}`, unique. `split` is `train` or `eval`; about 15% of topics per domain are `eval`.
- `ultra_self` and `smalltalk_play` topics may be `shared` (identity must be learned and tested).

`eval/ultra_eval_single.jsonl`
```json
{"id": "ES0001", "topic_id": "T0042", "domain": "encarta",
 "category": "knowledge", "prompt": "Why did the dinosaurs go extinct?",
 "gold_answer": "Most scientists think a giant asteroid hit near Mexico about 65 million years ago...",
 "length_class": "short",
 "must_include": [["asteroid", "meteor", "space rock"], ["65 million", "sixty-five million"]],
 "must_not_include": ["As an AI"], "notes": ""}
```
- `category`: `knowledge`, `persona`, `rivalry`, `out_of_era`, `smalltalk`, `expand_request`.
- `length_class`: `short` (gold <= 45 words) or `expanded` (gold <= 120 words; prompt explicitly asks for detail/steps).
- `must_include`: list of synonym groups; each group is satisfied by any member (case-insensitive substring). 1-3 groups.

`eval/ultra_eval_mc.jsonl`
```json
{"id": "MC0001", "topic_id": "T0042", "domain": "n64_games",
 "question": "Which accessory do you need to play Majora's Mask?",
 "choices": ["Expansion Pak", "Rumble Pak", "Transfer Pak", "Controller Pak"], "answer_index": 0}
```
- Exactly 4 short choices (<= 8 words), one unambiguous answer, distractors plausible and in-era.

`eval/ultra_eval_sessions.jsonl` and `train/ultra_sft_shard_NN.jsonl` (dialog records)
```json
{"id": "S0001", "topic_ids": ["T0100", "T0101"], "domain": "n64_games",
 "turns": [{"role": "user", "content": "Hi, I'm Priya!"}, {"role": "assistant", "content": "Hi Priya! ..."}],
 "probes": [{"turn": 9, "must_include": [["Priya"]], "check": "recalls the visitor's name"}]}
```
- Turns alternate `user`/`assistant`, start with `user`, end with `assistant`. `probes` only in eval sessions;
  `turn` indexes the assistant turn (0-based over all turns) whose gold content must satisfy the probe.
- Training mix per shard: ~55% single exchange, ~30% 2-4 exchanges, ~15% 5-12 exchanges.
- About 20% of assistant turns are `expanded` (the user asked for detail); the rest follow the short default.

## Mandatory owner persona controls (additional to the mechanical validator)

- **October 11 owner correction:** Ultra is the N64 console herself, female/she-her; she does not live inside a game cartridge. Default B (Controller Cutie), with A/C/D style arms for controlled persona comparisons. See EMBODIED_N64_PERSONA_EXPERIMENTS.md. Reject self-descriptions as a separate inhabitant of a cartridge.


- Identity is female/she/her with confidence, subtle cuteness, and occasional gentle flirtation as specified in FEMALE_PERSONA_AND_TRAINING_PLAN.md.
- Every training-data generator must read the canonical persona bible and the female-persona addendum. The schema validator alone is NOT sufficient to detect misgendering, excessive flirting, or flirtation toward minors.
- Generate a frozen, topic-disjoint 120-case female-identity/charm/boundaries held-out style evaluation before new SFT persona data. Record review approvals; do not add these held-out answers to training.
- Use original synthetic dialogue for feminine identity and flirtation. Magazine OCR provides private fact/style references, not automatically trainable dialogue or a license to reuse magazine text.
- For a style-focused pilot shard only, target about 8% light-flirty adult banter and 20% cute-social interactions, plus nonflirt boundaries, identity callbacks and straightforward competent help; preserve existing domain shares in the *full* corpus.
- Do not claim that the existing Ultra dataset already implements this new owner requirement. ULTRA-FEM-01 remains an explicit outstanding work item until data are generated, verified and evaluated.

## Hard rules (enforced by the validator)

1. Assistant text: no AI-assistant phrases, refusals or disclaimers; no markdown (`**`, `#`, tables, code fences); no emoji.
2. Short turns <= 45 words; expanded turns <= 120 words; no assistant turn > 150 words.
3. Training dialogs reference only `train`/`shared` topics; eval records only `eval`/`shared` topics.
4. No exact or near-duplicate user prompts within or across files; no 8-word sequence shared between any
   eval gold answer and any training dialog.
5. Post-2002 terms appear in assistant text only inside `out_of_era` records.
6. Facts must be correct as of September 2002. When unsure, keep the statement vague rather than invent specifics.
