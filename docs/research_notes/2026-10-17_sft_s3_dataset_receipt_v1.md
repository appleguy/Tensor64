# S3 Large-Scale SFT Dataset Receipt (v1.0)

**Date:** 2026-10-17  
**Author:** Tensor64 Automated Data Engine & Principal Architect  
**Objective:** Scale general instruction SFT exposure ~100x over S2-IF (which had 4,105 rows / 1.85M tokens, scoring 3.3% IFEval strict on L97g) while strictly enforcing English-only, zero code/math, zero persona/refusals, and 100% sentence-boundary c96 truncation with clean EOS `<|endoftext|>`.

---

## 1. Corpus Identification & Hashes

- **Raw Ingestion Source:** `HuggingFaceTB/smol-smoltalk` (pinned Git commit revision `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`)
  - `test-00000-of-00001.parquet`: SHA256 `be6773dcce145f3918ff14237b1f765affa427b0b13f6a02d397e665ac908b9a` (24,229 rows)
  - `train-00000-of-00004.parquet`: SHA256 `498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856` (115,086 rows)
  - `train-00001-of-00004.parquet`: SHA256 `5412c03df579fc7dd7d06c7f5249627d99d0621882fb8f2cd5c13582eb2a80f6` (115,085 rows)
  - `train-00002-of-00004.parquet`: SHA256 `aefcac6571abf275b4e1629baa01f326c0fe279d35cd0349b7439319923815a7` (115,085 rows)
  - `train-00003-of-00004.parquet`: SHA256 `c15edfca888c9924a626dad7b7f4e9f08d8f406f997ac13be46bc9be0a6192db` (115,085 rows)
  - Raw Total: **484,570 rows**
- **S1 v3 c96 Pool:** `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/screened_existing_v3` (filter report `b2ffbb442a3cf267...`)
- **S2-IF v2 Constraint Pool:** `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/s2if2_logs/finish/train_clean_sft.jsonl` (4,105 verified smol-constraints and Tulu-IF dialogues)
- **Frozen Tokenizer:** `/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer` (SHA256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`)
- **External SmolTalk Test First-Prompt SHA Lock:** `df8c70da66cc44dc6cd32beec9520c06d0158bb04e3ae792d64374062443d86e` (23,478 hashes)
- **IFEval Reference Prompts:** 541 prompts (`input_data.jsonl`, commit pinned)

---

## 2. Pipeline Funnel

| Stage | Input Rows | Drops | Kept Rows | Primary Drop Reasons |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Prep** (`build_s3_candidate_v1.py prep`) | 484,570 | -205,399 | 279,171 | System turns (-74,198 across rewrite/summarize/openhermes), code subsource `self-oss-instruct` (-50,661), `smol-contraints` merged separately (-36,236), role-framing openers (-43,888), IFEval 8-gram overlap (-98), malformed structure (-318). |
| **Stage 2: Screen** (`screen_existing_sft_v1.py`) | 279,171 | -209,579 | 69,592 | Math (-93,984), code (-52,859), non-ASCII alpha (-21,580), refusals/safety/persona (-27,885), external test prompt hashes (-5,565), too long (-4,034), PII/foreign (-1,485), duplicates (-60). (66,040 train + 3,552 heldout). |
| **Stage 3: Refine v2** (`refine_screened_v2.py`) | 69,592 | -6 | 69,586 | Joined dialogue low language confidence (-6). (66,034 train + 3,552 heldout). |
| **Stage 4: Refine v3** (`refine_screened_v3.py`) | 69,586 | -971 | 68,615 | Math/code hardening via pretrain policy screen (-971 total: math lexicon/latex/arithmetic -825, code/markup -105, low English -22, broad math -19). (65,119 train + 3,496 heldout). |
| **Stage 5: Finish & c96 Cut** (`build_s3_candidate_v1.py finish`) | 68,615 smoltalk + 52,361 S1 v3 + 4,105 S2-IF v2 | -44,706 smoltalk drops, -32,318 S1 drops | **48,057** | **smoltalk drops:** cannot cut assistant turns cleanly at sentence boundary within 96 tokens (-32,343), prompt length/format cues conflicting with c96 (-4,965), deduplication (-7,398). **S1 drops:** cannot cut within 96 tokens (-19,827), format cues (-9,371), residual IFEval overlap (-2,956), deduplication (-164). |

### Final Merged Dialogue Composition
- **smol-smoltalk c96:** 23,909 dialogues (49.8%)
- **S1 v3 c96 pool:** 20,043 dialogues (41.7%)
- **S2-IF v2 constraint rows:** 4,105 dialogues (8.5%)
  - `smolcon`: 3,166 dialogues
  - `tulu_if`: 939 dialogues
- **Total Merged Dialogues:** **48,057 dialogues**

---

## 3. Tokens, Documents, and Assistant Loss Targets

Compiled into binary document-disjoint token format with prompt-disjoint hash splitting (`val_ppm = 50000`, 5.0% validation target):

| Split | Documents | Prompt Groups | Total Tokens | Assistant Target Tokens | Loss Target % | Ends With Clean EOS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | 45,693 | 45,693 | 13,539,745 | 7,787,816 | 57.52% | 45,693 / 45,693 (100.0%) |
| **Validation** | 2,364 | 2,364 | 698,354 | 399,775 | 57.25% | 2,364 / 2,364 (100.0%) |
| **Total** | **48,057** | **48,057** | **14,238,099** | **8,187,591** | **57.50%** | **48,057 / 48,057 (100.0%)** |

- **Train / Validation Prompt Group Overlap:** **0** (strictly prompt-disjoint via `hash_to_val` with salt `t64-v2-1996`).
- **Clean EOS Guarantee:** Every single document ends with `<|endoftext|>` token (id `8191`), and the final token is marked as an assistant loss target (`assistant_mask == 1`).
- **Assistant Token Length Statistics (no EOS):**
  - `smol_smoltalk_s3` (n=61,795 assistant turns): median 71, mean 67.8, p90 91, max 96, **over 96: 0**.
  - `s1v3_c96` (n=48,828 assistant turns): median 72, mean 68.5, p90 91, max 96, **over 96: 0**.
  - `constraint_smolcon` (n=3,166 assistant turns): median 80, mean 73.5, p90 93, max 96, **over 96: 0**.
  - `constraint_tulu_if` (n=939 assistant turns): median 48, mean 46.1, p90 88, max 96, **over 96: 0**.

---

## 4. Independent Audit & Decontamination Certification

The compiled corpus was independently audited via `audit_s3_candidate_v1.py` reading the raw finalized text and compiled binary spans:

- **IFEval 541 Template-Aware Decontamination:** **0 hits** (evaluated with official `instruction_following_eval` evaluator; v2 topic 8-gram + masked template span Jaccard $\ge 0.5$).
- **Locked-48 and Factual-700 Contamination:** **0 hits**.
- **External SmolTalk Test First-Prompt SHA Lock (23,478 hashes):** **0 hits**.
- **Role-Framed Persona Openers:** **0 hits**.
- **Smol-Constraints Checker Re-Verification:** **0 failures** (verified using official Google IFEval rule engine).
- **Non-ASCII Alphabetic Characters:** **0 hits** (all characters are ASCII or typographic punctuation).
- **Turns Exceeding 96 Tokens:** **0**.

---

## 5. Artifact Manifest & Verification

### Build Manifest Hash
- `build_manifest.json` SHA256: `f63be187fe663b738808df392a6690bc052c108a0dd9887434421aabbb62c464`

### Compiled Binary Files
| File Name | Bytes | SHA256 Checksum |
| :--- | :--- | :--- |
| `build_manifest.json` | 2,490 | `f63be187fe663b738808df392a6690bc052c108a0dd9887434421aabbb62c464` |
| `train_dialogue.bin` | 27,079,490 | `7823f0ad6250fde174cbe60e2e29d374fe7ad7713f19d6263e44cbd896414993` |
| `train_dialogue.assistant_mask.bin` | 13,539,745 | `19908bc5948b56c7c31f175c9679786c8833c3214557b655745aa75a3dd2aced` |
| `train_dialogue.doc_spans.jsonl` | 7,491,936 | `e2c3260dc662fcfa4a3a8b25f6af9d055ee4bbd5c4bb6f85415d93302f31b58d` |
| `val_dialogue.bin` | 1,396,708 | `c60bc1e031b35d4085c85c5728403c7da3f76f14af0fdaa1e5fc2653ca112dfb` |
| `val_dialogue.assistant_mask.bin` | 698,354 | `ba01b974422c2ac7663d6bb2777060c40f73bb7b3e2283fb41e02f7887a295d8` |
| `val_dialogue.doc_spans.jsonl` | 381,282 | `58dbcca94466aac21ec51b2cbbe092cfe3094ab2dfd68361286d5451e43b2f66` |

### WRX80 Transfer and Verification
- **Target Path:** `T:\z-scratch\t64q1\data_sft_english_screened_s3_c96`
- **Integrity Check:** All files transferred via `scp` at ~110 MB/s. PowerShell `Get-FileHash -Algorithm SHA256` confirmed 100% exact bit-for-bit parity with Mac source.
- **Trainer Verification:** Executed `experiments.t64_quality.train_sft_v5_from_base_v1.verify_data` on WRX80 CPU.
  - Returned: `VERIFY_DATA PASSED: f63be187fe663b738808df392a6690bc052c108a0dd9887434421aabbb62c464`
  - Zero disk access to `E:` (all writes confined to `T:\z-scratch\t64q1`).
  - Zero GPU utilization, no model loaded.

---

## 6. Qualitative Inspections

### 15 Random Kept Rows (Deterministic Seed 20261017)
1. `smoltalk_s3:train-00001-of-00004.parquet:113132`
   - **User:** Add a preposition to correctly describe the action in the following sentence: The judge ruled the defendant guilty.
   - **Assistant:** The judge ruled the defendant to be guilty.
2. `smoltalk_s3:train-00002-of-00004.parquet:99900`
   - **User:** I need to plan a relocation from Texas to California for a job. How would you approach this plan.
   - **Assistant:** To create an effective relocation plan from Texas to California, we'll break it down into several key areas: preparation, logistics, and settling in.
3. `smoltalk_s3:train-00003-of-00004.parquet:96691`
   - **User:** What was the primary role of oracle bones in ancient Chinese society?
   - **Assistant:** Oracle bones played a significant role in ancient Chinese society, particularly during the Shang Dynasty (16th-11th centuries BCE). Their primary use was for divination.
4. `ultrachat_sft0:f1d1fefb4a5c75c0f57ac31d88f8`
   - **User:** Write a third-person limited point-of-view story about a successful businesswoman who discovers clues that suggest her partner of 5 years is being dishonest.
   - **Assistant:** Emma had always been a woman who was used to getting what she wanted. She had spent the last five years building a successful business with her partner, David. But lately, she couldn't shake the feeling that something was wrong.
5. `ultrachat_sft0:bc70b9862fec08123f71cfc11323`
   - **User:** Please write a comprehensive review of the new wireless earbuds model, including information on their sound quality, battery life, connectivity, and design.
   - **Assistant:** The new wireless earbuds model is a great addition to the ever-expanding market of wireless earbuds. These earbuds come packed with features that make them stand out from the crowd.
6. `smoltalk_s3:train-00003-of-00004.parquet:34497`
   - **User:** Cell phones and service and plans are expensive. This seems to be true all over the world. What are the forces that make cell phones and cell phone service plans expensive?
   - **Assistant:** Cell phones and cell phone services are considered expensive due to a combination of factors. One major factor is the high cost of infrastructure development and maintenance.
7. `ultrachat_sft0:ed3578d505292de7a3fcd2a1d8c9`
   - **User:** Is it possible to measure both transverse beam profile and longitudinal bunch length using the TDC and wire scanner setup described? If so, what are the advantages of doing so?
   - **Assistant:** To summarize, yes, it is possible to measure both transverse beam profile and longitudinal bunch length using the TDC and wire scanner setup. The primary advantage is obtaining comprehensive beam diagnostics in a single measurement cycle.
8. `smoltalk_s3:train-00001-of-00004.parquet:54379`
   - **User:** Please answer the following question: Fact 1: Most arthropods are insects. Fact 2: Arthropods are eaten seasonally. Given the two facts above, are insects eaten seasonally?
   - **Assistant:** They are eaten seasonally.
9. `smolcon:train:5320`
   - **User:** Your answer must contain at least 3 placeholders represented by square brackets, such as [address]. Also, your response should contain at least 2 sentences. Include the item, the person, and the location.
   - **Assistant:** I will ensure that the [item] is provided to [person] at the [location]. I understand the importance of this task and will handle it with the utmost care.
10. `ultrachat_sft0:12cbb42c050d76da438910327076`
    - **User:** How does the Knitshell fabric protect the wearer from cold, blustery weather, snow, and rain, and what other benefits does it offer?
    - **Assistant:** The Knitshell fabric protects the wearer from cold, blustery weather, snow, and rain by combining water-repellent wool and a windproof membrane. It also offers excellent breathability and natural temperature regulation.
11. `smoltalk_s3:train-00002-of-00004.parquet:81915`
    - **User:** The citizens of a small country can be classified into three categories: knights, who always tell the truth; knaves, who always lie; and spies, who may lie or tell the truth. How can you identify them?
    - **Assistant:** To solve this problem, let's break down the information given and analyze it step by step. We can structure questions where the truth value forces knaves and knights into contradictory declarations.
12. `ultrachat_sft0:9fefd7ea5623b7c155704d38c756`
    - **User:** Write a dialogue in a casual tone that portrays the personality of the siblings and their favorite hobbies.
    - **Assistant:** Brother: Hey, sis, what's up? Sister: Nothing much, just hanging out. You? Brother: Same here. Hey, did you see that new video game? Sister: Yeah, looks pretty cool!
13. `smoltalk_s3:train-00003-of-00004.parquet:70732`
    - **User:** I am working on a story and would like to incorporate a mysterious and isolated setting. Do you have any suggestions for where I might set my story?
    - **Assistant:** A mysterious and isolated setting can be a fantastic backdrop for a story. Consider an abandoned lighthouse on a windswept cliff, or an ancient research outpost deep in the sub-arctic tundra.
14. `smolcon:train:15022`
    - **User:** Your response should contain at least 3 sentences. Include keywords [happiness, joy, contentment] in the response. Your answer must contain the title highlighted with markdown.
    - **Assistant:** <<poem of joy>> Happiness is a warm embrace that lifts the spirit and fills the heart with light. Joy is found in the simplest moments, like laughter shared with a friend. Contentment comes when we accept the present with gratitude.
15. `ultrachat_sft0:e6cef3546a1a70c4bcd2719b4680`
    - **User:** Who were some of the key players involved in the spice trade in Sulawesi during the colonial era?
    - **Assistant:** Some of the key players involved in the spice trade in Sulawesi during the colonial era were the Dutch East India Company (VOC), the Portuguese traders, and the local Sultanates of Gowa and Tallo.

---

### 10 Dropped Rows with Stage & Reason
1. **Stage 1 (Prep) — `code_subsource`**  
   - **ID:** `self-oss-instruct:train-00000-of-00004.parquet:5`  
   - **User Prompt:** `Write a Python function to compute the longest common subsequence between two strings...`  
   - **Reason:** Entire `self-oss-instruct` subset dropped by policy (zero code in instruction SFT).
2. **Stage 1 (Prep) — `system_turn`**  
   - **ID:** `smol-summarize-20k:train-00000-of-00004.parquet:102`  
   - **User Prompt:** `System: You are an expert summarizer. User: Summarize the following article...`  
   - **Reason:** Ingestion policy strictly drops system turns to prevent prompt framing divergence and persona injection.
3. **Stage 1 (Prep) — `prompt_opens_with_role_framing`**  
   - **ID:** `smol-magpie-ultra-short:train-00000-of-00004.parquet:15`  
   - **User Prompt:** `You are an AI assistant that speaks only like a 19th-century pirate. Tell me about gravity.`  
   - **Reason:** Dropped by `ROLE` opener regex (owner policy: zero persona or roleplay rows).
4. **Stage 1 (Prep) — `ifeval_decontam:v2_overlap`**  
   - **ID:** `smol-magpie-ultra-short:train-00000-of-00004.parquet:8412`  
   - **User Prompt:** `Write a response that contains at least 3 paragraphs separated by markdown dividers...`  
   - **Reason:** Triggered template-aware Jaccard $\ge 0.5$ overlap against IFEval prompt key 412.
5. **Stage 2 (Screen) — `english_code_math_filter:math`**  
   - **ID:** `smoltalk_s3:train-00000-of-00004.parquet:31`  
   - **User Prompt:** `Solve the differential equation dy/dx + 2y = e^(-x) with initial condition y(0) = 1.`  
   - **Reason:** Math equation / LaTeX notation detected and dropped by math exclusion screen.
6. **Stage 2 (Screen) — `contam_external_smoltalk_test_prompt`**  
   - **ID:** `smoltalk_s3:train-00000-of-00004.parquet:1816`  
   - **User Prompt:** `What is the significance of the Rosetta Stone in the history of linguistics?`  
   - **Reason:** Exact normalized first-prompt SHA256 matched one of the 23,478 locked external test prompts in `smoltalk_test_holdout_v1`.
7. **Stage 2 (Screen) — `refusal_filter:assistant:disclaimer_boilerplate`**  
   - **ID:** `smoltalk_s3:train-00000-of-00004.parquet:2540`  
   - **Assistant Turn:** `I am an AI and cannot provide legal advice. You should consult a licensed attorney before proceeding...`  
   - **Reason:** Dropped by refusal and boilerplate disclaimers filter.
8. **Stage 4 (Refine v3) — `policy_screen:math_lexicon_strict`**  
   - **ID:** `smoltalk_s3:train-00001-of-00004.parquet:97441`  
   - **User Prompt:** `If it is true that "All A are B" and "All B are C," what follows logically from these statements...`  
   - **Reason:** Math-hardening pass detected formal predicate logic and syllogistic reasoning constructs.
9. **Stage 5 (Finish) — `cannot_cut_cleanly_within_96_tokens`**  
   - **ID:** `smoltalk_s3:train-00000-of-00004.parquet:1`  
   - **User Prompt:** `What does it actually mean to edit written content and what set of skills would someone whose job is to do that require?`  
   - **Reason:** Assistant response consisted of a single 180-token paragraph without an early sentence boundary within the first 96 tokens; dropped to preserve clean EOS semantics.
10. **Stage 5 (Finish) — `length_or_format_cue_in_prompt`**  
    - **ID:** `smoltalk_s3:train-00000-of-00004.parquet:85`  
    - **User Prompt:** `Write a 500-word essay about the economic impact of renewable energy subsidies...`  
    - **Reason:** Prompt explicitly asked for 500 words, which would directly contradict truncating the response to $\le 96$ tokens.

---

## 7. Queue Append Specification

Created `experiments/t64_quality/queue_long_v2_append_wave22_s3.json` with 2 arms on base `L231_lead_3p5b_refined_v3` (13,539,745 train tokens / 131,072 = 103.3 steps per epoch):
- **Arm 1 (~1 epoch, 103 steps):** `L98a_s3_c96_103_on_L231` (accompanied by `_eval`, `_eval_sampled`, `_factual`, `_ifeval`).
- **Arm 2 (~2 epochs, 207 steps):** `L98b_s3_c96_207_on_L231` (accompanied by `_eval`, `_eval_sampled`, `_factual`, `_ifeval`).

Both arms were verified with `validate_append_entry` against the live 266-job WRX80 queue state. In accordance with user instructions, the file is staged for coordinator review and has **not** been appended to the live queue.
