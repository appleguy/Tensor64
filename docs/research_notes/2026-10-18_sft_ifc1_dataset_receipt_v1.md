# IFC1 teacher-IF SFT dataset: build receipt (2026-10-18)

Data dir `data_sft_english_screened_ifc1_c96` (same format, frozen 8192 tokenizer `1e2fcb26...`, `build_document_disjoint_corpus_v2`, val_ppm 50000 as S2-IF v2). Candidate only: no GPU job launched, queue not appended, nothing on E:. Research-only (raw-source rights unreviewed). Spec: `2026-10-18_glm_flash_wrx80_p2_grade_v1.md`.

## Method (S2-IF v2 pipeline reused; adapter `training_material/instruct/build_ifc1_candidate_v1.py`, S2-IF code unmodified)
Input `if-constraints-v1/ifc1_artemis_v1/verified/sft.jsonl` (16,958 checker-passing teacher rows). **System prompt dropped** (S2-IF v2 rows are `[user, assistant]` only; the IFC1 generator prompt is not training text). prep: all `constraint_results` true, then `Decon` v2 (IFEval-541 prompts, template spans masked, 8-gram + Jaccard>=0.5) -> `screen_existing_sft_v1` (refusal, English/code/math/PII, locked-48 + factual-700, SmolTalk-test hash lock, dedup) -> `refine_screened_v2` -> `refine_screened_v3` -> finish: hard 96-token cap by DROPPING (no truncation) + general rows from the S1 v3 c96 pool (same v2 decontam and length/format-cue rules as S2-IF v2; pool 20,207, identical to v2), `random.Random(1996).sample` of round(0.25 x constraint rows) -> document-disjoint v2 compile.

## Funnel (constraint rows)
16,958 in; IFEval decontam rejects 0 (topic 8-gram 0, Jaccard 0; constraint types allowed, prompts of this generator do not overlap IFEval 541); constraint_results false 0; screen -50 (disclaimer boilerplate 26, math 17, harm/safety moralizing 6, language confidence 1) -> 16,908; refine v2 0; refine v3 -4 (low English function words) -> 16,904; **cap >96 tokens: -887 dropped** -> **16,017 kept**. Final-row re-check: v2 rule hits 0 (sanity: an IFEval prompt is detected); 2 rows share a raw v1-style 8-gram (allowed under v2 rule).

## Mix, tokens
16,017 constraint + 4,004 general (S1 v3 c96) = 20,021 dialogues, 80.0:20.0. Compiled 19,047 train + 974 val documents (split by prompt group, 0 exact duplicates removed). Train 3,057,907 tokens (1,474,886 assistant-target); val 155,566. Assistant tokens (no EOS): constraint median 51, mean 49.4, p90 72, max 96; general median 70, p90 91; **all median 53, p90 80, max 96** (target <=70 met). Epoch = 23.33 steps of 131,072 positions.

## Where things are
- Mac `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/compiled_ifc1_c96`; WRX80 `T:\z-scratch\t64q1\data_sft_english_screened_ifc1_c96`, all 7 files SHA-256 identical (Mac `zhash`, WRX80 PowerShell `Get-FileHash -Algorithm SHA256`).
- `build_manifest.json` SHA256 (queue pin) `63e365f066c820d188fcf2d9a42e0d7f3ea26ef7563b6b6339ec1a6d79271f5c`; train_dialogue.bin `04b14eef8bc9462a...`, val_dialogue.bin `b2600684ef237570...` (full list `ifc1_logs/mac_sha256.txt`).
- Logs (Private): `.../t64-instruct-english-20261015/ifc1_logs/` (prep, screen, refine, finish, answer_token_stats.json).
- Queue spec (not appended): `experiments/t64_quality/queue_long_v2_append_wave27_ifc1_teacher_sft.json`: L97i e1 = 24 steps, L97j e2 = 47 steps on L231, each with eval_sampled, factual, ifeval; validated with `validate_append_entry`; append WITHOUT `--with-factual-eval`. Gate: IFEval-lite prompt-strict >= .15, instr-strict >= .24, MC600 >= .28, EOS >= 98%, median <= 80.
- Caveat: the teacher answers are one generator's style on IFEval-like instruction wording; IFEval-lite gains partly measure template familiarity.
