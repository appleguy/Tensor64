# IF constraint generator v1 receipt

- **Date:** 2026-10-17
- **Lane:** M (Models & Quality)
- **Handoff:** [`2026-10-17_if_constraint_generator_handoff_v1.md`](2026-10-17_if_constraint_generator_handoff_v1.md)

## Repository and upstream

The initial `git pull --autostash` reported `Already up to date.` During this work, `main` advanced concurrently; the latest base before this task's commit was `d6a0f826169f30a941bd0947b5b57a0c927070e3`, matching `origin/main`. The main-only guard passed, and the current execution cursor was reread after the advance.

IFBench was checked at commit [`1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d`](https://github.com/allenai/IFBench/tree/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d). Its pinned [`LICENSE`](https://github.com/allenai/IFBench/blob/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d/LICENSE) is Apache-2.0; the included copy hashes to `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`. The primary checker references were [`classic_instructions.py`](https://github.com/allenai/IFBench/blob/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d/ifbench/classic_instructions.py), [`instructions.py`](https://github.com/allenai/IFBench/blob/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d/ifbench/instructions.py), and [`instructions_util.py`](https://github.com/allenai/IFBench/blob/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d/ifbench/instructions_util.py).

The IFBench package dependency was not adopted: its distribution includes benchmark test examples and brings extra dependencies. The implementation adapts checker semantics only. Classic checker types delegate to the repository's IFEval-lite `check_one`; ten selected English OOD types use local standard-library checkers. No IFBench or IFEval prompt or packaged response was copied. The official IFEval input was loaded in memory for contamination checks and verified against SHA-256 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`.

## Build and artifacts

The package at `experiments/t64_quality/if_constraints_v1/` contains the composer, verifier, checker map, pinned tokenizer integration, synthetic tests, and IFBench attribution/license. It has 32 checker types: the 22 IFEval-lite classic types plus ten selected OOD types (`count:word_count_range`, `count:unique_word_count`, `count:conjunctions`, `count:numbers`, `sentence:keyword`, `count:pronouns`, `words:repeats`, `format:options`, `format:newline`, and `format:title_case`). `sentence:keyword`, `count:pronouns`, and `format:title_case` use local standard-library tokenization rather than IFBench's NLTK tokenizers; see `IFBench_NOTICE.md`.

The deterministic seed-20261017 build accepted 60,000 unique English template prompts after 67,117 attempts. The constraint-count mix is 24,000 / 24,000 / 12,000 (one / two / three constraints), producing 108,000 constraint instances. The 200-row sample is stratified 80 / 80 / 40. The full per-type histogram and 20 nearest generated survivors are in the private build stats. Pre-generation rejects were 7,116 generated duplicates and one shared 8-gram; the independent audit found zero contaminated combined system-plus-user prompts. Nearest-survivor ranking uses shared token 3-gram count then Jaccard overlap; it records generated prompts, not source benchmark text.

All data artifacts are outside Git at `/Volumes/NVM/Tensor64-Private/working/if-constraints-v1/`: `teacher_requests.jsonl` (70,907,305 bytes), `sample_200.jsonl` (236,813 bytes), and `build_stats.json` (10,980 bytes). The request records carry the system and user prompt, task and constraint metadata, a 96-token preferred target, and a hard 128-token cap. The private build's 80-word answer probe is 90 tokens under tokenizer SHA-256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`.

## Verification and limits

`verify.py` checks generated teacher responses and candidate near-misses for normalized exact and shared-8-gram contamination, including each response by itself and with its system/user context. It keeps checker-passing teacher answers as SFT and emits a DPO pair only when the rejected answer fails exactly one checker, fits the 128-token cap, and differs from the chosen answer by at most 15% in the pinned student tokenizer. Candidate contamination and response-policy rejects are counted in the verification report.

The system prompt requests English, plain prose, no code/math, and no generic refusal or safety disclaimers for these benign tasks; user-requested roleplay and “I'm not sure” remain allowed. The verifier uses the documented Lingua 2.2.0 detector for responses with at least 45 alphabetic characters, plus non-ASCII and known foreign-phrase checks at all lengths, and heuristic code/math/refusal screens. Short ASCII answers are not language-classified by confidence, and the policy screens are heuristics. A real-detector smoke check accepted an English sample and rejected a longer Spanish sample. No teacher generation or GPU run was performed; post-generation reject counts therefore remain pending actual teacher responses.

Validation on the synthetic suite: 10 tests passed. Python compilation passed. The full build and the independent artifact audit passed. The IFEval source prompts and all generated dataset rows remain outside Git; only code, license/notice, tests, and this receipt are intended for commit.
