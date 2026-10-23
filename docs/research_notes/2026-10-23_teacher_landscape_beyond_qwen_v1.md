# Teacher landscape beyond Qwen3.8: window, requirements, first measurements

2026-10-23 PDT, t64-codesign. Labels: MEASURED-CPU (we ran it), REPORTED (page/vendor), ANALYTIC (arithmetic), HYPOTHESIS. No weights downloaded, no inference, no GPU, no paid API. Owner scope (verbatim in the codesign cursor, rows A15-A17): the >=3.8 floor is lifted; prefer models released on/after 2026-04-23, never before 2026-01-23; no anchoring on Gemma; a new tokenizer of up to 16K is allowed once the teacher is chosen.

## Status
No teacher is chosen. A Luna survey (zd 20261023-150027-27f4, task `2026-10-23_luna_task_teacher_survey_v1.md`) screens all open-weight releases in the window; an Argon evidence review (`2026-10-23_argon_task_kd_teacher_evidence_v1.md`) covers the KD-method questions. Selection evidence will be a bake-off of ~5 teachers on the fixed 48 held-out windows (bits/byte, projected top-32 mass, scoring tok/s, memory), which needs free open-weight downloads and host admission; neither has been requested.

## Candidates seen so far (REPORTED, Hugging Face API/cards unless noted)
| Model | Repo created | In window | License | Notes |
|---|---|---|---|---|
| Qwen3.8-Flash-Next | 2026-08-24 | yes | Qwen Community License 1.0 ("other") | 125B-A6B + 20M-entry n-gram memory; post-trained only; our only measured teacher (0.658 bits/byte, top-32 0.973, 321 tok/s on Mac) |
| Qwen3.8-27B | 2026-08-05 | yes | Apache 2.0 | dense control; ~4.5x compute/token vs Flash-Next (ANALYTIC) |
| Gemma 4 E2B/E4B/12B/26B-A4B/31B | 2026-03-12 (31B) | inside floor, outside preferred | Apache 2.0 | one tokenizer for all sizes; 26B-A4B: 30 layers, 128 experts top-8, vocab 262,144, softcap 30; non-"-it" repos presumably pretrained (not opened) |
| Kolibri-1, Nemotron 3.5 Bolt, Mistral Small 4 | Oct 2026 / Oct 2026 / Mar 2026 | per blog | blog-only, unverified | Luna will check primary sources |

## Requirements, ranked
1 raw-text distribution quality (base model, calibrated); 2 cost to score 50-500 M tokens on our hosts (prefill, not decode); 3 license and reproducibility; 4 size ladder inside one tokenizer; 5 tokenizer facts/fit; 6 memory/MoE structure (hypothesis only); 7 recency. Gates: downloadable, license read, full-vocab logits on raw text, fits Mac 192 GiB or one 24 GB GPU at 4-bit, tokenizer file obtainable.

## Tokenizer similarity (MEASURED-CPU, 1,920 frozen train excerpts)
Script and results: Private `distillation_tokenizer_20261022/teacher_landscape_20261023/{scripts,results}`; the method reproduces the earlier Qwen3.8 numbers exactly (0.8159 / 0.8260 / 0.8794). "Aligned" = share of student token ends that are teacher token ends.
| Student tokenizer | aligned vs Qwen3.8 | aligned vs Gemma 4 | teacher cut points kept (Qwen) | vocab entries that are teacher tokens (Qwen / Gemma) |
|---|---|---|---|---|
| current 8K | 0.8159 | 0.8059 | 0.967 | 7804 / 7844 of 8192 |
| Qwen-derived 8K | 0.8260 | 0.8034 | 0.999 | 8191 / 7948 |
| Qwen-derived 12K | 0.8794 | 0.8541 | 0.999 | 12287 / 11834 |
| Qwen-derived 16K | 0.9145 | 0.8873 | 0.999 | 16383 / 15696 |
Reading: tokenizer fit does not separate Qwen3.8 from Gemma 4 for the current 8K. Making the 8K vocabulary entirely of teacher tokens gains ~1 point; the rest is the small vocabulary splitting teacher tokens, closed only by a bigger vocabulary (12K +5.3 points, 16K +3.5 more). 16K costs +2.11 MB (223 KB over the measured headroom); its time cost is not simulated and no ms is guessed here.

## Design hypotheses for the new tokenizer (not yet tested)
For a student that refines the teacher segmentation, alignment equals teacher-tokens/student-tokens (alignment is compression), first-piece projection at boundaries is exact, and mid-token positions might get exact conditionals by marginalising the same teacher distribution (would lift usable positions from 82-91% toward 100%). A cache stored over teacher-vocabulary top-k would not be tied to one student tokenizer; its top-k mass is unmeasured. A tokenizer change invalidates current Engram tables and 8K baselines, so KD-vs-CE must be compared on one tokenizer and across tokenizers in bits/byte.
