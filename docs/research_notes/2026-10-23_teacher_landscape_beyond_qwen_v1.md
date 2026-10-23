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

## Tokenizer design: first CPU results (MEASURED-CPU, same 1,920 excerpts; `scripts/refinement_prefix_experiment.py`, `results/refinement_prefix_experiment.json`)
E2 compares a pure refinement (the first N merges of the teacher's own BPE) with frequency-selected teacher tokens (the existing pruned method) and our current 8K. E3 measures how often a teacher token's student pieces are identical in context and when the token's text is encoded alone ("context-free"), the premise for deriving exact student targets inside a teacher token.
| Student | aligned (own teacher) | teacher cut points kept | bytes/token | student tokens in context-free teacher tokens |
|---|---|---|---|---|
| current 8K (vs Qwen) | 0.8159 | 0.967 | 3.975 | 0.971 |
| Qwen frequency-selected 8K / 12K / 16K | 0.8260 / 0.8794 / 0.9145 | 0.999 | 3.895 / 4.147 / 4.312 | 0.9975 / 0.9974 / 0.9978 |
| Qwen merge-prefix 8K / 12K / 16K | 0.7518 / 0.8057 / 0.8407 | 1.000 | 3.542 / 3.796 / 3.961 | 0.9994 |
| Gemma merge-prefix 8K / 12K / 16K | 0.6750 / 0.7247 / 0.7593 | 1.000 | 3.230 / 3.467 / 3.633 | 1.0000 |
Findings: (1) alignment equals teacher tokens / student tokens (0.8260 vs 0.827 at 8K), so alignment is compression; (2) a pure merge-prefix is a poor design: perfect refinement but worse compression and alignment than selecting teacher tokens by English-corpus frequency, because the teacher's early merges serve other languages and whitespace runs; (3) for the frequency-selected teacher-derived tokenizers the teacher-token to student-pieces map is context-free for 99.7-99.8% of student tokens (current 8K: 97.1%), so exact derived targets inside teacher tokens are feasible by construction.

## Remaining design hypotheses (not tested)
If mid-token positions get exact conditionals by marginalising the same teacher distribution, usable positions would approach ~99.7% at any vocabulary size, and vocabulary size would be chosen on N64 cost versus compression instead of alignment; this needs a fixture on real teacher distributions (top-k truncation noise is unmeasured). A cache stored over teacher-vocabulary top-k would not be tied to one student tokenizer; its top-k mass is unmeasured. An alignment-aware vocabulary selection (greedy marginal token-count reduction under ancestor closure) may beat frequency selection; gain unknown. A tokenizer change invalidates current Engram tables and 8K baselines, so KD-vs-CE must be compared on one tokenizer and across tokenizers in bits/byte.

## E4 and E5: selection method is not the lever; the five bake-off teachers share one tokenizer (MEASURED-CPU, 2026-10-23 ~4:00 PM PDT)
**E5 (hash and structure check of tokenizer.json from Hugging Face).** Qwen3.5-4B/9B/35B-A3B-Base have tokenizer sha256 fe000e3e; Qwen3.8-27B and Qwen3.8-Flash-Next have 0997f410. Vocabulary (248,044 entries, canonical-JSON hash 38eaf282), merges (247,587, hash 2859db40), normalizer and pre-tokenizer are byte-identical; Qwen3.8 only adds 11 special tokens (ids 248066-248076: tool-response, think, audio, tts). So the student tokenizer design does not depend on which of the five wins, and the 48 held-out windows tokenize once for all five.
**E4 (`scripts/selection_gain_experiment.py`, `results/selection_gain_experiment.json`, 42 s).** Choose the student vocabulary (closed under merge parents) by token-count saving per slot instead of by raw frequency. Selection on 3,000 FineWeb-Edu documents; held-out = 1,000 other documents of the same sample and the 1,920 frozen train excerpts.
| Vocab | selection | boundary coverage (excerpts) | bytes/token (excerpts) | coverage (held-out FW) | bytes/token (held-out FW) |
|---|---|---|---|---|---|
| 8K | frequency / gain | 0.8244 / 0.8252 | 3.888 / 3.891 | 0.8168 / 0.8178 | 3.813 / 3.817 |
| 12K | frequency / gain | 0.8781 / 0.8790 | 4.141 / 4.145 | 0.8698 / 0.8706 | 4.061 / 4.064 |
| 16K | frequency / gain | 0.9127 / 0.9138 | 4.303 / 4.308 | 0.9024 / 0.9032 | 4.213 / 4.216 |
Reading: gain-based selection wins all six comparisons but by only 0.08 to 0.11 points of coverage and about 0.1% bytes/token, which is noise-sized for a design decision. Frequency selection with merge-parent closure is already near the best a teacher-subset vocabulary of this size can do on this corpus. The levers that move alignment are vocabulary size (+5 points from 8K to 12K, +3.5 to 16K) and whether the selection corpus matches the student's training mix (not measured here: the Mac sample is FineWeb-Edu only). Not tested: a student vocabulary that is not a subset of the teacher's.
