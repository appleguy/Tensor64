# How closely can a student tokenizer match LFM2.5-24B and Mellum2-12B? (t64-codesign, 2026-10-25 7:50 PM PDT)

Owner questions (7:3x and 7:4x PM, with links to xpert0/LFM2.5-24B-A2B-Base and JetBrains/Mellum2-12B-A2.5B-Base-Pretrain): how closely could we make this tokenizer match. CPU only, no weights, no model call, no GPU. Label: MEASURED-CPU token-boundary agreement and exact-string overlap, NOT probability mass and NOT a student-quality result.

## 1. Which tokenizers these are
| Repo | tokenizer.json sha256 | Kind | Vocab | Pre-tokenizer notes |
|---|---|---|---|---|
| xpert0/LFM2.5-24B-A2B-Base (a Hub duplicate of LiquidAI/LFM2.5-24B-A2B-Base) | c4687c00... (17,905,589 B) | byte-level BPE, no normalizer | 124,893 base + 124 added = 125,017 ids used (config vocab_size 128,000) | digits grouped up to 3 (`\p{N}{1,3}`) |
| LiquidAI/LFM2.5-8B-A1B-Base | c4687c00... (byte-identical) | same | same | same |
| JetBrains/Mellum2-12B-A2.5B-Base-Pretrain | 40764f67... (7,091,633 B) | byte-level BPE, no normalizer | 98,304 (98,013 merges, 35 added) | single digits |
| JetBrains/Mellum2-12B-A2.5B-Base | 40764f67... (byte-identical) | same | same | same |
So the 24B and 8B LFM models share one tokenizer, and the Mellum2 Pretrain checkpoint (before long-context extension) and Base share one. Mellum2 added tokens are code-oriented (`<fim_*>`, `<commit_*>`, `<filename>`, `<jupyter_*>`, `<reponame>`); its config has bos = eos = 0 (`<|endoftext|>`), no pad. LFM2.5 config: bos `<|startoftext|>` 124894, eos `<|im_end|>` 124900, pad `<|pad|>` 124893 (the special-token rule for scoring text-only is still the open item of the teacher report).

## 2. Existing students against these two teachers (1,920 excerpts, the standard set)
| Teacher | Student | Boundary coverage | Teacher kept | Exact occ | Vocab exact |
|---|---|---|---|---|---|
| LFM2.5 | frozen 8K | 81.44% | 97.94% | 81.86% | 7894/8192 |
| LFM2.5 | Qwen-mix 16K | 88.55% | 98.89% | 90.14% | 15600/16384 |
| Mellum2 | frozen 8K | 81.10% | 95.13% | 83.84% | 7688/8192 |
| Mellum2 | Qwen-mix 16K | 88.72% | 96.64% | 91.08% | 15481/16384 |
LFM numbers reproduce Part 2 of `2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md` exactly. Result JSON sha256 3406413844a12db... (Private-adjacent scratch: AI_Agent_Runtime/tmp/t64-codesign/mellum2_tokenizer_20261025/compat_lfm_mellum.json).

## 3. Rebuilt students: every token a teacher token (pruned-teacher, existing builder `pruned_qwen_tokenizer.build_pruned`)
Design: rank teacher tokens on 980 full documents (odd source_index, 4,372,155 B), keep the top V closed under BPE merge parents; measure on the 940 first-KB excerpts of the other documents (even source_index, 942,886 B), so ranking and measurement documents are disjoint. All numbers below are on that held-out set. Result JSON sha256 e311fda7c3fdf820... (AI_Agent_Runtime/tmp/t64-codesign/lfm_mellum_pruned_20261025/).

Bytes per token (higher = fewer tokens per text): LFM full tokenizer 4.7648, Mellum2 full 4.6478.
| Student | Bytes/token | vs LFM: coverage / teacher kept / exact occ | vs Mellum2: coverage / teacher kept / exact occ |
|---|---|---|---|
| frozen 8K (existing) | 3.9595 | 81.34 / 97.88 / 81.79 | 81.00 / 95.09 / 83.81 |
| Qwen-mix 16K (existing) | 4.2580 | 88.36 / 98.87 / 90.02 | 88.55 / 96.66 / 90.99 |
| pruned LFM 8K | 3.6754 | 76.74 / 99.49 / 80.12 | 74.42 / 94.10 / 80.40 |
| pruned LFM 12K | 3.9974 | 83.52 / 99.56 / 85.76 | 80.73 / 93.87 / 85.16 |
| pruned LFM 16K | 4.2112 | 88.09 / 99.67 / 89.67 | 84.86 / 93.66 / 88.38 |
| pruned Mellum2 8K | 3.7245 | 77.13 / 98.68 / 79.31 | 80.09 / 99.94 / 84.41 |
| pruned Mellum2 12K | 3.9635 | 81.93 / 98.50 / 83.63 | 85.22 / 99.93 / 88.26 |
| pruned Mellum2 16K | 4.1121 | 84.80 / 98.26 / 86.28 | 88.41 / 99.93 / 90.65 |
(Coverage = share of student token ends that are teacher token ends; teacher kept = share of teacher token ends that are student ends; exact occ = share of teacher token occurrences whose bytes are exactly one student entry. Percent. Confidence intervals in the JSON are about +-0.35 points.)

## 4. Reading it
- **Ceiling.** Coverage cannot exceed (student bytes per token) / (teacher bytes per token), because a student with fewer, shorter tokens has more boundaries than the teacher has. Against LFM (4.7648): frozen 8K ceiling 83.1%, reached 81.3%; Qwen-mix 16K ceiling 89.4%, reached 88.4%; pruned LFM 16K ceiling 88.4%, reached 88.1%. Against Mellum2 (4.6478): Qwen-mix 16K ceiling 91.6%, reached 88.6%. Hard limit: boundary agreement near 100% needs a vocabulary near the teacher's (98K to 125K entries); the head alone would be many times the 16K head that already does not fit as is (`2026-10-20_vocab_cost_n64_v1.md`).
- **Matching exactly does not raise coverage.** The rebuilt LFM 16K (88.09%) is no better than the existing Qwen-mix 16K (88.36%) against LFM; the rebuilt Mellum2 16K (88.41%) is no better than the Qwen-mix 16K (88.55%) against Mellum2. At 8K the rebuilt student is worse (76.7 vs 81.3 against LFM; 80.1 vs 81.0 against Mellum2) because it compresses 5.9 to 7.2 percent worse (3.675 and 3.725 vs 3.960 bytes per token).
- **What exact matching does buy.** Teacher kept rises to 99.5 to 99.9 percent against its own teacher (97.9 to 98.9 for the existing students), every student entry is a teacher string (no expansion when scoring), and the 12K rebuilt student sits at 4.0 bytes per token, equal to the frozen 8K, with 83.5% (LFM) or 85.2% (Mellum2) coverage. Cost is the one-teacher lock: a student matched to one teacher loses 2.6 to 4 points of coverage against the other at 16K (rebuilt LFM against Mellum2 84.9, rebuilt Mellum2 against LFM 84.8).
- **Digits.** LFM groups digits in threes; Mellum2, Qwen and our students split single digits. Number spans cannot line up token for token with LFM (untested here, hypothesis; the effect on this web-text set is small because digits are a small share of bytes).
- **Mellum2** is a code-oriented family (fim, commit, jupyter tokens, coding benchmarks on its card). Its tokenizer compresses English web text 2.5 percent worse than LFM's (4.6478 vs 4.7648). Teacher quality was not evaluated here.

## 5. Limits
One text domain (FineWeb-style first-KB excerpts), one split of 940 excerpts; the ranking sample is small (4.4 MB) and may undersell the rebuilt tokenizers relative to the larger mix behind the Qwen-mix 16K; no student BPB and no teacher probability mass measured; a new tokenizer would invalidate Engram tables and the 8K baselines (A14 standing note). Not a teacher ranking.

## 6. Reproduce
`python3 experiments/teacher_transfer_v1/tokenizer_compat_v3.py --texts <measure_even_excerpts.jsonl> --out result.json --student NAME=PATH ... --teacher "LFM2.5=<c4687c00 tokenizer.json>" --teacher "Mellum2=<40764f67 tokenizer.json>"`; the pruned students come from `pruned_qwen_tokenizer.build_pruned` called directly (its `main` also runs a Qwen-specific patch step). Driver script: AI_Agent_Runtime/tmp/claude-501/.../scratchpad/prune_teacher_tokenizers.py (session scratch; steps above are complete).
