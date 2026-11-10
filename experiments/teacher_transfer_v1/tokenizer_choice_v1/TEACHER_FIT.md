# Teacher-derived English 16K tokenizer CPU comparison

Same selector and same fit/evaluation text: 713 ASCII train-role excerpts plus 2,133 filter-v1 kept answers. **This is in-sample, not held-out**; it cannot establish generalization. The 256 byte bases and nine p1 controls are retained; learned pieces are ASCII-only. Teacher `ignore_merges` is retained; source-ranked derivations are preferred and late-defined operands are supported as a fallback. Restricted BPE need not refine the teacher, so crossing boundaries are measured, not silently treated as exact. Qwen NFC normalization is removed from the student for arbitrary UTF-8 roundtrip; native teacher text reconstruction is checked for every evaluated sample.

Coverage is student ends coinciding with teacher ends. One-step conditional eligibility requires a student start at a teacher boundary **and** the student piece to end no later than that teacher token: it is an alignment eligibility measure, not measured model probability or KD quality. Bytes/token is total UTF-8 bytes divided by student tokens. CI is 95% paired document bootstrap (2,000 draws, seed 42) for coverage difference in percentage points versus Nemotron; combined sampling pools the two distributions. Closure is selected non-base pieces introduced as dependencies rather than directly ranked roots; unobserved pieces include closure and are not additive to it. No unobserved direct filler was needed.

## Combined

| Teacher | Coverage % | Conditional eligible % | Bytes/token | Δ vs Nemotron pp [95% CI] | Closure | Unobserved pieces |
|---|---:|---:|---:|---:|---:|---:|
| LFM2.5 | 95.222 | 95.207 | 4.646 | +0.485 [+0.404, +0.568] | 4983 | 2127 |
| Nemotron | 94.737 | 94.722 | 4.593 | +0.000 [+0.000, +0.000] | 5342 | 2491 |
| Qwen3.6 | 94.377 | 94.360 | 4.578 | -0.360 [-0.448, -0.267] | 4994 | 2504 |
| Granite | 94.238 | 94.223 | 4.663 | -0.499 [-0.593, -0.401] | 4930 | 2420 |

## Ascii

| Teacher | Coverage % | Conditional eligible % | Bytes/token | Δ vs Nemotron pp [95% CI] | Closure | Unobserved pieces |
|---|---:|---:|---:|---:|---:|---:|
| LFM2.5 | 95.455 | 95.435 | 4.583 | +0.517 [+0.408, +0.621] | 4983 | 2127 |
| Nemotron | 94.937 | 94.919 | 4.513 | +0.000 [+0.000, +0.000] | 5342 | 2491 |
| Qwen3.6 | 94.500 | 94.486 | 4.469 | -0.438 [-0.559, -0.321] | 4994 | 2504 |
| Granite | 94.322 | 94.309 | 4.586 | -0.616 [-0.743, -0.490] | 4930 | 2420 |

## Answers

| Teacher | Coverage % | Conditional eligible % | Bytes/token | Δ vs Nemotron pp [95% CI] | Closure | Unobserved pieces |
|---|---:|---:|---:|---:|---:|---:|
| LFM2.5 | 94.781 | 94.775 | 4.765 | +0.429 [+0.325, +0.534] | 4983 | 2127 |
| Nemotron | 94.353 | 94.345 | 4.746 | +0.000 [+0.000, +0.000] | 5342 | 2491 |
| Qwen3.6 | 94.136 | 94.113 | 4.790 | -0.217 [-0.327, -0.101] | 4994 | 2504 |
| Granite | 94.079 | 94.058 | 4.809 | -0.274 [-0.385, -0.154] | 4930 | 2420 |

Inputs and full precision results with SHA-256 source identities are in `TEACHER_FIT_RESULTS.json`. Built tokenizers are under `/Volumes/NVM/Tensor64-Private/working/tokenizer_teacher_fit_v2/`; reproduce with `python teacher_fit.py <new-output-dir>` using the `t64-lightning16k-tokenizer` venv. This screen does not translate alignment points into bits per byte; compare the measured teacher-quality BPB gap separately rather than claiming a causal equivalence.
