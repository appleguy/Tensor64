# TOKENIZER_MATCH_V1

CPU-only, normalized NFKD-to-ASCII assistant answers; no model training or GPU work.
Primary = rank observed teacher tokens by corpus occurrence gain, then add each merge ancestry atomically (never truncate closure). Hybrid = 80% teacher-closed core plus 20% corpus-BPE merge candidates, then measure boundary effects.
All 256 byte bases remain, so printable ASCII symbols and Markdown/HTML syntax are fully representable; recurring longer pieces are corpus-selected.
Corpus/panel and KD spans reuse `small_vocab_v1.py`; mix-2K uses its `fit_v3 + train answers`, P1 envelope, `min_frequency=2`, byte-alphabet recipe.

| Teacher | V | Best | Soft | Short | Boundary | tok/answer | Mix soft | Closed-teacher soft |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Nemotron | 2048 | teacher-coverage | 68.1% | 0.0% | 99.9% | 65.23 | 66.1% | 68.1% |
| Nemotron | 4096 | teacher-coverage | 81.9% | 0.0% | 99.9% | 54.25 | 78.0% | 81.9% |
| Nemotron | 8192 | teacher-coverage | 91.7% | 0.0% | 99.9% | 48.43 | 88.0% | 91.7% |
| Ling | 2048 | teacher-coverage | 67.3% | 0.0% | 100.0% | 64.77 | 65.0% | 67.3% |
| Ling | 4096 | teacher-coverage | 80.9% | 0.0% | 100.0% | 53.91 | 76.8% | 80.9% |
| Ling | 8192 | teacher-coverage | 90.7% | 0.0% | 100.0% | 48.09 | 86.8% | 90.7% |
| LFM3-1.7B | 2048 | teacher-coverage | 68.4% | 0.0% | 99.9% | 64.89 | 66.3% | 68.4% |
| LFM3-1.7B | 4096 | teacher-coverage | 82.1% | 0.1% | 99.9% | 54.02 | 78.3% | 82.1% |
| LFM3-1.7B | 8192 | teacher-coverage | 92.1% | 0.0% | 99.9% | 48.26 | 88.1% | 92.1% |

Baselines use fresh 2K mix, reused 4K/8K mix fits (8K SHA checked against frozen 27ac228a), and frequency-ordered closed teacher vocabularies at 2K/4K/8K; the 4K/8K rows are the T4/T8 comparison.
Earlier T4/T8 reference: Nemotron T4/T8 74.2%/84.6% soft, 59.89/52.51 tok/answer; Ling T4/T8 72.9%/83.5% soft, 59.86/52.24 tok/answer (SMALL_VOCAB_V1.json); this run refits on the current 21,003-answer training split.
Full panel391/chat1m5k soft, short-skip, boundary and token-count metrics, source/data hashes, and artifact paths are in `TOKENIZER_MATCH_V1.json`; tokenizer files are private under `/Volumes/NVM/Tensor64-Private/working/tok-match/`.
