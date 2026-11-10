# E2a: byte-span alignment audit (CPU, tokenizers only)

Panel: /Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v2/lockbox.jsonl (2214 NFKD-ASCII-normalized prompt/answer texts; E1's inspected panel, tokenization only, not a quality lockbox). Script: `e2a_align.py`. Spans are minimal byte ranges ending at a token boundary in both tokenizations; byte equality of offsets checked on every text (0 failures); the full-text end is always shared, so byte coverage is 100% by construction and the informative numbers are span shape and N_T/N_S.

| Teacher | Student | spans/student tok | N_T/N_S | span teacher tok p50/p95/p99 | span student tok p50/p95/p99 | 1:1 | 1:many | many:1 | many:many | bytes in spans >16 tok | cache B per 1M student tok |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| Nemotron3.5 | p1-16K | 0.8899 | 0.9277 | 1/1/2 | 1/2/3 | 62233 | 6430 | 1204 | 964 | 0.0 | 32,490,703 |
| Nemotron3.5 | bpe-12K | 0.8494 | 0.8832 | 1/1/2 | 1/2/3 | 59434 | 9499 | 1146 | 929 | 0.0 | 30,983,087 |
| Nemotron3.5 | superbpe-16K | 0.8431 | 1.0272 | 1/2/3 | 1/2/3 | 41247 | 7667 | 9962 | 1729 | 0.0 | 32,561,364 |
| Qwen3.6 | p1-16K | 0.8864 | 0.9211 | 1/1/2 | 1/2/3 | 61686 | 6858 | 1158 | 846 | 0.0 | 32,325,611 |
| Qwen3.6 | bpe-12K | 0.8459 | 0.8769 | 1/1/2 | 1/2/3 | 58876 | 9950 | 1143 | 754 | 0.0 | 30,825,339 |
| Qwen3.6 | superbpe-16K | 0.836 | 1.0199 | 1/2/3 | 1/2/3 | 40248 | 8137 | 10077 | 1628 | 0.0 | 32,301,105 |
| LFM2.5 | p1-16K | 0.8955 | 0.9214 | 1/1/2 | 1/2/3 | 63457 | 6033 | 615 | 1173 | 0.0 | 32,549,955 |
| LFM2.5 | bpe-12K | 0.8535 | 0.8772 | 1/1/2 | 1/2/3 | 60337 | 9272 | 617 | 1130 | 0.0 | 31,011,076 |
| LFM2.5 | superbpe-16K | 0.8498 | 1.0202 | 1/2/3 | 1/2/3 | 42544 | 7566 | 9291 | 1684 | 0.0 | 32,637,990 |
| Granite4.1 | p1-16K | 0.8827 | 0.9072 | 1/1/2 | 1/2/3 | 61739 | 6818 | 640 | 1057 | 0.0 | 32,070,811 |
| Granite4.1 | bpe-12K | 0.8419 | 0.8637 | 1/1/2 | 1/2/3 | 58880 | 9912 | 578 | 1012 | 0.0 | 30,569,269 |
| Granite4.1 | superbpe-16K | 0.836 | 1.0045 | 1/2/3 | 1/2/3 | 41045 | 8195 | 9234 | 1621 | 0.0 | 32,118,806 |
| Ling3.0 | p1-16K | 0.8949 | 0.9265 | 1/1/2 | 1/2/3 | 62931 | 6557 | 1195 | 543 | 0.0 | 32,595,336 |
| Ling3.0 | bpe-12K | 0.8531 | 0.8821 | 1/1/2 | 1/2/3 | 59946 | 9672 | 1209 | 490 | 0.0 | 31,058,013 |
| Ling3.0 | superbpe-16K | 0.836 | 1.0259 | 1/2/3 | 1/2/3 | 40057 | 8400 | 10228 | 1410 | 0.0 | 32,375,059 |

Cache = 12 B per teacher token + 24 B per span (decision-aid section 2).

Not covered: Mellum2, Gemma4 and Xing4.0 original teacher tokenizers are not on local disk (only the Ling, Nemotron, Qwen3.6, LFM2.5 and Granite4.1 tokenizer JSONs were found); add them to `TEACHERS` once staged. Teacher-side normalizers are not applied beyond the NFKD-ASCII rule; ASCII input only.

Reading: with ASCII-normalized text the spans are short (p95 1-2 tokens per side), none exceeds 16 tokens, and N_T/N_S is 0.86-0.93 for p1/BPE-12K (student emits more tokens than the teacher) and about 1.0-1.03 for SuperBPE-16K. ALM spans are therefore cheap and nearly 1:1 or 1:2 for every pair.
