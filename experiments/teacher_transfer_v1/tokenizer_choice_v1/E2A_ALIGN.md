# E2a: byte-span alignment audit (CPU, tokenizers only)

Panel: /Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v2/lockbox.jsonl (2214 NFKD-ASCII-normalized prompt/answer texts; E1's inspected panel, tokenization only, not a quality lockbox). Script: `e2a_align.py`. Spans are minimal byte ranges ending at a token boundary in both tokenizations; offsets checked byte-equal on every text (0 failures). The full-text end is always shared, so byte coverage is 100% by construction; the informative numbers are span shape and N_T/N_S.

8 teacher tokenizers x 3 students. Byte-level vocabularies (Nemotron, Qwen3.6, LFM2.5, Granite4.1, Ling3.0, Mellum2) use exact raw bytes per token; Gemma4 (non-ByteLevel HF) uses char offsets, which equal byte offsets for ASCII; Xing4.0 uses SentencePiece piece begin/end offsets.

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
| Mellum2 | p1-16K | 0.8861 | 0.9373 | 1/1/2 | 1/2/3 | 60784 | 6523 | 2399 | 820 | 0.0 | 32,513,469 |
| Mellum2 | bpe-12K | 0.8448 | 0.8923 | 1/1/2 | 1/2/3 | 57916 | 9531 | 2436 | 742 | 0.0 | 30,982,369 |
| Mellum2 | superbpe-16K | 0.8211 | 1.0378 | 1/2/3 | 1/2/3 | 38265 | 8303 | 10565 | 1892 | 0.0 | 32,160,875 |
| Gemma4 | p1-16K | 0.8704 | 0.9022 | 1/1/2 | 1/2/3 | 59587 | 7959 | 1220 | 510 | 0.0 | 31,715,901 |
| Gemma4 | bpe-12K | 0.8292 | 0.8589 | 1/1/2 | 1/2/3 | 56742 | 10850 | 1228 | 505 | 0.0 | 30,208,703 |
| Gemma4 | superbpe-16K | 0.8117 | 0.999 | 1/2/3 | 1/2/3 | 37524 | 8920 | 10159 | 1741 | 0.0 | 31,467,739 |
| Xing4.0 | p1-16K | 0.906 | 0.9453 | 1/1/2 | 1/2/3 | 64246 | 5614 | 1411 | 842 | 0.0 | 33,088,803 |
| Xing4.0 | bpe-12K | 0.8641 | 0.9 | 1/1/2 | 1/2/3 | 61280 | 8761 | 1407 | 792 | 0.0 | 31,538,145 |
| Xing4.0 | superbpe-16K | 0.8438 | 1.0467 | 1/2/3 | 1/2/3 | 40516 | 7694 | 10672 | 1772 | 0.0 | 32,811,942 |
| Ling3.0 | p1-16K | 0.8949 | 0.9265 | 1/1/2 | 1/2/3 | 62931 | 6557 | 1195 | 543 | 0.0 | 32,595,336 |
| Ling3.0 | bpe-12K | 0.8531 | 0.8821 | 1/1/2 | 1/2/3 | 59946 | 9672 | 1209 | 490 | 0.0 | 31,058,013 |
| Ling3.0 | superbpe-16K | 0.836 | 1.0259 | 1/2/3 | 1/2/3 | 40057 | 8400 | 10228 | 1410 | 0.0 | 32,375,059 |

Cache = 12 B per teacher token + 24 B per span (decision-aid section 2).

Tokenizer files for Mellum2, Gemma4 and Xing4.0 come from the vendors' official HF repos (none gated); repo, revision and SHA-256 are in /Volumes/NVM/Tensor64-Private/working/teacher_tokenizers_20261110/MANIFEST.md. Teacher-side normalizers beyond the NFKD-ASCII rule are not applied; ASCII input only.

Reading: with ASCII-normalized text every teacher gives short spans (p95 1-2 tokens per side), none exceeds 16 tokens, and N_T/N_S is 0.86-0.95 for p1 and BPE-12K (the student emits more tokens than the teacher) and about 1.0-1.05 for SuperBPE-16K. ALM spans are cheap and nearly 1:1 or 1:2 for every pair, so teacher choice does not change the E2 alignment cost; it changes only teacher-pass cost and head size.

## Caveats (Web XH review 2026-11-10, accepted by t64-tok-sonnet)
100% byte coverage holds by construction (spans end at the common end of the same string); `byte_equal_offsets` is set True, not independently verified against decoded teacher bytes or chat/control contexts; the ">16-token share 0.0" is rounded to 4 decimals; cache MB figures are the 12 B/native + 24 B/span formula, not measured bytes. E2a shows alignment feasibility, not event-probability equality.

## T-prefix rows (closure-fit pass 2, 44d6f13e; CPU, e2a_align.py on the 8-teacher panel)
Teacher | student | N_T/N_S | span teacher tok p50/p95/p99 | span student tok p50/p95/p99
Mellum2 | Mellum2-16384/8192/4096 | 0.892/0.790/0.683 | 1/1/1 | 1/2/3, 1/3/4, 1/4/5
Mellum2 | Ling3.0-16384/8192/4096 | 0.913/0.800/0.700 | 1/1/2 | 1/2/3, 1/3/4, 1/4/5
Ling3.0 | Ling3.0-16384/8192/4096 | 0.903/0.790/0.692 | 1/1/1 | 1/2/3, 1/3/4, 1/4/5
Ling3.0 | Mellum2-16384/8192/4096 | 0.882/0.781/0.675 | 1/1/2 | 1/2/3, 1/3/4, 1/4/5
Own-teacher T16 aligns with teacher spans of 1 token at p99 and N_T/N_S 0.89-0.90; cross-family spans reach 2. Feasibility only, not event-probability equality. Xing4.0 not run here (no sentencepiece in that venv); Gemma4 and Xing4.0 have no T-prefix tokenizer (no ByteLevel base). Full JSON: /Volumes/NVM/AI_Agent_Runtime/tmp/e2a/e2a_tprefix.json.
