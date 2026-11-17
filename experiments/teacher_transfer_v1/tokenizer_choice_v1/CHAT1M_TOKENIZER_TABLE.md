# t-train.8 CPU half: student tokenizer by size on the chat1m SFT set (2026-11-14, b-913l lane)

Script `chat1m_tokenizer_table.py`, numbers `chat1m_tokenizer_table.json`. Held-out = 15% of the 23,074 chat1m records by record-id hash;
fertility on the held-out assistant answers (ASCII-normalised), prompt tokens on gate_panel + multiturn_panel10 user turns.
`mix` = fit_v3 + chat1m train answers (P1 envelope, stand-in for the chat1m source family); `generic` = fit_v3 only (V3 dirs);
`qwen-closure` = Qwen3.6 teacher-closure subset BPE (V4; built at 8K/16K only, 12K/24K not built). Cost = n64_cost_rows (D512);
D640 columns use row 340 B (i4 + ten scales) and head A 41,216 B; head B bytes do not depend on D. D640 core_rest is unknown, so no D640 placer verdict.

| kind | V | tok/answer | tok/word | single-byte % | prompt tok | embed D512 | embed D640 | head B | tok tables | RDRAM free D512 |
|---|---|---|---|---|---|---|---|---|---|---|
| generic | 8192 | 51.5 | 1.401 | 13.1 | 10.1 | 2.23 MB | 2.79 MB | 528 KB | 142 KB | 611,816 |
| mix | 8192 | 49.6 | 1.349 | 13.1 | 10.2 | 2.23 MB | 2.79 MB | 528 KB | 143 KB | 611,816 |
| qwen-closure | 8192 | 52.4 | 1.426 | 14.8 | 10.3 | 2.23 MB | 2.79 MB | 528 KB | 146 KB | 611,816 |
| generic | 12288 | 48.7 | 1.325 | 12.9 | 9.4 | 3.34 MB | 4.18 MB | 793 KB | 219 KB | 314,856 |
| mix | 12288 | 47.1 | 1.282 | 12.9 | 9.3 | 3.34 MB | 4.18 MB | 793 KB | 219 KB | 314,856 |
| generic | 16384 | 47.3 | 1.287 | 12.9 | 9.2 | 4.46 MB | 5.57 MB | 1,057 KB | 296 KB | 17,896 |
| mix | 16384 | 45.9 | 1.249 | 12.7 | 9.1 | 4.46 MB | 5.57 MB | 1,057 KB | 296 KB | 17,896 |
| qwen-closure | 16384 | 47.5 | 1.293 | 13.8 | 9.5 | 4.46 MB | 5.57 MB | 1,057 KB | 299 KB | 17,896 |
| generic | 24576 | 45.5 | 1.239 | 12.6 | 9.0 | 6.68 MB | 8.36 MB | 1,585 KB | 452 KB | -576,024 (infeasible) |
| mix | 24576 | 44.7 | 1.216 | 12.6 | 9.0 | 6.68 MB | 8.36 MB | 1,585 KB | 452 KB | -576,024 (infeasible) |

Embedding rows and token tables live on the SC64; head A+B and the two output buffers are RDRAM-resident (placer: strict layout feasible through 16K at D512).
Seconds per answer at 1.0 tok/s equals tokens/answer (about 46 s at 16K mix, 50 s at 8K mix); words/s at 1.0 tok/s = 1/tok-per-word (0.80 at 16K mix, 0.74 at 8K mix).
EOS adds one token per answer (about 2%); the single-byte share is a byte-fallback proxy (includes real single-character tokens), flat 12.6-14.8% across sizes.

## Reading
- Adding chat1m answers to the fit corpus lowers fertility 2.5-3.5% at every size (mix beats generic); Qwen closure is no better than generic on this set (8K 52.4 vs 51.5, 16K 47.5 vs 47.3).
- Size returns shrink: 8K to 12K -5.0%, 12K to 16K -2.5%, 16K to 24K -2.6%. 24K does not fit RDRAM at D512 and costs 2.2 MB more embedding than 16K.
- D640 adds 25% to embedding bytes (SC64 only) and 8.9 KB of head A; the vocabulary-dependent RDRAM terms are unchanged, so the 16K RDRAM margin (17.9 KB at D512) is the binding constraint, and any D640 core growth needs the placer rerun with a measured core_rest.
- Not measured: head-scan time per vocab (Tick lacks it; asked tick-calib), correctness effect of the tokenizer (needs a GPU arm).

## Recommendation (no tokenizer frozen)
Carry the chat1m-fit `mix` at 12K as the candidate to test against the 16K p1 incumbent: it frees about 297 KB of RDRAM (315 KB free vs 18 KB at 16K) and 1.1 MB of SC64 embedding for a D640 core or longer context at +2.6% tokens/answer, while 16K mix has the best fertility the RDRAM policy admits. Decision needs a paired training arm (b-913l.4 style), which waits for a GPU; a per-teacher Qwen closure tokenizer is not supported by this measurement. 24K is out at current policy.
