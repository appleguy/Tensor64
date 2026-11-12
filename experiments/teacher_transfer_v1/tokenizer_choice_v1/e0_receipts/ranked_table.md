| Rank (by total @928.7) | Tokenizer | Vocab | Bytes/token | Vocab PI ms/token (SIM) | Vocab-only PI ms/byte (SIM) | Total ms/byte @core 500 (SIM) | @750 (SIM) | @928.7 Tick core (SIM) | N_T/N_S vs Gemma4 | vs Xing4.0 |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | P16 | 16,384 | 3.9105 | 56.00 | 14.32 | 142.2 | 206.1 | 251.8 | 0.9314 | 0.9478 |
| 2 | Gemma4-TC16384 | 16,384 | 3.8974 | 56.00 | 14.37 | 142.7 | 206.8 | 252.7 | 0.9246 | 0.9409 |
| 3 | Xing4.0-TC16384 | 16,384 | 3.8941 | 56.00 | 14.38 | 142.8 | 207.0 | 252.9 | 0.9241 | 0.9404 |
| 4 | I12 | 12,288 | 3.8039 | 42.43 | 11.15 | 142.6 | 208.3 | 255.3 | 0.8973 | 0.9131 |
| 5 | Gemma4-TC8192 | 8,192 | 3.6358 | 27.16 | 7.47 | 145.0 | 213.8 | 262.9 | 0.8410 | 0.8558 |
| 6 | Xing4.0-TC8192 | 8,192 | 3.6311 | 27.16 | 7.48 | 145.2 | 214.0 | 263.2 | 0.8403 | 0.8552 |
| 7 | Gemma4-TC4096 | 4,096 | 3.3386 | 13.59 | 4.07 | 153.8 | 228.7 | 282.2 | 0.7587 | 0.7721 |
| 8 | Xing4.0-TC4096 | 4,096 | 3.3384 | 13.59 | 4.07 | 153.8 | 228.7 | 282.3 | 0.7586 | 0.7720 |

Total ms/byte = (core ms/token + vocab PI ms/token) / bytes per token. The vocab-only column ignores the core and so misranks small vocabularies. SIM: vocab PI from `n64_cost_rows.json` (pi_v2 law, placer placement); core 928.7 ms/token is the Tick core for the current G3 student as relayed by tensor64-lead 2026-11-11 (I could not trace it to a repo file; 500 and 750 are sensitivity values from the same message). The core is held equal across vocabularies, so this ranking does not credit a smaller vocabulary with a cheaper core (smaller embedding/output share in RDRAM); only Tick plus the placer can show that. Quality (N_T/N_S, later student BPB) is a separate axis, not folded into the rank.
