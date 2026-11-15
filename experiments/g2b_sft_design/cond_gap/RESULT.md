# Prompt-conditioning test (b-913l.3): result

Decision: **B, knowledge rather than prompt-ignoring.** The chat model reads the question. SFT did not teach it to answer unseen questions.

| checkpoint | set | own | mismatched | empty | gap (mismatched) [95% CI] | items gap > 0 | EOS nats |
|---|---|---|---|---|---|---|---|
| chat1m (SFT) | held-out 200 | 3.73 | 4.94 | 4.59 | 1.21 [1.06, 1.36] | 96.5% | 1.34 |
| chat1m (SFT) | SFT train 200 | 1.24 | 3.75 | 2.90 | 2.51 [2.34, 2.69] | 100% | 0.29 |
| base 81bf07a6 | held-out 200 | 3.70 | 4.62 | 4.80 | 0.92 [0.82, 1.04] | 98% | 8.19 |
| base 81bf07a6 | SFT train 200 | 3.57 | 4.36 | 4.29 | 0.79 [0.69, 0.91] | 98% | 7.65 |

All figures are answer NLL in nats/token, lower is better. The EOS column is the stop-token cost.

- **The conditioning gap is large and positive.** Even the base model uses the question: answer NLL is 0.9 nats/token higher under a wrong question. Option A (the model ignores the prompt) is rejected.
- **SFT memorized.** SFT cut answer NLL on its own training items from 3.57 to 1.24. On held-out items it stayed flat (3.70 base vs 3.73 SFT). SFT learned format and stopping (EOS cost 8.19 to 1.34) and the specific answers it saw. It did not learn transferable knowledge.
- **Next levers:** knowledge per training token, i.e. KD+CE (t-train.5) and pretraining data. Also more unique SFT data, which the 1M-label scaling curve in b-913l.3 tests directly: held-out answer NLL from this scorer is the cheap metric for each shard size. Formatting fixes alone will not raise accuracy.
- Cross-check with the capacity screen (cap41-run2): held-out BPB for F8 and P8 is a tie, and P16 is worse after SFT. Parameter shape at 50M tokens per arm is not the bottleneck either.

Raw rows and summaries: /Volumes/NVM/Tensor64-Private/results/b-913l3-cond-gap/. The summary is in results_summary.json. The scorer is batched and length-trimmed, with output identical to the unbatched scorer (0.0 nats difference). One checkpoint takes about 12 min on 10 WRX80 cores.
