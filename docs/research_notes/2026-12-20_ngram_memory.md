# N-gram memory for Tensor64

December 20, 2026 · N1 32×3 · Engram, ngram, n-grams, conditional memory, collision control, sparse updates, factual recall and SD placement

**Current recommendation.** Keep FP16 on the card and preserve collision-free bigrams. The next question is how to train and read longer suffixes. Treat sector packing as a separate performance experiment. The data below come from ordinary training. No comparison to a distilled student is implied.

## What the primary sources establish

| Question | Public findings and limits | Test for N1 |
|---|---|---|
| How strongly should rows learn? | [Engram](https://arxiv.org/pdf/2601.07372v1) uses a 5× table learning rate with zero decay. [Many Sites, Rich Gates](https://arxiv.org/pdf/2612.13575v1#page=42) gets comparable results at 0.9× and 5× with Lion. | Compare one higher-rate arm against an unchanged, verified control. Read the effective rate from the trace. Check frequent and once-touched rows separately. |
| What should consume a lookup? | [Chorus](https://arxiv.org/pdf/2611.23386v3#page=10) reuses one table across depths. Its best maximum order changes from three to four at larger fixed capacity. [Per-layer gating](https://arxiv.org/pdf/2612.13575v1#page=20) improves over scalar modulation in a separate study. | Test multiple learned feature gates on the same eight reads. Measure projection time and parameters. Vary order allocation separately. |
| Do important phrases deserve their own rows? | A [dedicated frequent tier](https://arxiv.org/pdf/2601.16531v2#page=6) improved loss by only 0.001 against substantially larger run variation. [GateRQ](https://arxiv.org/pdf/2610.35985v2) finds that frequent rows can be poor candidates for higher precision. | Estimate costly conflicting updates from training only. Compare against frequency and random selection at equal capacity. Check rare facts, alternate wording and [answer priors](https://aclanthology.org/2021.emnlp-main.564/). |
| Can rows start with useful information? | [COUNT](https://arxiv.org/pdf/2610.20456v1) builds next-token evidence from training counts. [Memory Grafting](https://arxiv.org/pdf/2605.20948v1) saves hidden states from a stronger model. [TF-Engram](https://arxiv.org/pdf/2607.07388v1#page=10) uses external phrase memory with a frozen backbone. | Price a count-derived baseline before a new teacher pass. Current sparse Qwen next-token probabilities cannot reproduce teacher hidden states. |
| Does higher precision improve recall? | [Low-bit n-grams](https://arxiv.org/pdf/2610.31646v1#page=4) and [two-bit memory](https://arxiv.org/pdf/2610.21810v3#page=5) show small average losses for specific codecs. [GateRQ](https://arxiv.org/pdf/2610.35985v2) shows rare facts can be lost first. | FP32 increases bytes per row without a demonstrated N1 benefit. Check rare facts separately before trading precision for more rows. |
| Are the other rows in a sector useful? | [Bandana](https://arxiv.org/pdf/1811.05922v2) and [MaxEmbed](https://minhui-xie.github.io/papers/asplos24-maxembed.pdf) exploit co-access. [LLM in a flash](https://arxiv.org/pdf/2312.11514v3) bundles related weights. [Prefetch deadlines](https://arxiv.org/pdf/2611.13413v1) shows why the first consumer matters. | Arrange replicas using training traces. Check that every returned row matches the original, including fallback. Time real reads, dependency stalls and decoding. Published SSD speedups do not predict console SD speedups. |

## Measured on frozen N1 checkpoints

Controls A and B are jobs 209 and 211 at 2,048 steps. Both used 2,048 vocabulary IDs, the same raw windows, a 0.7 routing clamp, the same physical GPU and a 1× row learning rate. In the 8,388,608-row table, 61.70% and 61.47% of rows received at least one update. Every touched row moved. Rows touched once moved little. The two-token bank addresses each pair directly. The three- and four-token groups combine three and four hashed rows respectively.

About 37% of held-out four-token occurrences were unseen even though all their rows were active. None of the unseen occurrences shared an entire four-row tuple with a training phrase. Individual rows can still receive interfering updates. No inference about fact accuracy follows from row counts alone.

| Frozen change | A, extra bits per byte | B, extra bits per byte |
|---|---:|---:|
| Remove bigrams | 0.18965 | 0.19405 |
| Remove trigrams | 0.07312 | 0.06682 |
| Remove four-grams | 0.00772 | 0.00604 |
| Bypass memory | 0.49081 | 0.49894 |
| Raise gate logit by one | 0.00002 | 0.00001 |
| Multiply memory contribution by 1.25 | 0.00258 | 0.00377 |

These are marginal effects on the same 512 text windows, 186,916 bytes. They are non-additive. Many gates were already close to one. A small four-gram effect cannot predict a retrained architecture. The separate storage experiment used 8,164 windows after dropping 28 with terminal EOS targets. On both maps, the paired 95% intervals for FP16 and per-row scaled INT8 versus FP32 include zero. Symmetric INT4 raised loss by 0.000304 and 0.000267 bits per byte. No equivalence margin or rare-fact test was applied.

### Factual question dependence

On 100 four-choice questions at step 2,048, the same answers were scored under the true prompt and a length-matched, unrelated prompt. Subtract the unrelated margin from the true margin, where margin means correct log probability less best distractor. Both controls scored 34/100 with the true question. With the unrelated question A scored 26 and B scored 28.

Disabling the entire table changed this question-specific margin by −0.392 nats in A (95% interval −0.737 to −0.052) and −0.306 in B (−0.662 to +0.044). A lost 14 correct answers and gained 10. B lost 12 and gained 4. All individual order intervals include zero for this measure. The result supports testing factual recall separately from average text loss. It cannot identify a row as the store of a fact. See the same experimental checkout at `fe697f0`, `NGRAM-20.md` and `evidence/ngram-factual-20.json` for the paired analysis, source pins and limitations.

## Derived from the held-out lookup trace

A 512-byte sector holds eight untagged FP16 rows of 32 values. With a 64-byte header, one primary row and six tagged copies fit with aligned payloads. At a 960 MiB total image budget, packing companions beside a trigram reduces eight cold reads to 5.295 and 5.315 on average for full histories in simulation. About 29% of full histories gain nothing. The worst case is still eight reads. This layout uses 448 MiB more than the original. Extra copies preserve the same predictions. To retrieve new facts, train additional distinct entries and a reader that can use them.

## Evidence and discovery

- From the Tensor64 workspace open `research/t64-ml-research/library/notes/2026-ngram-memory.md`. The private local library contains 14 added primary PDFs and notes alongside the earlier Engram sources. The index and SHA-256 provenance are in `INDEX.md` and `SOURCES.json` at the library root. Keep local paper copies there.
- The experimental checkout is `codesign/l1-20261211/lead/stack-20261219` at commit `a5beb8aeceba3aec5158908cf4f9b1ec62c4313a`. Start with `NGRAM-20.md`, then `evidence/ngram-pins-20.json`, `ngram-memory-20.json`, the coverage and page JSONs under `evidence/`, and the scripts under `proof/`. The row movement check is in `codesign/l1-20261211/lead/infra-recipe-20261220-evidence/row-change/ROW-CHANGE-20261220.md`.
- The ML review is in `codesign/l1-20261211/cycle-12b-20261212/ml-20261213/research-20261219/engram-utilization-20261220/ASSESSMENT.md`. The hardware cross-check is under `codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/m19/`. Require a hardware test before claiming faster decoding.
- Search terms for supplementary agent history include `n-gram`, `ngram`, `Engram` and `NGRAM-20`. Deduplicate hits by session and check the index timestamp. The papers and the experiment pins are the evidence of record.
