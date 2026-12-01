Completed **G2-A decoding study**: 960 outputs, 48 cells, CPU only; all 960 blind rubric decisions frozen before opening arm/checkpoint labels.

**Verdict:** No decoding arm reaches coherence >=10/20 in either format on any checkpoint. Decoding alone does not rescue G2 on this exploratory panel; training changes (G2-B) are needed.

**Provisional on-device default: repetition penalty 1.3 with raw prompts.** rep1.3 gives A2 raw 7/20 coherence [3,11], versus greedy 0/20 and no-repeat-3 or the combined arm 5/20. A2 chat is 6/20 [2,10]. Severe repetition falls from 20/20 to 0/20 on A2 raw and 19/20 to 1/20 on A2 chat. CE remains 0/20 in both formats and KD is 1/20 raw, 0/20 chat. These overlapping exploratory intervals do not establish a statistically superior arm. A2 rep1.3 raw still has 14/20 outputs with material factual errors; coherent does not imply correct or on topic.

Apply the penalty once to seen prompt/prefix tokens (positive logits /1.3; negative logits ×1.3), then argmax. A 2 KiB seen-token bitset suffices; n-gram state is 0 B and no top-k sort is needed. This is an analytic VR4300 design; latency and numeric parity still need console measurement.

Inspect the uploaded [report](https://mac.local/api/attachments/293f0d9e-b8f2-444b-abe1-c67e08329514/content?download=1) · [results](https://mac.local/api/attachments/b1ab3882-4a4d-4bb8-b0f4-1ab2f82f9992/content?download=1) · [receipt](https://mac.local/api/attachments/05cb3b8f-1ca2-4b34-bb9c-7449a834eaf9/content?download=1). The report and results contain 95% prompt-bootstrap intervals for every metric (10,000 resamples). Below are the per-cell point estimates; raw/chat denominators remain separate. C = coherence /20; R = severe repetition /20 (repeated token-4gram fraction ≥0.5); D2 = macro token distinct-2; L = mean content tokens; EOS = actual termination rate.

| Checkpoint | Format | Arm | C /20 | R /20 | D2 | L | EOS |
|---|---|---|---:|---:|---:|---:|---:|
| CE | raw | greedy | 0 | 17 | 0.128 | 105.0 | 20% |
| CE | raw | rep1.1 | 0 | 9 | 0.418 | 100.0 | 25% |
| CE | raw | rep1.3 | 0 | 0 | 0.832 | 99.0 | 40% |
| CE | raw | norep3 | 0 | 0 | 0.634 | 104.8 | 20% |
| CE | raw | norep4 | 1 | 0 | 0.516 | 102.6 | 25% |
| CE | raw | t0.7_p0.9 | 1 | 0 | 0.801 | 115.3 | 15% |
| CE | raw | t0.9_p0.9 | 0 | 0 | 0.881 | 119.2 | 10% |
| CE | raw | rep1.1_norep3 | 1 | 0 | 0.724 | 97.0 | 40% |
| CE | chat | greedy | 0 | 19 | 0.192 | 128.0 | 0% |
| CE | chat | rep1.1 | 0 | 11 | 0.389 | 121.6 | 10% |
| CE | chat | rep1.3 | 0 | 0 | 0.970 | 111.7 | 45% |
| CE | chat | norep3 | 0 | 0 | 0.705 | 127.0 | 5% |
| CE | chat | norep4 | 0 | 0 | 0.550 | 122.6 | 15% |
| CE | chat | t0.7_p0.9 | 0 | 3 | 0.588 | 121.8 | 15% |
| CE | chat | t0.9_p0.9 | 0 | 1 | 0.794 | 111.3 | 20% |
| CE | chat | rep1.1_norep3 | 0 | 0 | 0.806 | 125.2 | 5% |
| KD | raw | greedy | 0 | 17 | 0.095 | 108.8 | 15% |
| KD | raw | rep1.1 | 0 | 9 | 0.353 | 104.3 | 20% |
| KD | raw | rep1.3 | 1 | 0 | 0.813 | 101.8 | 50% |
| KD | raw | norep3 | 0 | 0 | 0.624 | 103.5 | 20% |
| KD | raw | norep4 | 0 | 0 | 0.489 | 108.8 | 15% |
| KD | raw | t0.7_p0.9 | 1 | 0 | 0.706 | 108.5 | 20% |
| KD | raw | t0.9_p0.9 | 0 | 0 | 0.857 | 110.5 | 15% |
| KD | raw | rep1.1_norep3 | 1 | 0 | 0.716 | 102.0 | 30% |
| KD | chat | greedy | 0 | 19 | 0.182 | 128.0 | 0% |
| KD | chat | rep1.1 | 0 | 14 | 0.365 | 128.0 | 0% |
| KD | chat | rep1.3 | 0 | 0 | 0.959 | 115.5 | 40% |
| KD | chat | norep3 | 0 | 0 | 0.730 | 127.0 | 5% |
| KD | chat | norep4 | 0 | 0 | 0.578 | 128.0 | 0% |
| KD | chat | t0.7_p0.9 | 0 | 7 | 0.499 | 128.0 | 0% |
| KD | chat | t0.9_p0.9 | 0 | 1 | 0.852 | 115.9 | 20% |
| KD | chat | rep1.1_norep3 | 0 | 0 | 0.805 | 125.8 | 5% |
| A2 | raw | greedy | 0 | 20 | 0.088 | 128.0 | 0% |
| A2 | raw | rep1.1 | 1 | 12 | 0.365 | 128.0 | 0% |
| A2 | raw | rep1.3 | 7 | 0 | 0.883 | 112.0 | 30% |
| A2 | raw | norep3 | 5 | 0 | 0.794 | 100.0 | 35% |
| A2 | raw | norep4 | 3 | 0 | 0.695 | 95.3 | 40% |
| A2 | raw | t0.7_p0.9 | 2 | 8 | 0.430 | 126.8 | 5% |
| A2 | raw | t0.9_p0.9 | 4 | 0 | 0.772 | 125.0 | 5% |
| A2 | raw | rep1.1_norep3 | 5 | 0 | 0.843 | 113.1 | 25% |
| A2 | chat | greedy | 1 | 19 | 0.078 | 128.0 | 0% |
| A2 | chat | rep1.1 | 1 | 16 | 0.174 | 128.0 | 0% |
| A2 | chat | rep1.3 | 6 | 1 | 0.885 | 115.5 | 20% |
| A2 | chat | norep3 | 2 | 0 | 0.753 | 115.6 | 35% |
| A2 | chat | norep4 | 2 | 0 | 0.687 | 107.3 | 30% |
| A2 | chat | t0.7_p0.9 | 0 | 14 | 0.319 | 124.2 | 5% |
| A2 | chat | t0.9_p0.9 | 2 | 1 | 0.727 | 121.3 | 15% |
| A2 | chat | rep1.1_norep3 | 1 | 0 | 0.820 | 108.0 | 30% |

**Paths and SHA-256 prefixes** (full digests in the downloadable receipt and attachments):

- `/Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding/REPORT.md` — `c7b15369b7ef`
- `/Volumes/NVM/Tensor64-Private/g2a_decoding/results.json` — `c0b8f1d6f61e`
- `/Volumes/NVM/Tensor64-Private/g2a_decoding/receipt.json` — `e59b82c5d2df`

**Wall time:** completed resumed CPU invocation 4018.3 s (66.97 min); preceding failed invocation 1240.7 s; recorded driver total 5258.9 s (87.65 min). Completed-cell compute 5017.7 s includes 1185.8 s reused without regeneration. Blind grading elapsed 548.9 s (9.15 min), excluding initial 40-row reading. Queue/recovery gaps and earlier diagnosis are excluded.

**Verification:** all 960 blind prompt/text displays match their keyed original outputs; all 48 cells have 20 unique prompts; checkpoint outputs and report/results/grades match receipt hashes; uploaded bytes and hashes match local artifacts. Ten v4 CE deterministic cells were preserved; v5 fixed the sampler API and generated the other 38 cells. Source, checkpoint and tokenizer bindings are retained in the receipt.

**Limits:** HOST / UNCLEAN, single grading reader, one seed per stochastic row, exploratory bootstrap with no multiplicity correction. A 0/20 cell gives a degenerate empirical [0,0] interval, not a zero population-rate claim. No lockbox, GPU or physical-console run. The intervals overlap; the selected arm is a provisional engineering default, not a demonstrated statistically superior sampler.

Residuals: 178 legacy train and 4 validation hits unresolved; 297 train and 2 selection lexical candidates excluded without independent disposition; semantic, near-duplicate, source-family and all-turn SFT disjointness not established.

Study work is complete. G2-B training changes remain the next path under [SCO-864 (Tensor64 major thread)](https://mac.local/SCO/issues/SCO-864); no additional generation is needed on this issue.
