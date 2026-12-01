# G2-A decoding study — HOST / UNCLEAN

No decoding arm reaches coherence >=10/20 in either format on any checkpoint. Decoding alone does not rescue G2 on this exploratory panel; training changes (G2-B) are needed.

Each cell has the same 20 exploratory prompts. Values in brackets are prompt-bootstrap 95% percentile intervals (10,000 resamples, seed 868). Coherence uses blinded rubric-v1 reading; severe repetition is token-4gram repetition fraction >=0.5. Distinct-2 is a macro-average of token bigram uniqueness. Length excludes EOS/pad. EOS is actual token-0 termination, not the length cap.

| Checkpoint | Format | Arm | Coherence /20 | Repetition /20 | Distinct-2 | Mean tokens | EOS rate |
|---|---|---|---:|---:|---:|---:|---:|
| CE | raw | greedy | 0.0 [0.0, 0.0] | 17.0 [14.0, 20.0] | 0.128 [0.087, 0.178] | 105.0 [82.1, 121.6] | 0.200 [0.050, 0.400] |
| CE | raw | rep1.1 | 0.0 [0.0, 0.0] | 9.0 [5.0, 13.0] | 0.418 [0.287, 0.557] | 100.0 [77.0, 119.2] | 0.250 [0.100, 0.450] |
| CE | raw | rep1.3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.832 [0.679, 0.976] | 99.0 [77.3, 118.2] | 0.400 [0.200, 0.600] |
| CE | raw | norep3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.634 [0.510, 0.741] | 104.8 [81.5, 121.6] | 0.200 [0.050, 0.400] |
| CE | raw | norep4 | 1.0 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.516 [0.407, 0.612] | 102.6 [80.9, 121.6] | 0.250 [0.100, 0.450] |
| CE | raw | t0.7_p0.9 | 1.0 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.801 [0.747, 0.849] | 115.3 [100.6, 128.0] | 0.150 [0.000, 0.300] |
| CE | raw | t0.9_p0.9 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.881 [0.773, 0.949] | 119.2 [104.1, 128.0] | 0.100 [0.000, 0.250] |
| CE | raw | rep1.1_norep3 | 1.0 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.724 [0.581, 0.846] | 97.0 [74.5, 116.5] | 0.400 [0.200, 0.600] |
| CE | chat | greedy | 0.0 [0.0, 0.0] | 19.0 [17.0, 20.0] | 0.192 [0.155, 0.230] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| CE | chat | rep1.1 | 0.0 [0.0, 0.0] | 11.0 [7.0, 15.0] | 0.389 [0.298, 0.490] | 121.6 [112.0, 128.0] | 0.100 [0.000, 0.250] |
| CE | chat | rep1.3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.970 [0.947, 0.987] | 111.7 [99.5, 122.2] | 0.450 [0.250, 0.650] |
| CE | chat | norep3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.705 [0.668, 0.739] | 127.0 [125.2, 128.0] | 0.050 [0.000, 0.150] |
| CE | chat | norep4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.550 [0.499, 0.599] | 122.6 [113.7, 128.0] | 0.150 [0.000, 0.300] |
| CE | chat | t0.7_p0.9 | 0.0 [0.0, 0.0] | 3.0 [0.0, 6.0] | 0.588 [0.475, 0.693] | 121.8 [113.0, 128.0] | 0.150 [0.000, 0.300] |
| CE | chat | t0.9_p0.9 | 0.0 [0.0, 0.0] | 1.0 [0.0, 3.0] | 0.794 [0.688, 0.880] | 111.3 [94.6, 124.5] | 0.200 [0.050, 0.400] |
| CE | chat | rep1.1_norep3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.806 [0.783, 0.826] | 125.2 [119.5, 128.0] | 0.050 [0.000, 0.150] |
| KD | raw | greedy | 0.0 [0.0, 0.0] | 17.0 [14.0, 20.0] | 0.095 [0.068, 0.122] | 108.8 [89.6, 128.0] | 0.150 [0.000, 0.300] |
| KD | raw | rep1.1 | 0.0 [0.0, 0.0] | 9.0 [5.0, 13.0] | 0.353 [0.248, 0.467] | 104.3 [80.7, 123.5] | 0.200 [0.050, 0.400] |
| KD | raw | rep1.3 | 1.0 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.813 [0.642, 0.953] | 101.8 [79.8, 119.5] | 0.500 [0.300, 0.700] |
| KD | raw | norep3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.624 [0.496, 0.732] | 103.5 [79.0, 122.7] | 0.200 [0.050, 0.400] |
| KD | raw | norep4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.489 [0.387, 0.577] | 108.8 [89.6, 128.0] | 0.150 [0.000, 0.300] |
| KD | raw | t0.7_p0.9 | 1.0 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.706 [0.602, 0.795] | 108.5 [89.7, 124.2] | 0.200 [0.050, 0.400] |
| KD | raw | t0.9_p0.9 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.857 [0.713, 0.957] | 110.5 [90.2, 128.0] | 0.150 [0.000, 0.300] |
| KD | raw | rep1.1_norep3 | 1.0 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.716 [0.572, 0.838] | 102.0 [79.3, 121.0] | 0.300 [0.100, 0.500] |
| KD | chat | greedy | 0.0 [0.0, 0.0] | 19.0 [17.0, 20.0] | 0.182 [0.137, 0.228] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| KD | chat | rep1.1 | 0.0 [0.0, 0.0] | 14.0 [10.0, 18.0] | 0.365 [0.278, 0.456] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| KD | chat | rep1.3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.959 [0.927, 0.984] | 115.5 [104.6, 124.1] | 0.400 [0.200, 0.600] |
| KD | chat | norep3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.730 [0.710, 0.750] | 127.0 [124.8, 128.0] | 0.050 [0.000, 0.150] |
| KD | chat | norep4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.578 [0.540, 0.613] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| KD | chat | t0.7_p0.9 | 0.0 [0.0, 0.0] | 7.0 [3.0, 11.0] | 0.499 [0.403, 0.595] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| KD | chat | t0.9_p0.9 | 0.0 [0.0, 0.0] | 1.0 [0.0, 3.0] | 0.852 [0.769, 0.914] | 115.9 [102.6, 126.5] | 0.200 [0.050, 0.400] |
| KD | chat | rep1.1_norep3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.805 [0.779, 0.829] | 125.8 [121.4, 128.0] | 0.050 [0.000, 0.150] |
| A2 | raw | greedy | 0.0 [0.0, 0.0] | 20.0 [20.0, 20.0] | 0.088 [0.044, 0.137] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| A2 | raw | rep1.1 | 1.0 [0.0, 3.0] | 12.0 [8.0, 16.0] | 0.365 [0.268, 0.461] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| A2 | raw | rep1.3 | 7.0 [3.0, 11.0] | 0.0 [0.0, 0.0] | 0.883 [0.822, 0.935] | 112.0 [99.3, 122.7] | 0.300 [0.100, 0.500] |
| A2 | raw | norep3 | 5.0 [2.0, 9.0] | 0.0 [0.0, 0.0] | 0.794 [0.765, 0.825] | 100.0 [80.5, 117.5] | 0.350 [0.150, 0.550] |
| A2 | raw | norep4 | 3.0 [0.0, 6.0] | 0.0 [0.0, 0.0] | 0.695 [0.661, 0.729] | 95.3 [76.3, 112.5] | 0.400 [0.200, 0.600] |
| A2 | raw | t0.7_p0.9 | 2.0 [0.0, 5.0] | 8.0 [4.0, 12.0] | 0.430 [0.333, 0.531] | 126.8 [124.5, 128.0] | 0.050 [0.000, 0.150] |
| A2 | raw | t0.9_p0.9 | 4.0 [1.0, 8.0] | 0.0 [0.0, 0.0] | 0.772 [0.713, 0.826] | 125.0 [119.2, 128.0] | 0.050 [0.000, 0.150] |
| A2 | raw | rep1.1_norep3 | 5.0 [2.0, 9.0] | 0.0 [0.0, 0.0] | 0.843 [0.824, 0.863] | 113.1 [98.7, 125.1] | 0.250 [0.050, 0.450] |
| A2 | chat | greedy | 1.0 [0.0, 3.0] | 19.0 [17.0, 20.0] | 0.078 [0.041, 0.125] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| A2 | chat | rep1.1 | 1.0 [0.0, 3.0] | 16.0 [12.0, 19.0] | 0.174 [0.095, 0.267] | 128.0 [128.0, 128.0] | 0.000 [0.000, 0.000] |
| A2 | chat | rep1.3 | 6.0 [2.0, 10.0] | 1.0 [0.0, 3.0] | 0.885 [0.814, 0.942] | 115.5 [103.1, 126.2] | 0.200 [0.050, 0.400] |
| A2 | chat | norep3 | 2.0 [0.0, 5.0] | 0.0 [0.0, 0.0] | 0.753 [0.732, 0.775] | 115.6 [106.8, 123.5] | 0.350 [0.150, 0.550] |
| A2 | chat | norep4 | 2.0 [0.0, 5.0] | 0.0 [0.0, 0.0] | 0.687 [0.648, 0.730] | 107.3 [91.0, 121.5] | 0.300 [0.100, 0.500] |
| A2 | chat | t0.7_p0.9 | 0.0 [0.0, 0.0] | 14.0 [10.0, 18.0] | 0.319 [0.205, 0.444] | 124.2 [116.8, 128.0] | 0.050 [0.000, 0.150] |
| A2 | chat | t0.9_p0.9 | 2.0 [0.0, 5.0] | 1.0 [0.0, 3.0] | 0.727 [0.611, 0.826] | 121.3 [113.3, 128.0] | 0.150 [0.000, 0.300] |
| A2 | chat | rep1.1_norep3 | 1.0 [0.0, 3.0] | 0.0 [0.0, 0.0] | 0.820 [0.795, 0.842] | 108.0 [92.2, 121.6] | 0.300 [0.100, 0.500] |

Recommended on-device default: **rep1.3**, raw prompts (provisional deterministic default). rep1.3 gives A2 raw 7/20 coherence [3,11], versus greedy 0/20 and no-repeat-3 or the combined arm 5/20. A2 chat is 6/20 [2,10]. Severe repetition falls from 20/20 to 0/20 on A2 raw and 19/20 to 1/20 on A2 chat. CE remains 0/20 in both formats and KD is 1/20 raw, 0/20 chat. These overlapping exploratory intervals do not establish a statistically superior arm. A2 rep1.3 raw still has 14/20 outputs with material factual errors; coherent does not imply correct or on topic.

Apply the penalty once to each distinct token seen in the prompt or generated prefix: positive logit /1.3, negative logit *1.3, then argmax (lowest token ID on ties). Update seen state after each token; stop at EOS 0. A 16,384-bit set costs 2,048 bytes and requires no token-history buffer for this bounded single response. No n-gram state and no sort. Retain at most 512 tokens in the model context, matching the tested model limits. This is an analytic design, not a console implementation or measured latency.

VR4300 implementation budget (ANALYTIC, no console measurement here): greedy argmax requires no sort. Repetition penalties can use a 16K-bit seen set (2,048 B) plus <=512 uint16 history IDs (1,024 B). No-repeat 3/4 can scan that same bounded history for suffix matches and mask logits without a hash table. Total history/seen state is <=3,072 B, with no top-k sort. Temperature/top-p arms used a full-vocabulary sort on the host and are not proposed as an equivalent console implementation.

Limitations: one grading reader; checkpoint/arm labels hidden during rubric scoring, outputs may reveal stylistic differences. Bootstrap intervals condition on these 20 prompts and one seed per stochastic row; they omit grader and model-training uncertainty. An all-zero observed cell produces a [0,0] empirical bootstrap interval; this is not evidence of zero population probability. There are 48 exploratory cells and no multiplicity correction. The assumed chat wrapper was not documented as a training template. A2 has a different architecture/tokenizer and far greater training exposure; cross-checkpoint differences are descriptive. Batch identity was checked on three prompts for eight greedy tokens per checkpoint, not every sampling trajectory. No GPU, lockbox, training, physical-console run or clean-data claim.

Residuals: 178 legacy train and 4 validation hits unresolved; 297 train and 2 selection lexical candidates excluded without independent disposition; semantic, near-duplicate, source-family and all-turn SFT disjointness not established.

Wall time: completed resumed invocation 4018.3 s (66.97 min); preceding failed invocation 1240.7 s; recorded driver invocations total 5258.9 s (87.65 min). Saved-cell compute totals 5017.7 s, including 1185.8 s reused without regeneration. Blind grading elapsed 548.9 s (9.15 min), excluding the first 40-row reading. Recovery/queue gaps and earlier diagnosis are excluded.

Provenance: original v4 completed ten CE deterministic cells; v5 corrected the unsupported Tensor.searchsorted call to torch.searchsorted and generated the remaining 38 cells. No stochastic output from the failed call was reused. Generation receipt binds inputs, source snapshot and checkpoint-output hashes; per-cell bindings preserve both generator versions. All 960 blind displays were checked against their keyed original prompt and continuation after grades were finalized.

Results: `/Volumes/NVM/Tensor64-Private/g2a_decoding/results.json`. Receipt: `/Volumes/NVM/Tensor64-Private/g2a_decoding/receipt.json`.
