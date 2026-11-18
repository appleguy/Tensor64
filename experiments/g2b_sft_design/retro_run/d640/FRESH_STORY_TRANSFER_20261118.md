# D640 TinyStories continuation: fresh-opening transfer (job 38)

**Decision:** Keep the unchanged CE parent. Do not promote or extend this TinyStories-only continuation based on this pilot.

The same D640 Q15 shared-C diagnostic and t75 policy generated each of the two checkpoint arms for twelve newly authored openings. The archived WRX80 GPU2 runner finished at 20:20:38Z with rc=0 and the exact CUDA dot canary. The verifier bound the runner, tokenizer, panel, artifacts and logged terminal; for each arm it verified all 12 output ID tapes, stop reasons and text. The sealed blind review rated each side from text before opening the answer key (one reviewer). No normalized ASCII eight-word sequence from the openings appeared in the exact 2,048-row pilot train or 96-row pilot validation files; this says nothing about overlap with original pretraining. This is not native packed-C or physical-console parity.

| Measure | Unchanged CE | TinyStories continuation |
|---|---:|---:|
| Preserved opening premise and roles | 2/12 | 0/12 |
| Used that premise to advance the story causally | 1/12 | 0/12 |
| Reached a complete ending that addressed the opening | 0/12 | 0/12 |
| Passed all three | 0/12 | 0/12 |
| Median generated tokens | 23.5 | 63 |
| EOS / cap / unexpected control | 12 / 0 / 0 | 10 / 2 / 0 |

Continuity: 0 improved pairs and 2 regressed; causal progression: 0 improved and 1 regressed. Paired descriptive bootstrap intervals for both differences include zero. The sample is small, subject to a floor effect and the judgment of one reviewer; it does not establish a general regression. It does show that longer answers did not buy coherent transfer here. The earlier Fixed95 correct-and-complete result was also unchanged (1/95 each).

Next useful experiment: from the same unchanged CE checkpoint, compare equal **non-padding token budgets** of a deduplicated, clean short-story mixture versus the current recipe with matching packing, length, learning rate, optimizer, sampler and seeds. Define held-out continuity/causality/ending and EOS metrics before training, include an untouched test panel from different story sources, audit duplicates between splits, and include a base-heldout retention check rather than promoting based on in-domain loss or length. Do not repeat this exact diagnostic or use these openings for model selection and then report them as a blind test.

Private audit pins: receipt SHA-256 `9bf63f69c8603cabd67b7d612674b15cd70f3f4d595a3bee9847dd6c2facf12e`; sealed ratings SHA-256 `84c7d483fc19f345f1d1575d28d69af71b0ef396f8beb71f9f8a2045da2b244c`.
