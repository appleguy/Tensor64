Reviewer: Sol 6.1 xhigh; prompt sha256 93654fa2d57ca08f9c000dc83a4afa5bd781c6c1e8d48da26189b2b42432ae16

## Q1

HYPOTHESIS labels all rankings, proposed designs and forecasts below unless another label is explicit. Numerical identifiers (candidate/model names, precision formats, bibliographic years and the prompt digest) are not quantitative claims. Forecast intervals express subjective uncertainty, including training variability; they are not calibrated simulator intervals.

Rank by expected product-quality benefit at the throughput target, crediting acceleration only when reinvested in capacity:

- **First, (d) lookup memory.** Best initial bet for factual knowledge per incremental latency; the replicated row-scaling result supports a cautious extension. Defer per-layer embeddings until they beat simply adding rows.
- **Second, (b) streamed unshared cores/FFNs.** Additional distinct transformations can relieve weight-sharing limitations without increasing active MACs. Prefer the specified core-group experiment over an unrestricted streaming design.
- **Third, (a) resident dense width/depth.** Lowest implementation and optimization risk; test modest width and additional loops separately. Width's language-loss gain is insufficient evidence of factual-quality gain.
- **Fourth, (g) RSP redesign.** A reusable enabler, with no intrinsic quality improvement; prioritize unpack/scale overhead and end-to-end latency.
- **Fifth, (e) INT2/ternary.** Potentially changes the resident-capacity constraint, but quality retention requires a new training contract.
- **Sixth, (c) streamed MoE.** Keep the smaller top-1/shared experiment; routing and expert undertraining add uncertainty beyond dense unsharing.
- **Seventh, (f) concurrent CPU/RSP GEMV.** Defer broad implementation until a row-partition probe demonstrates net benefit after contention and synchronization.
- **Eighth, (h) speculation.** Drop for now: no demonstrated accurate, cheap draft, and verification does not create knowledge.

Also drop top-k expert expansion initially: extra active compute and traffic weaken the reason to use conditional capacity.

DERIVED optimistic whole-schedule overlap ceiling: (270 + 169) / max(270, 169) = 1.63x, using MEASURED-PHYS stage walls; dependencies and contention reduce it. This is not a concurrent-GEMV prediction.

## Q2

| Candidate / registration | Val NLL delta: HYPOTHESIS point [80% interval] | MC600 acc_norm delta: HYPOTHESIS point [80% interval] |
|---|---:|---:|
| C1, 4x rows | -0.035 [-0.070, +0.005] | +0.008 [-0.020, +0.036] |
| C1, 12x rows | -0.045 [-0.100, +0.015] | +0.012 [-0.025, +0.049] |
| C2a | -0.015 [-0.080, +0.060] | +0.004 [-0.030, +0.038] |
| C2b | -0.020 [-0.105, +0.075] | +0.005 [-0.035, +0.045] |
| C3 | -0.065 [-0.120, -0.010] | +0.015 [-0.015, +0.045] |
| C4 | -0.030 [-0.055, -0.005] | -0.004 [-0.033, +0.025] |
| C5 | -0.040 [-0.085, +0.005] | +0.010 [-0.020, +0.040] |
| Comparison protocol | HYPOTHESIS predictions at the requested 2.8B-token endpoint; matched data/order, tokenizer and evaluation | Pre-SFT deltas; intervals include seed variation and uncertainty about architectural effect |
| Family representatives, fixed before results | C1 uses 4x; C2 uses C2a | Larger variants are separately registered above, not selected post hoc |
| Final family ranking, better to worse | HYPOTHESIS: C3, C5, C1, C4, C2 | HYPOTHESIS: C3, C5, C1, C2, C4 |
| First proxy matching final family order, point prediction | HYPOTHESIS: 650M tokens, among the offered budgets | HYPOTHESIS: 650M tokens, among the offered budgets |
| Confidence in that exact proxy-order prediction | HYPOTHESIS: 0.35 probability | HYPOTHESIS: 0.20 probability; no offered budget is a reliable exact-order substitute |

## Q3

The loss improvement establishes better average next-token modeling under the validation distribution. The paired knowledge result is a warning against treating that as product improvement; its uncertainty does not establish that widening intrinsically harms knowledge. The post-SFT results also show task dependence. Neither result establishes that experts, lookup memory or depth would win automatically.

Allocate the next capacity experiment to unsharing transformations or expanding lookup rows, while retaining modest resident widening as the control. Lookup rows plausibly address lexical/factual associations; unshared depth plausibly addresses reusable processing. Experts need evidence that conditional specialization adds something beyond ordinary unsharing. Additional repeated depth adds processing, not new stored parameters.

**Single discriminating experiment:** a preregistered capacity-by-data continuation factorial using the existing narrow and wide checkpoints. Continue each on either the existing mixture or an English factual-QA/paraphrase-enriched mixture, with HYPOTHESIS budgets of 200M new tokens and three matched seeds per cell. Hold token count, optimizer/schedule, evaluation and subsequent SFT fixed; retain the actual compute difference as a reported limitation.

Measure held-out domain-separated NLL, paired knowledge-item margins with and without answer-length normalization, paraphrased free-form factual correctness, instruction adherence and EOS behavior. Improvement from the data intervention, especially in the wide model, supports a distribution/objective mismatch. A reproducible wide deficit across factual formats supports a capacity-placement or optimization problem. A deficit confined to normalized multiple choice supports an evaluation artifact. Disappearance across continuations or paired-item resampling supports estimation noise; continuation seeds do not replicate pretraining initialization. This distinguishes explanations before a larger architecture sweep.

## Q4

| Kernel / scope | Sustained rate: HYPOTHESIS MMAC/s point [80% interval] |
|---|---:|
| Symmetric per-row-scale INT4 GEMV | 165 [130, 215] |
| Batch-4 INT4 GEMM | 245 [180, 330] |
| Symmetric INT2 GEMV | 160 [105, 235] |

These are own forecasts for representative decoder matrix shapes, including weight unpack, scale application, tile setup and SP transfers. Count mathematical MACs, including all activation columns for GEMM; exclude unrelated CPU nonlinear stages. INT2 means its own weight format, not an INT4 operation relabeled by storage width. No forecast assumes sparse-operation discounts.

Per-row scales plausibly remove repeated scale work, but unpacking, loads and accumulation still consume issue opportunities. Batch reuse amortizes unpacking, while requiring independent activation columns; it benefits prefill or verification and cannot batch causally unavailable decode states. INT2 reduces traffic but may exchange that saving for extraction and sign-handling instructions. It is not automatically a throughput doubling.

**Largest potential Pareto shift: lower-bit resident weights**, if their quality retention permits more useful distinct capacity within memory. **Highest-confidence near-term lever: per-row INT4 kernel/layout redesign.** Faster GEMV alone leaves the measured CPU stages.

Training must reproduce the exact deployed scale granularity, clipping, activation quantization, rounding and accumulator behavior. Start with the tied embedding/head at the existing precision, then ablate it separately. Compare enlarged low-bit and existing INT4 models at equal deployed memory, latency and training data. [Ma et al., BitNet technical report (2025)](https://arxiv.org/abs/2504.12285v2) supports native low-bit training as prior art; it supplies no N64-rate or tiny-model quality guarantee.

## Q5

**Routing:** use previous-token hidden-state routing, trained with exactly that causal lag and with routes latched across loops. Fetch the next token's expert only after the current token's final use releases its layer slot. Explicitly handle prompt startup and the transition to decoding. A route depending on the not-yet-sampled current token cannot be available during that earlier window.

Token-ID hashing is a cheap routing baseline, but lacks learned hidden-state specialization. Early-layer routing is a follow-up only if its address-ready time still precedes the consuming layer sufficiently. At-layer routing exposes the fetch dependency and should be rejected for the first streaming implementation. Do not substitute a later, more informative training-time router for the deployable one.

**SDRAM:** HYPOTHESIS proposed allocations within the available model-data space: 40 MiB expert ceiling, 8 MiB dense/scales/metadata reserve, 8 MiB hot Engram rows/cache. Keep the full lookup table on SD. Start with the smaller expert family and let the cache use unused expert capacity; the ceiling allows testing the larger bank without claiming it is preferable. Pack hot rows by observed access frequency, and account for padding and metadata in actual bytes. RDRAM expert-slot reuse needs its own lifetime proof; spare cart SDRAM does not solve that constraint.

**Pre-registration:** HYPOTHESIS probability 0.55 that top-1/shared MoE improves paired MC accuracy over the equal-active-MAC dense control at the requested training endpoint. This is weak support, consistent with the broad Q2 interval. Lower NLL alone would not qualify it for deployment: require common-SFT instruction/factual evaluation and the existing EOS guard. Historical unmatched MoE results are a negative prior, not a controlled rejection of this design.

## Q6

Build **per-token SD lookup tables** first. Their measured access cost is small enough to test additional learned memory without redesigning the core or committing to a topic classifier. Defer prompt-time expert/topic banks: an incorrect initial choice can strand relevant knowledge for the whole response.

The main failure mode is undertrained rare rows: storage capacity increases while usable factual coverage barely changes. Random-read tail latency under shared traffic is the accompanying hardware risk.

Cheap test: a matched HYPOTHESIS 200M-token baseline-versus-4x row ablation, with held-out factual paraphrases, free-form answers and row-frequency/collision statistics. Treat it as a screen, not validated rank transfer. Replay the resulting access traces on the console alongside representative PI work, including uncached reads and tail latency. Require quality movement beyond seed variation before training the largest table.

## Q7

Freeze the executable schedule, numerical oracle, exact-byte allocations and stage predictions before each held-out run; preserve the existing calibration until both results are scored. These are own HYPOTHESIS physical forecasts, with 80% intervals:

- **C2b expert-slot reuse plus SD lookup:** 560 [490, 720] ms/token. Replay repeated and changing routes with identical compute, alongside the smaller-bank control. Exercise last-use-to-prefetch boundaries, first decode token and SD/PI serialization. Record address-ready times, queue waits, CPU stages, RSP/SP activity, canaries and actual allocation high-water. A fast run that consumed stale or overwritten experts fails. This tests the extrapolated scheduling mechanism and the claimed memory rescue.
- **C3 complete streamed-core schedule plus SD lookup:** 550 [485, 690] ms/token. Compare against a resident/shared control with matched active MACs and identical lookup traces. Verify each streamed group's identity and output, and measure exposed PI wait and total latency under the single-buffer lifetime plan. This tests whether the fitted FFN-streaming cost transfers to full-core traffic and shared-bus dependencies.

Both must satisfy the brief's MEASURED-PHYS memory safety threshold under the standard locked, crash-recoverable console protocol. These experiments resolve fragile feasibility claims; nearby resident width/depth already have a more relevant held-out calibration case.

## Q8

- **Assistant-shaped English training targets.** Knowledge statements alone may not teach concise answers, abstention, paraphrase invariance and stopping. Cheap test: replace a fixed token allotment with decontaminated English factual-QA, corrections and short instruction examples; compare common-SFT free-form factuality and EOS behavior. [Eldan and Li, TinyStories (2023)](https://arxiv.org/abs/2305.07759v2) supports the importance of a learnable data distribution, not general-assistant capability.
- **Role specialization across reused passes.** Identical weights may spend repeated compute without acquiring distinct processing roles. Cheap test: pass-conditioned normalization or small per-loop residual deltas against a parameter-matched shared control. Measure intermediate-pass loss and factual/instruction results, not just endpoint NLL. [Liu et al., MobileLLM (2024)](https://arxiv.org/abs/2402.14905v2) motivates examining architecture and sharing patterns; extrapolation to this smaller recurrent model is HYPOTHESIS.
- **Useful context per byte and per unit latency.** Prompt truncation and English token fragmentation may suppress assistant performance independently of dense capacity. Cheap test: audit real English task lengths and tokens per answer, then compare context-length and tokenizer alternatives on identical text using bits-per-byte and complete-prompt factual/instruction evaluation. Repack actual KV/state memory before claiming a feasible gain.
