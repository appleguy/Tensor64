# Distillation into an N64-sized English LM

## Answers to the brief

**Claim labels:** **REPORTED** = stated by a cited source or the supplied Tensor64 facts; **ANALYTIC** = calculation or inference from stated facts; **HYPOTHESIS** = recommendation or prediction requiring an experiment.

**Bottom line. — HYPOTHESIS:** Distillation is now compelling enough to make it a first-class Tensor64 training path, but the best first move is **not** “run the biggest teacher we can.” For the 11–80M regime, the evidence favors a controlled teacher-size sweep, starting with the untouched Qwen3.5-0.8B teacher and the cross-tokenizer machinery already underway. The genuinely exciting wrinkle is that repeated G1 training makes **offline teacher signals unusually economical**: score each unique context once, then reuse the soft labels on every replay.

### Question one — mechanisms and current state of the art

**REPORTED:** Modern small-model pretraining increasingly uses token-distribution distillation, not merely teacher-generated text. Gemma 2 replaced one-hot next-token supervision for its smaller models with distributions from a larger teacher and deliberately trained the 2B/9B models far beyond compute-optimal token counts. Gemma 3 went further: all sizes, including 1B, use KD; rather than materializing the full vocabulary, its report describes sampling **256 logits per token according to teacher probability and renormalizing the sampled set**. Its QAT stage then uses the non-quantized checkpoint as the teacher. citeturn16view7turn16view8turn17view0

**REPORTED:** Meta reports that Llama 3.2 1B/3B were structured-pruned from Llama 3.1 8B and then pretrained with token-level targets from the 8B and 70B models. MobileLLM-Pro likewise reports forward-KL KD throughout pretraining from Llama-4-Scout and explicitly uses a full 202,048-way teacher distribution; its 4-bit stage switches to self-distillation from the full-precision student checkpoint. Apertus's 2026 family expansion is another useful systems precedent: the 8B teacher was scored over 1.7T tokens, retaining top-256 of a roughly 131K vocabulary, and the students used 90% KD / 10% hard-label CE. citeturn16view9turn21view0turn16view1turn17view3turn17view4

**ANALYTIC:** Qwen3 is different evidence: its report describes Qwen2.5-assisted PDF cleanup and **trillions of synthetic textbook/QA/instruction/code tokens**, but the reviewed report does not establish teacher-logit base-pretraining KD. I likewise found no primary source in this review establishing logit-KD base pretraining for SmolLM/SmolLM2, and no public Qwen3.5 small-base pretraining report that lets us count Qwen3.5 as a positive logit-KD example. Those should therefore be treated as *unknown*, not as negative evidence. citeturn16view6

**REPORTED:** For offline same-token KD, naive top-\(k\) is not the only option anymore. A 2025 sparse-logit method shows that deterministic top-\(k\) truncation biases the KD gradient, whereas importance-sampled teacher logits can give an unbiased estimator in expectation and remain close to full KD at low overhead. Separately, a 2026 practical study using top-100 cached teacher outputs reports near-online training behavior while substantially improving training throughput. DistillKit now implements polynomial distribution approximation, residual quantization and bit packing specifically to make billion-token offline-logit datasets practical. citeturn21view8turn16view0turn17view1turn17view2 fileciteturn19file0L1-L6

**ANALYTIC:** At Tensor64's 8,192-wordpiece vocabulary, dense fp16 logits cost **16,384 bytes/token**. For unique G1, that is **69.8–75.2 TB**; for the current 10B-token training schedule, 163.8 TB. A simple sparse representation using uint16 token IDs + fp16 values + one fp16 residual/tail value is:

| cache | bytes/token | unique G1 | 10B training tokens |
|---|---:|---:|---:|
| **ANALYTIC** top-32 | 130 | 0.554–0.597 TB | 1.30 TB |
| **ANALYTIC** top-64 | 258 | 1.10–1.18 TB | 2.58 TB |
| **ANALYTIC** top-100 | 402 | 1.71–1.85 TB | 4.02 TB |
| **ANALYTIC** top-128 | 514 | 2.19–2.36 TB | 5.14 TB |
| **ANALYTIC** top-256 | 1,026 | 4.37–4.71 TB | 10.26 TB |

**ANALYTIC:** This changes the engineering choice rather dramatically: **cache unique G1, not the 10B replay stream**. Top-64 or top-100 fits comfortably inside the stated ~4.4 TB free disk and can be replayed indefinitely; raw top-256 does not safely fit once checkpoints and metadata are included. Compression like DistillKit's could push higher \(k\) back into contention. fileciteturn19file0L1-L6

**REPORTED:** There is little evidence for elaborate temperature schedules. The 2025 distillation-scaling study found \(T=1\) best in its sweep and found pure KD statistically competitive at its optimum in the mostly non-repeated-data setting; Apertus instead uses a pragmatic 0.9 KD / 0.1 CE mixture, while Distilled Pretraining studies fixed KD weights such as 0.5 and 0.9. citeturn18view0turn17view3turn17view8  
**HYPOTHESIS:** For Tensor64, start at **\(T=1\), 75–90% KD + 10–25% hard CE**, rather than inventing a curriculum. Retaining hard CE is especially attractive because the project's factual NLL has already shown a capacity-limited regression.

**REPORTED:** Cross-tokenizer KD has moved quickly. ULD avoids vocabulary correspondence by comparing sorted/padded probability distributions through a transport-style objective. DSKD instead introduces dual prediction spaces using hidden-state projections. ALM compares likelihood over chunks that decode to approximately the same text and was specifically designed to make cross-tokenizer KD a drop-in training method without first converting the teacher's tokenizer. citeturn16view5turn21view2turn21view1

**REPORTED:** 2025–2026 work has improved that picture further: CDM learns contextual token mappings; X-Token adds projection-guided correspondence; Byte-Level Distillation creates a common byte interface; and October 2026 work explicitly tackles *credit alignment* and incomplete-token events in cross-tokenizer on-policy KD. These are mostly demonstrated at hundreds of millions to billions of parameters, not the Tensor64 scale. citeturn21view9turn22search28turn22search16turn22search20turn22search31

**REPORTED:** There is also now an unusually relevant implementation: TRL's experimental **GOLD** trainer extends ULD by aligning equal decoded-text spans, directly comparing exact vocabulary matches where available, and falling back to ULD for unmatched portions; it inherits GKD's on/off-policy controls. fileciteturn14file0L1-L7  
**HYPOTHESIS:** With **95.3% of Tensor64's token strings exactly present in Qwen3.5's vocabulary**, GOLD's hybrid idea is worth stealing for the ALM trainer: direct comparison when a textual span and token identity genuinely line up, ALM only where boundaries diverge. Do not equate 95.3% vocabulary-string overlap with 95.3% sequence alignment; the decoded-span check is essential.

**REPORTED:** Sequence/data distillation remains complementary. WRAP demonstrated that an instruction model can rewrite web text into styles such as Wikipedia-like prose and QA and materially improve downstream efficiency; *Textbooks Are All You Need* established the synthetic-textbook precedent; Qwen3 subsequently scaled teacher-generated/refined data into the trillions of tokens. citeturn21view6turn21view7turn16view6  
**HYPOTHESIS:** Rewrite **targeted** slices—especially knowledge-dense material where L256 regressed—not all of G1. Autoregressive rewriting billions of tokens is a much more expensive way to ask a teacher for information than a batched forward pass.

**REPORTED:** MiniPLM is important because it asks the equal-compute question directly: at 200M student scale, several conventional KD methods were similar to or worse than plain pretraining under fixed FLOPs. Its **Difference Sampling** instead selects data the teacher likes and a smaller reference model finds difficult; it reports roughly 2.4× lower data demand. Its smallest reported student is 200M, so this is directionally relevant, not direct evidence for 10–80M. citeturn18view4turn21view12

**REPORTED:** On-policy GKD and MiniLLM are principally **post-training** tools. GKD trains on student-generated trajectories and uses generalized Jensen–Shannon divergence; MiniLLM uses reverse-KL-style on-policy optimization and spans students down to about 120M. citeturn21view4turn21view5  
**HYPOTHESIS:** They should not replace base-pretraining KD here. They become interesting after the tiny base model can generate coherent enough continuations for its own state distribution to be meaningful.

### Question two — scaling laws and the capacity gap

**REPORTED:** The best scaling-law study reviewed trained students from **143M to 12.6B** and found that teacher *quality* is better represented by teacher cross-entropy than raw parameter count. It explicitly models the capacity-gap transition: after some point, improving the teacher stops helping a finite student. Its compute model also accounts separately for student training, teacher inference and teacher pretraining. The study mostly avoided data repetition, so it does **not** directly settle Tensor64's replay-heavy regime. citeturn18view0

**REPORTED:** The cleanest ≤100M result I found is TAID's **70M Pythia student**, trained on 1B tokens against teachers from 410M through 6.9B. In Table 6, increasing the teacher to 6.9B—about **99× the student**—improves TAID's LAMBADA result from 20.82 to 22.01, while conventional skew-KL deteriorates from 18.65 to 18.20. The mechanism gradually moves an intermediate target from the student's distribution toward the teacher, explicitly addressing the capacity gap. citeturn18view2turn18view3

**ANALYTIC:** The project's nominal teacher ratios are therefore right in the danger zone:

| student | Qwen3.5 0.8B | 2B | 4B |
|---|---:|---:|---:|
| **ANALYTIC** 11.4M dense | 70× | 175× | **351×** |
| **ANALYTIC** 35.7M MoE total | 22× | 56× | 112× |
| **ANALYTIC** 78.5M Engram total | 10× | 25× | 51× |

**HYPOTHESIS:** A 4B teacher should **not** be presumed best for the 11.4M model. TAID says a ~100× teacher *can* help a 70M student when the objective bridges the gap; it simultaneously says a more conventional divergence can get worse. For the 11.4M base, 0.8B is the natural first teacher; 2B/4B become progressively more plausible as active student capacity rises.

**REPORTED:** Distilled Pretraining adds an important larger-scale caveat: 1B students distilled from an 8B teacher can match or beat standard pretraining that consumes considerably more data on several metrics, yet some in-context-learning/induction behaviors worsen. A 2026 study likewise finds that forward KD that helps during pretraining can hurt factual recall during mid-training, motivating teacher-entropy-dependent switching. citeturn16view3turn17view7turn17view8turn16view4  
**HYPOTHESIS:** Tensor64 should therefore measure **knowledge/cloze loss separately from aggregate NLL**, not accept a KD model merely because global validation loss falls.

**ANALYTIC:** Data repetition actually strengthens the *economics* of offline KD. Repeating a cached context does not produce fresh teacher information—the same teacher distribution is replayed—but it gives the student richer supervision than the single observed next token every time. Because G1 is only 4.3–4.6B unique tokens while current training already reaches 10B, the teacher-compute cost per student-training token falls as replay increases.

### Question three — teacher choices and local cost

**ANALYTIC:** A dense teacher forward is roughly \(2N\) FLOPs/token before attention and serving overhead. Assuming—not measuring—15–25 effective TFLOP/s on the local 4090/3090 for short, well-batched inference and adding 20–40% systems overhead gives this **planning estimate**, not a benchmark:

| teacher | 100M scored tokens | full unique G1 |
|---|---:|---:|
| **HYPOTHESIS** Qwen3.5-0.8B | **2.1–4.1 GPU-h** | ~91–190 GPU-h |
| **HYPOTHESIS** Qwen3.5-2B | **5.3–10.4 GPU-h** | ~226–477 GPU-h |
| **HYPOTHESIS** Qwen3.5-4B | **10.7–20.7 GPU-h** | ~456–950 GPU-h |

**HYPOTHESIS:** Calibrate these numbers by timing the existing teacher-bpb harness on 10M tokens before any full cache. Independent corpus shards can use the 4090 and 3090 concurrently, roughly halving wall-clock while leaving GPU-hours unchanged.

**HYPOTHESIS:** The options rank **(b) untouched teacher + cross-token KD first; (a) tokenizer-transferred teacher second; (c) selective rewritten/synthetic data third; (d) own teacher last**. The existing 95.3% lexical overlap makes (b) substantially less scary than a generic cross-token problem, while avoiding the upfront training needed to make (a) a good 8K-tokenizer teacher.

**REPORTED:** `tokenkit` already implements both ALM and FVT tokenizer transfer and includes an ALM-from-scratch PyTorch guide, so option (a) need not mean inventing tokenizer transfer. fileciteturn23file0L1-L6  
**HYPOTHESIS:** Promote (a) only if the cross-token arm wins and several architectures will consume the same cache. Require the transferred teacher's held-out bits/byte to remain within roughly **1%** of the untouched teacher before paying to score G1; that 1% is an engineering gate, not a published threshold.

**ANALYTIC:** The owner's inclination against training a native teacher from scratch is supported, not contradicted, by the evidence. An already-trained open teacher gives away its expensive pretraining cost; a newly trained private teacher adds that cost solely to create a supervisory signal for much smaller students. The scaling-law framework explicitly makes teacher-training cost a separate term. citeturn18view0  
**HYPOTHESIS:** Revisit a native teacher only after repeated experiments show tokenizer transfer itself is the bottleneck and there is enough future student work to amortize one teacher over many model generations.

### Question four — architecture-specific KD

**REPORTED:** There is finally direct 2026 precedent for distillation involving looped models. MELT adapts pretrained recurrent-depth models using chunk-wise training and **KD on all loops**; LT2 reports converting/distilling a pretrained looped transformer and retaining its quality with roughly 1B continued-training tokens. Neither establishes the best deep-supervision rule at 10–80M. citeturn22search5turn22search1

**HYPOTHESIS:** For Tensor64's 3-layer×4 loop, make **final-loop logits the primary loss**. Run one small ablation with auxiliary KD at intermediate loops rather than assuming deep supervision helps. If used, keep intermediate losses subordinate to the final loop; supervising every loop equally toward the teacher's final distribution could suppress the iterative refinement the architecture is meant to learn.

**ANALYTIC:** Ordinary output-logit KD is agnostic to whether the student is dense, MoE or backed by differentiable hashed n-gram tables. For the existing previous-token-routed MoE, the teacher can supervise the final mixture without possessing corresponding experts. For Engram, final-loss gradients already reach whichever table entries participate in the forward pass.  
**HYPOTHESIS:** Do **not** invent teacher-to-expert or teacher-to-hash-slot correspondence unless final-logit KD fails; there is no direct evidence here that such decomposition helps this architecture.

**REPORTED:** QAT is the architecture-specific case with unusually strong precedent. Gemma 3 runs roughly 5,000 QAT steps with its non-quantized model supplying targets; MobileLLM-Pro also reports 4-bit self-KD; 2026 QAD work independently advocates a frozen full-precision counterpart as teacher during low-precision training. citeturn17view0turn21view0turn22search19  
**HYPOTHESIS:** Tensor64's INT4 QAT should therefore use the **best full-precision Tensor64 checkpoint as teacher**, not drag the 0.8–4B external teacher into QAT. That removes tokenizer and capacity-gap issues exactly when the student is trying to recover quantization loss.

### Question five — code worth reusing

| project | status / license | maturity and Tensor64 fit |
|---|---|---|
| **REPORTED — TRL** | v1.16.0, 2026-10-15; Apache-2.0. GKD is experimental; 2026 GOLD adds cross-tokenizer ULD/hybrid matching. fileciteturn2file0L1-L2 fileciteturn11file0L1-L6 | **HYPOTHESIS:** mature ecosystem, medium fit. Borrow GKD/GOLD losses and span alignment rather than forcing the custom model through `SFTTrainer`. |
| **REPORTED — torchtune** | v0.6.1, 2025-04-07; BSD-3-Clause; single-device and distributed KD recipes exist at commit `bd2a0fc…`. fileciteturn5file0L1-L10 fileciteturn6file1L12-L31 fileciteturn7file0L1-L6 | **HYPOTHESIS:** highest fit for lifting clean PyTorch training/loss code into a custom model. |
| **REPORTED — DistillKit** | no tagged release found; inspected commit `59573b8…`, 2026-05-12; Apache-2.0. Supports online/offline KD and specialized compressed logit storage. fileciteturn19file0L1-L6 fileciteturn20file0L1-L6 | **HYPOTHESIS:** best reusable component for the **offline-cache format**, medium fit for the complete trainer because it is Transformers/TRL-oriented. |
| **REPORTED — tokenkit** | latest inspected commit `bcacdef…`, 2025-07-06; Apache-2.0; ALM, ULD, DSKD, MinED, FVT, plus a PyTorch ALM guide. fileciteturn23file0L1-L6 fileciteturn24file0L1-L6 | **HYPOTHESIS:** reference implementation for the Stage-0 work; main framework is JAX, so port algorithms rather than architecture. |
| **REPORTED — MiniPLM** | latest inspected commit `ac2302f9…`, 2024-11-23; MIT. fileciteturn27file0L1-L6 | **HYPOTHESIS:** useful research code for Difference Sampling; less attractive as a trainer foundation because it is comparatively stale. |
| **REPORTED — KDFlow** | v0.2.3, 2026-10-15; MIT; current release adds resume, multi-teacher loss logging and distributed improvements. fileciteturn9file0L1-L10 fileciteturn10file0L1-L6 | **HYPOTHESIS:** actively developed and valuable as a 2026 reference, but heavier distributed infrastructure than a two-GPU, tiny-custom-model project needs. |

## Ranked recommendations

| rank | method and data | compute / open code | control and acceptance test |
|---|---|---|---|
| **HYPOTHESIS — 1** | **Run a 100M-token teacher-size×loss pilot now:** untouched Qwen3.5 0.8B first, then 2B and 4B only if warranted. Use the same 100M G1 sample; compare hard CE, current ALM, and **hybrid exact-span-match + ALM fallback**. Start \(T=1\), KD weights 0.75 and 0.9. | Teacher overhead: ~2–4 / 5–10 / 11–21 GPU-h per 100M for 0.8/2/4B under the planning assumptions above. Reuse `tokenkit`; borrow TRL GOLD matching. Student GPU-hours should be taken from current measured Tensor64 throughput rather than fabricated from parameter count. | **Control:** identical student initialization/data/order/LR/tokens, CE-only. **Accept:** paired 95% bootstrap CI favors KD on held-out bpb/NLL **and** answer-span NLL; factual subset must not regress; BLiMP is a non-inferiority guard. MC600 is not a gate. |
| **HYPOTHESIS — 2** | **If #1 wins, build one reusable offline cache.** First evaluate moving 0.8B onto the 8K tokenizer with FVT+ALM; if teacher bpb survives, score each unique G1 context once. Start top-64/top-100; separately test sampled logits versus deterministic top-\(k\). | `tokenkit` for transfer, DistillKit compression, torchtune loss plumbing. Raw G1 top-64 ≈1.1–1.2TB; top-100 ≈1.7–1.85TB. Teacher scoring ≈91–190 GPU-h for 0.8B over all G1 before measured calibration. | **Control:** winning untouched-teacher cross-token arm. **Accept:** transferred teacher ≤~1% bpb degradation and downstream student statistically no worse; cache must amortize over ≥2 student runs/replays. |
| **HYPOTHESIS — 3** | **Use the teacher to improve data, but surgically.** Apply MiniPLM-style disagreement selection to G2 and create a small knowledge-focused rewrite/textbook supplement, rather than replacing G1. | MiniPLM code; local Qwen teacher. Score selection candidates in large batches. Begin with 100M candidates; cap synthetic generation only after a measured 1M-output-token throughput calibration. | **Control:** equal-token random G2 sample and original-text sample. **Accept:** answer-span/factual NLL improves with paired CI while general bpb and BLiMP do not regress. |
| **HYPOTHESIS — 4** | **Self-distill QAT and test loop supervision separately.** Freeze the best FP student for INT4 KD. For looped models compare final-loop-only KD with one all/intermediate-loop auxiliary arm. MoE and Engram receive the same final-output objective. | Existing QAT plus simple KL/JSD loss; torchtune is the closest reusable PyTorch reference. External large teacher unnecessary. Cost should be approximately one extra frozen-student forward during QAT. | **Control:** current CE-only QAT. **Accept:** materially closes FP→INT4 bpb/cloze loss without changing the verified physical-N64 1.0–1.5 tok/s envelope. |

**ANALYTIC:** The evaluation side should be upgraded by **expanding**, not replacing, the instrument already built. At accuracy \(p\approx0.30\), 600 independent Bernoulli items have a standard error of about **1.87 percentage points** and a rough 95% sampling width of ±3.7 points; a one-point effect needs on the order of 8,000 independent items under the simplest unpaired approximation. Pairing helps, but MC600 is plainly underpowered for sub-point deltas.

**HYPOTHESIS:** Make the KD gate a three-part suite: large held-out document bpb/NLL as the high-power primary metric; expand the answer-span cloze bank from 648 toward **8K+ stratified items**, scoring continuous answer-span log-likelihood/margin as well as accuracy; retain all 67K BLiMP pairs as the grammar guardrail. Use the already-built per-item dumps and paired bootstrap. This is substantially more informative than another small multiple-choice leaderboard.

## What not to build or try

**HYPOTHESIS:** **Do not train a fresh native 8K-tokenizer teacher now.** Existing open teachers plus ALM/FVT already cover both relevant routes; paying teacher-pretraining compute only makes sense if many future students amortize it and transferred teachers demonstrably fail. The scaling-law accounting reinforces the importance of charging teacher creation separately. citeturn18view0

**HYPOTHESIS:** **Do not store dense logits, and do not default to raw top-256.** Dense G1 is ~70–75TB; raw top-256 consumes essentially all or more than the stated 4.4TB free disk before operational overhead. Top-64/100 plus an ablation of importance sampling/compression is the sane starting point. Recent work also warns that deterministic top-\(k\) is not statistically equivalent to full KD. citeturn21view8

**HYPOTHESIS:** **Do not rewrite the whole corpus through a teacher.** Synthetic/rephrased text is well supported as a data-quality tool, but it destroys the principal economic advantage Tensor64 gets from cheap batched teacher scoring and reusable G1. Use it on factual weak spots or teacher-selected slices. citeturn21view6turn21view7turn16view6

**HYPOTHESIS:** **Do not make 4B the default teacher for the 11.4M student, and do not invent architecture-specific teacher internals yet.** The 351× ratio is far beyond the direct 70M/99× TAID evidence, and TAID shows the divergence can determine whether a larger teacher helps or hurts. Final-logit KD is the proper baseline before expert-, loop-, or n-gram-specific supervision. citeturn18view2turn18view3

## What changed in 2025–2026

**REPORTED:** **The capacity gap became quantitatively tractable.** Scaling-law work now separates teacher quality, student capacity, student training data and teacher cost rather than assuming “bigger teacher = better.” TAID provides unusually relevant 70M evidence showing that an objective designed around the gap can benefit from a roughly 100× teacher while conventional skew-KL does not. citeturn18view0turn18view2

**REPORTED:** **Cross-tokenizer KD moved from a research annoyance toward usable infrastructure.** ALM appeared in 2025; X-Token and byte-level methods appeared in 2026; cross-family on-policy distillation and very recent credit/event-alignment work address the harder student-generated-trajectory setting; TRL GOLD now exposes a hybrid ULD/exact-match implementation. citeturn21view1turn22search28turn22search16turn22search4turn22search20turn22search31 fileciteturn14file0L1-L7

**REPORTED:** **Offline logit KD became a real production design rather than a theoretical storage disaster.** Gemma 3 samples 256 logits/token; Apertus caches top-256 at very large scale; sparse-logit research attacks top-\(k\) bias; DistillKit now ships purpose-built compressed-logit machinery. citeturn17view0turn17view3turn21view8 fileciteturn19file0L1-L6

**REPORTED:** **KD expanded into recurrent-depth and quantization workflows.** 2026 looped-model work uses all-loop or model-conversion distillation, while Gemma 3, MobileLLM-Pro and independent QAD work all support full-precision→quantized self-distillation. citeturn22search5turn22search1turn17view0turn21view0turn22search19

## Open questions

**HYPOTHESIS:** The highest-value unresolved question is whether the 11.4M model is **capacity-gap-limited at 0.8B already**. A 100M-token 0.8B/2B/4B sweep settles that cheaply relative to full G1 scoring and should precede infrastructure decisions.

**HYPOTHESIS:** The second is whether Tensor64's 95.3% vocabulary-string overlap converts into enough **actual span-level alignment** that hybrid exact-match+ALM clearly beats plain ALM. Record the fraction of loss-bearing positions handled by exact matching, not merely the vocabulary overlap.

**HYPOTHESIS:** The third is whether teacher knowledge goes preferentially into the dense core or Engram. Run matched dense and Engram students under the same teacher and measure **teacher-gap closure**, e.g. \((L_{\rm CE}-L_{\rm KD})/(L_{\rm CE}-L_{\rm teacher})\) using the existing bits/byte harness where cross-tokenizer scores are comparable. This will say more than raw parameter count about which architecture can absorb a teacher.

**HYPOTHESIS:** The fourth is whether logit compression itself matters at this very small student scale. Compare full distributions on a small tractable subset against top-32/64/100, importance-sampled logits and DistillKit compression. A tiny student may not be able to exploit the tail anyway—which would make cheap top-64 particularly attractive—or the teacher's tail may be exactly where useful similarity information lives.

**HYPOTHESIS:** Finally, the literature does not answer the project's unusual combination of **≤80M capacity + heavy data replay + 8K vocabulary + recurrent depth + external memory**. That is the reason to keep the first experiment factorial and small rather than copying a 1B-model recipe wholesale.

## Source table

| primary source | version/date and locator read | URL / access |
|---|---|---|
| **REPORTED — Distillation Scaling Laws** | 2025 revision; §4.1, Eq. 8; §5, Eq. 9; teacher/student/data/compute scaling | Primary arXiv HTML citeturn18view0 |
| **REPORTED — Law of the Capacity Gap** | 2025 revision; capacity-gap model and optimal-teacher analysis, Eq. 5 | Primary arXiv HTML citeturn18view1 |
| **REPORTED — TAID** | arXiv:2501.16937; §6.3, **Table 6**, 70M student teacher-size ablation | https://arxiv.org/abs/2501.16937 citeturn18view2turn18view3 |
| **REPORTED — MiniPLM** | 2024/25; method and fixed-FLOP comparisons, §3 | Primary arXiv HTML citeturn18view4turn21view12 |
| **REPORTED — Distilled Pretraining** | arXiv:2509.01649; student/teacher setup and 125B-token experiments | https://arxiv.org/abs/2509.01649 citeturn16view3turn17view8 |
| **REPORTED — mid-training KD study** | 2026; Fig. 1 / pretraining-vs-midtraining factual-recall analysis | Primary arXiv HTML citeturn16view4 |
| **REPORTED — ULD** | arXiv:2402.12030 v3, 2025; §3 cross-tokenizer objective | https://arxiv.org/abs/2402.12030 citeturn16view5 |
| **REPORTED — DSKD** | arXiv:2406.17328; dual-space method section | https://arxiv.org/abs/2406.17328 citeturn21view2 |
| **REPORTED — ALM** | arXiv:2503.20083, 2025; approximate-likelihood matching method | https://arxiv.org/abs/2503.20083 citeturn21view1 |
| **REPORTED — X-Token** | arXiv:2605.21699, 2026; projection-guided cross-tokenizer method/experiments | https://arxiv.org/abs/2605.21699 citeturn22search28 |
| **REPORTED — Byte-Level Distillation** | arXiv:2604.07466, 2026; byte-interface method | https://arxiv.org/abs/2604.07466 citeturn22search16 |
| **REPORTED — CDM** | 2025; contextual dynamic mapping and Qwen2-0.5B experiments | Primary arXiv HTML citeturn21view9 |
| **REPORTED — GKD** | on-policy KD; generalized JSD / self-generated trajectories | Primary paper citeturn21view4 |
| **REPORTED — MiniLLM** | reverse-KL/on-policy method; 120M–13B experiments | Primary paper citeturn21view5 |
| **REPORTED — WRAP** | rephrased-web pretraining experiments | Primary paper citeturn21view6 |
| **REPORTED — Textbooks Are All You Need** | arXiv:2306.11644; synthetic textbook/code-data recipe | https://arxiv.org/abs/2306.11644 citeturn21view7 |
| **REPORTED — Gemma 2 report** | KD section; small-model teacher-distribution training | Primary report citeturn16view7 |
| **REPORTED — Gemma 3 report** | KD sampled-logit and QAT sections | Primary report citeturn16view8turn17view0 |
| **REPORTED — Llama 3.2 release/report** | 1B/3B pruning + 8B/70B teacher-logit description | Official source citeturn16view9 |
| **REPORTED — Qwen3 report** | pretraining-data construction / synthetic-data sections | Primary report citeturn16view6 |
| **REPORTED — MobileLLM-Pro report** | pretraining KD and 4-bit self-KD sections | Primary report citeturn21view0 |
| **REPORTED — Apertus family expansion** | 2026; offline top-256 cache and 90/10 KD/CE recipe | Primary report citeturn16view1turn17view3 |
| **REPORTED — Sparse Logit Sampling** | 2025; §3 estimator/bias analysis and experiments | Primary paper citeturn21view8 |
| **REPORTED — MELT** | arXiv:2605.07721; all-loop KD adaptation | https://arxiv.org/abs/2605.07721 citeturn22search5 |
| **REPORTED — LT2** | arXiv:2605.20670; looped-model distillation experiment | https://arxiv.org/abs/2605.20670 citeturn22search1 |
| **REPORTED — Quantization-Aware Distillation** | arXiv:2601.20088 v2; full-precision-teacher QAD | https://arxiv.org/abs/2601.20088 citeturn22search19 |
| **REPORTED — TRL** | v1.16.0, 2026-10-15; Apache-2.0; GKD/GOLD implementation | https://github.com/huggingface/trl fileciteturn2file0L1-L2 |
| **REPORTED — torchtune** | v0.6.1, 2025-04-07; BSD-3; KD recipes at `bd2a0fc…` | https://github.com/meta-pytorch/torchtune fileciteturn5file0L1-L10 |
| **REPORTED — DistillKit** | commit `59573b8…`, 2026-05-12; Apache-2.0; README compression design | https://github.com/arcee-ai/DistillKit fileciteturn19file0L1-L6 |
| **REPORTED — tokenkit** | commit `bcacdef…`, 2025-07-06; Apache-2.0; README ALM/FVT and PyTorch guide | https://github.com/bminixhofer/tokenkit fileciteturn23file0L1-L6 |
| **REPORTED — MiniPLM code** | commit `ac2302f9…`, 2024-11-23; MIT | https://github.com/thu-coai/MiniPLM fileciteturn27file0L1-L6 |
| **REPORTED — KDFlow** | v0.2.3, 2026-10-15; MIT | https://github.com/songmzhang/KDFlow fileciteturn9file0L1-L10 |

## Search log

**REPORTED:** After deduplication, this review explicitly opened **at least 26 distinct primary paper/model-report sources** in full-text HTML or equivalent primary-source form and separately inspected **six official code repositories**, for **32+ primary artifacts**. The cited set above contains 30+ primary artifacts. Search-result totals themselves are not a reliable unique-source count because the engine returns revisions, HTML/PDF duplicates and repeated results across queries.

**REPORTED:** Query families run included: `language model distillation scaling laws capacity gap`; `knowledge distillation <=100M 70M student`; `TAID 70M teacher size`; `MiniPLM equal FLOPs`; `Gemma 2 knowledge distillation logits`; `Gemma 3 256 logits knowledge distillation QAT`; `Llama 3.2 knowledge distillation 8B 70B`; `Qwen3 technical report distillation synthetic textbooks`; `Qwen3.5 technical report distillation`; `SmolLM knowledge distillation pretraining`; `MobileLLM Pro knowledge distillation`; `offline top-k logit distillation`; `sparse logit sampling knowledge distillation`; `Apertus knowledge distillation top-256`; `ULD cross tokenizer`; `DSKD cross tokenizer`; `ALM approximate likelihood matching`; `cross-tokenizer distillation 2025 2026`; `X-Token`; `byte-level distillation`; `cross-tokenizer on-policy distillation`; `WRAP rephrasing web`; `synthetic textbooks language model`; `GKD on-policy distillation`; `MiniLLM reverse KL`; `recurrent depth looped transformer knowledge distillation`; `MoE language model distillation`; `INT4 QAT self-distillation`; and repository/version/license searches for TRL, torchtune, DistillKit, KDFlow, tokenkit and MiniPLM.

**ANALYTIC:** The main evidentiary gap is not lack of modern KD work; it is **scale mismatch**. Flagship open-model reports mostly start around 0.5–2B parameters, scaling-law fits begin at roughly 143M, and many 2026 cross-token/on-policy methods are validated at ≥0.5–1B. TAID's controlled 70M experiment is therefore disproportionately important for Tensor64—and also the clearest warning that **objective choice and teacher capacity must be co-tuned rather than assuming the largest teacher wins**. citeturn18view0turn18view2turn18view3