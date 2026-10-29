# SCO-141 — Training a tiny cartridge-streamed MoE + Engram + looped student

**2026-10-29 · ANALYTIC · UNCLEAN · Research only · Submitted for review**

**Recommendation (HYPOTHESIS):** first establish a valid teacher-to-student target interface, then test a top-1 MoE with a fixed two-loop core, gated bigram/trigram memory, and late quantization-aware adaptation. Prefer output distillation initially. Add teacher-router supervision, four loops, per-loop adapters, or a learned early router only when controlled ablations justify their quality and streaming costs.

This is a non-exhaustive primary-source review, not a Tensor64 training result. No Tensor64 repository, draft JSON, checkpoint, dataset, or lockbox was read. No model download, GPU job, teacher scoring, paid service, or console operation was performed. Architecture and N64 specifications below are assignment-supplied assumptions. The proposed experiments remain within the owner's training authorization but require fresh resource admission before execution; initiate nothing at or after **2026-10-29 18:00Z**.

**UNCLEAN residual list:** corpus provenance/deduplication/contamination are unaudited; the actual teacher checkpoint and quantization lineage are unpinned; tokenizer/position alignment and target-cache contents are unverified; expert count/width, memory-table dimensions, KV layout and runtime quantizers are uninspected; GPU timings and PI overlap are unmeasured; source claims have not been independently reproduced. Never train on or score the lockbox role. Use separate permitted development data for every proposed selection, calibration and comparison.

## Evidence labels and interpretation

- **REPORTED:** a result or method verified in the linked primary paper/model card/documentation. It is an author report, not our reproduction.
- **ANALYTIC:** a derivation or resource calculation with stated assumptions.
- **HYPOTHESIS:** a proposed Tensor64 transfer, hyperparameter or success threshold, with no demonstrated Tensor64 effect.
- This report's result class is **ANALYTIC**. Future artifacts must distinguish **HOST** implementation measurements, **SIM** calibrated timing models, **EMU** emulator runs and **PHYS** console measurements. A literature GPU result is identified as REPORTED / external HOST; none establishes N64 throughput.
- Percentage-point changes, relative changes, retained fractions of an improvement, and speedups are different quantities. Papers differ in initialization, data, tokens, tokenizer, training compute, active parameters and evaluation; their headline scores cannot be ranked as one common benchmark.

## 1. Lineage and feasibility facts that change the training plan

The 64-expert/top-4 description matches **LiquidAI/LFM2.5-24B-A2B**, whose official card lists 24.0B total, 2.45B active parameters, 40 layers and a 128,000-token vocabulary; it distinguishes the post-trained checkpoint from **LFM2.5-24B-A2B-Base**. “LFM2.5” alone is not an adequate artifact identifier. This verifies a matching public model, not which checkpoint Tensor64 actually uses. [Liquid AI official model card, 2026](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B)

The named student draft, experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json, is **unread**. Treat 16K vocabulary, width approximately 512, five shared layer groups repeated twice, about 90M total parameters, rank-128 head and context 256 as the brief's design, not a verified implementation.

**ANALYTIC: token IDs and positions are not interchangeable across tokenizers.** A teacher token can cover several student tokens, and teacher/student prefixes at the same index can represent different text. Renaming IDs, projecting only vocabulary size, or taking KL over two unrelated top-k lists is invalid. If an existing cache already provides distributions over the student's exact events and prefixes, document that transformation. Otherwise use teacher text retokenized by the student for sequence KD, or validate a cross-tokenizer method before producing 100–200M soft-target positions.

For any later run, record: teacher repository and immutable revision; base/post-trained variant; weight/conversion SHA-256 and quantization recipe; tokenizer and chat-template hashes; student tokenizer/config hash; corpus manifest and role; byte/character boundary mapping; scoring context and masks; temperature and normalization; target precision/top-k/tail definition; software revision and generation seed. Targets from a quantized teacher are targets from that quantized artifact. A newly learned projection invalidates caches generated with an older projection. Score unwarped model logits before generation-time top-k filtering or repetition penalties, unless a warped teacher distribution is explicitly intended. Generation temperature and KD temperature are separate settings.

**ANALYTIC hardware arithmetic, not a fit verdict** (16K interpreted here as 16,384):

| Quantity | Calculation | Consequence |
|---|---|---|
| All 90M weights at 4 or 6 bits | 45.0 or 67.5 MB, excluding scales/alignment | Fits the stated cartridge capacity, not 8 MiB RDRAM. |
| Input embeddings at width 512, INT4 | 16,384 × 512 / 2 = 4 MiB | Keeping this whole matrix resident consumes half of RAM; single-token input rows can instead be streamed/cached. |
| Factorized output head | 128 × (512 + 16,384) = 2,162,688 weights; 1.03125 MiB at INT4 | Its full vocabulary projection still costs roughly 2.16M MACs per emitted token. Rank reduction does not remove that work. |
| Illustrative ordinary MHA KV cache | 2 × 10 virtual layers × 256 positions × 512 KV width × 2 bytes = 5 MiB | Four loops would make this 10 MiB. GQA, narrower KV, quantization or explicitly trained cache sharing changes it; shared weights alone do not share KV state. |
| 4 KiB RSP DMEM | Less than one ordinary expert matrix by orders of magnitude | Training must target a tiled kernel, with transfer buffers and scratch space included in the RAM ledger. |

A dense model used solely as a training initializer is compatible with excluding fully resident dense **deployment candidates**. There is no recommendation to replace the cartridge-streamed candidate with a resident dense model.

## 2. MoE — five best-supported technique families

### M1. Cheap top-1 routing with measured balance and restrained stabilization

**REPORTED:** Switch uses one expert per token. In its fine-tuning study, expert-internal dropout 0.4 with non-expert dropout 0.1 gives GLUE 85.2 versus 84.7 with uniform 0.1; this is after 34B-token pretraining, not evidence for dropping entire experts during tiny-student pretraining. [S1: Switch Transformers](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf)

**REPORTED:** ST-MoE's 32-expert, T5-XL-compute stability study reports 3/3 stable runs with router z-loss versus 4/6 baseline, and negative log perplexity −1.741 versus −1.755. Its selected z coefficient is 0.001. Small models were rarely unstable in that study. [S2: ST-MoE](https://arxiv.org/html/2202.08906)

**HYPOTHESIS for 90M:** use token-choice top-1, a differentiable selected gate weight during training, and deterministic tie-breaking. Do not renormalize a lone selected probability to one and assume the main loss still trains the discrete router. Start with a weak load penalty and compare z-loss off versus 1e−3 only if logits/stability warrant it. Top-2 is a quality control, not the default: for equal-width experts it approximately doubles routed FFN work and cold expert bytes.

Use dropless dispatch if practical. If capacity padding is necessary, define C = ceil(CF × batch_positions × k / experts), initially CF 1.25–2, and measure the actual overflow. The desired dropped-token rate is zero; report any residual rather than silently removing hard examples. Capacity factor is a training dispatch budget, not an inference cache size. Keep validation/autoregressive routing independent of other sequences and future tokens.

### M2. Separate load control from the task gradient

**REPORTED:** auxiliary-loss-free balancing uses expert-selection biases updated from recent loads. At 1B/100B tokens, validation perplexity improves 9.56→9.50 and global MaxVio 0.72→0.04; at 3B/200B, 7.97→7.92 and 0.52→0.04. Its tested bias-update rate 0.001 beats the overly slow/fast alternatives. [S3: Auxiliary-Loss-Free Load Balancing](https://arxiv.org/html/2408.15664)

**HYPOTHESIS:** compare it against the simple auxiliary-loss baseline before combining both. Update bias from completed training batches/accumulation windows, then freeze it for evaluation and export. With tiny batches, smooth load estimates; do not force each short sequence to use every expert. Bias affects selection, while the unbiased affinity can supply the mixture weight. Batch statistics must not change a token's deployed route.

Measure per-loop/per-layer counts, dead experts, load coefficient of variation, router entropy, top-1/top-2 margin and domain-conditioned routes. Balanced counts are not proof of useful specialization; include expert substitution/ablation at matched compute and per-domain held-out loss.

### M3. Upcycle a compatible student scaffold, not arbitrary teacher slices

**REPORTED:** Sparse Upcycling initializes experts from dense FFNs. In the T5-Base table, approximately matched extra compute gives SuperGLUE 79.23 for upcycling versus 77.05 for continued dense training and 74.45 for the listed scratch MoE; extra compute is about 60% of the original dense pretraining budget. This reuses substantial pretrained knowledge. [S4: Sparse Upcycling](https://arxiv.org/html/2212.05055)

**HYPOTHESIS:** if a compatible student checkpoint exists, copy its FFN into initially identical experts, preserve the initial output scale, and let routed examples differentiate them. Track whether symmetry actually breaks. Small router differences or tiny expert perturbations are ablations, not requirements established by this paper. If no checkpoint exists, compare brief local dense warmup with direct sparse training under the same total position/compute budget.

A width-2048 teacher FFN does not become a good width-512 expert simply by slicing channels. For neuron partitions, the dense output equals a sum over partitions only when all required partitions run; top-1 destroys that equality. Fit projected block outputs or distill behavior if testing a split. Preserve teacher/student topology differences in the lineage.

### M4. Output KD first; mapped router KD and broader teacher-expert coverage second

**REPORTED:** B-Distill studies constructed four-expert MoEs based on dense Llama/Qwen models, not LFM's 64-expert architecture. Average ROUGE-L rises 21.71→23.76 over KD for Llama3.1-8B-MoE→Llama3.2-1B-MoE; Qwen3-4B-MoE→0.6B-MoE gives 11.21→16.37. The method combines Monte Carlo exploration and entropy-aware router distillation, so these are joint effects. [S5: Balanced Knowledge Distillation](https://ojs.aaai.org/index.php/AAAI/article/download/39543/43504)

**REPORTED:** Every Expert Matters reports GKD 25.07, knowledge augmentation 25.71 and student-aware router 25.91 average ROUGE-L for Llama-MoE-3.5B(4/16)→Sheared-Llama-1.3B, across five seeds. Its augmentation repeatedly evaluates N−1 experts; SAR activates all experts and updates the **teacher's** router. It is not simply student-router imitation. [S6: Every Expert Matters](https://arxiv.org/html/2502.12947)

**ANALYTIC/HYPOTHESIS:** independently learned expert IDs have no semantic correspondence. Use output KD as baseline; router KD requires an explicit teacher-layer→student-loop mapping and expert grouping/transport fitted on training data. With an assignment matrix A whose teacher columns sum to one, a candidate target is q_student_expert = A q_teacher_expert. Validate whether it improves output quality, not just routing agreement. Do not copy 64 routing labels into an unrelated smaller expert set. In a looped core, tie the shared router or provide a tiny loop-conditioned bias consistently.

Defer all-expert teacher variants on one 24 GB GPU: activating 64 rather than four experts multiplies the expert portion of work by up to 16, before repeated passes. It does not multiply every component of end-to-end cost by 16, nor guarantee additional useful supervision.

### M5. Train or predict routes early, while keeping semantics deterministic

**REPORTED:** Pre-gated MoE moves routing earlier to overlap transfers. On A100-80GB/PCIe4, Switch-Base configurations achieve average 1.5× end-to-end throughput over on-demand offload; Switch-Large-128 gives 42 tokens/s and 1.6×. Fine-tuning uses about 134M positions. These are 0.7B–26.4B models and CPU→GPU transfers. [S7: Pre-gated MoE](https://www.microsoft.com/en-us/research/uploads/prod/2024/05/isca24_pregated_moe_camera_ready.pdf)

**HYPOTHESIS:** compare (a) the exact late router plus a speculative next-layer prefetch predictor, and (b) a genuinely early router whose selected expert is the model's actual expert and which is trained under that constraint. In (a), a wrong prediction must stall/fetch the correct expert; it cannot silently change the output. In (b), any quality loss is an architecture change. A token/ngram-hash route is a useful fully static control but has no verified Tensor64 quality benefit.

A fresh preprint reports deterministic logical-cache routing at 2.2–2.3× exact-LRU speed on OLMoE/RTX4090, while distillation-trained gates did not help. Treat that as lower-maturity evidence and a warning against assuming predictor training always helps. [S8: Prefetch-Steered Routing, 2026](https://arxiv.org/html/2610.34721v1)

The next emitted token is unknown until sampling; prefetch its token-dependent state only after it is known. Within a known token, earlier-layer computation can provide a legal lookahead window. Loop IDs, frozen biases, hash seeds, cache policy and tie-breaking must be deterministic. Transfer completion timing must not determine which expert runs.

## 3. Engram / hashed n-gram memory — five technique families

### E1. Multi-head short n-grams, early insertion and a context gate

**REPORTED:** Engram uses deterministic multi-head hashes and hidden-state-dependent gating. Its 26.7B-total/3.8B-active comparison at 262B training tokens reports MMLU +3.4 and BBH +5.0 points versus an iso-parameter/iso-FLOPs MoE. Its smaller ablations favor early insertion and 2/3-grams; removing context gating hurts validation loss. The embedding recipe uses Adam, 5× base LR and zero table weight decay. [S9: Conditional Memory via Scalable Lookup](https://arxiv.org/html/2601.07372v1)

**HYPOTHESIS:** begin with independent bigram/trigram heads and one early injection site. Keep hash addressing independent of hidden state so rows can be prefetched, then apply a cheap scalar/vector gate once the hidden state exists. A gate can suppress a misleading row but cannot reconstruct all information lost in collisions. Do not assume the large-paper memory/MoE allocation is optimal at 90M and 100–200M positions.

For code, retain raw byte/token identity initially. Case folding or whitespace canonicalization can merge semantically different identifiers or indentation. Any normalized-memory branch should preserve an unnormalized path and be separately evaluated.

### E2. Frequency-aware optimization, with a reliable Adam baseline

**REPORTED implementation support:** PyTorch SparseAdam masks updates for dense parameters with sparse-layout gradients; it is not ordinary dense Adam applied faster. FBGEMM exposes row-wise Adagrad for embedding training. Neither documentation demonstrates a quality advantage for Engram KD. [S10: SparseAdam](https://docs.pytorch.org/docs/main/generated/torch.optim.SparseAdam.html), [S11: FBGEMM TBE training](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html). AdaGrad's foundational result addresses adaptive feature-wise learning, not superiority on this student. [S12: Adaptive Subgradient Methods, JMLR 2011](https://jmlr.org/beta/papers/v12/duchi11a.html)

**ANALYTIC:** for R rows of width d, an FP32 row-wise accumulator needs 4R bytes versus 8Rd for two full FP32 Adam moments. SparseAdam still has dense parameter/moment storage in the usual implementation; sparse gradients alone do not imply sparse optimizer-state memory.

**HYPOTHESIS:** compare table Adam at 1× and 5× backbone LR, zero weight decay, against row-wise Adagrad at a separately tuned LR. Include rare-row and frequent-row loss, update norms and clipping; a high multiplier can amplify noisy rare rows. Coalesce duplicate row gradients before an update. Keep backbone AdamW separate. No verified effect size exists for row-wise Adagrad versus SparseAdam on this particular architecture.

### E3. Conservative initialization; corpus/SVD and teacher-residual fitting as explicit experiments

**REPORTED adjacent evidence:** Hash Embeddings shows multi-hash parameter sharing on vocabularies of millions of tokens, with performance comparable to conventional embeddings on its text-classification tasks. It does not establish SVD-of-next-token-counts initialization for Engram or quantify absorbed KD. [S13: Hash Embeddings for Efficient Word Representations, NeurIPS 2017](https://arxiv.org/abs/1709.03933)

**HYPOTHESIS:** use small random rows and a small nonzero residual gate as the reference. Alternatively zero the rows with a nonzero projection; do not zero every multiplicative path and inadvertently block gradients.

For a count-based arm, build smoothed ngram→next-student-token statistics using **training-role text only**. Factorize a frequency-weighted, centered log-conditional matrix rather than blindly taking SVD of raw counts dominated by frequent tokens. Map the factors through a learned projection; it is not an automatic match to the core's hidden basis. Aggregate colliding entries by their training frequencies or fit the rows by regression; pin all hash seeds. This is an initialization hypothesis with **no verified effect size**.

For a KD arm, freeze a warmed backbone briefly and fit tables/projections to the teacher's residual predictive error, then unfreeze jointly. A detached temporary rank-128 table head can measure how much local information is representable without deploying another full-vocabulary head.

**ANALYTIC limit:** a context-independent table distribution minimizing expected forward KL at ngram g is E[p_teacher(.|full_context) | g]. It cannot distinguish histories with the same g. Rank limits, collisions and quantization add constraints; a hidden-state gate adds context through the core. Measure held-out teacher KL with core-only, table-only diagnostic and joint models, retraining matched controls where needed. A ratio (KL_core − KL_joint)/KL_core measures reduced discrepancy, not “percent of teacher knowledge.” It may be negative and is not an additive attribution across modules.

### E4. SCONE-style training-time generator, then precompute

**REPORTED:** SCONE learns contextualized frequent-ngram embeddings with a separate training model, then precomputes them. With a 419M main model, a 170M generator lowers WikiText-103 perplexity 26.1→23.4; that experiment uses 100M cached ngrams. Its larger headline compares different token budgets (SCONE 500B, baseline 1T), so do not call that a matched-data result. [S14: Scaling Embedding Layers in Language Models, NeurIPS 2025](https://arxiv.org/html/2502.01637v2)

**HYPOTHESIS:** distill a compact training-time generator on bounded ngram inputs, precompute only selected frequent keys, then quantize/export. Fix the generator and key set before final table fine-tuning. A generator that sees full document context cannot be represented exactly by one static row per ngram.

This approach has a severe coverage-versus-storage constraint: 100M vectors of width 128 at INT4 alone require 6.4 GB, above the cartridge budget. Choose a much smaller table or hashed fallback. Unknown ngrams need a defined fallback. Include precomputation time, dictionary/hash metadata and PI reads in the cost; “fixed inference FLOPs” does not mean zero transfer latency.

### E5. Quantize retrieved rows during adaptation; validate the actual export format

**REPORTED, recent preprint:** Low-Bit N-Gram Embeddings studies 26M–322M backbones **excluding tables**, with an 8K vocabulary and about 500M–1B training positions. Four-bit tables retain over 99% of the validation-loss improvement and save about 75% of table memory. On the 31M backbone, four-bit post-compression fine-tuning retains 99.5%; two-bit retains 92.0%. It keeps BF16 master rows and uses straight-through gradients through retrieved-row quantization. [S15: Low-Bit N-Gram Embeddings, arXiv:2610.31646v1, 2026](https://arxiv.org/html/2610.31646v1)

**HYPOTHESIS:** maintain floating master rows; fake-quantize only gathered rows using the exact intended INT8/INT4 scale, clipping, rounding and packing semantics. Start from INT8, then compare INT4 PTQ with a short INT4 QAT phase. Keep frequently accessed or sensitive heads at INT8 when the latency/size tradeoff wins. Freeze export scales/codebooks for final validation.

The paper's codebook-index quantization is not necessarily the runtime's uniform signed INT4. Its result is about table benefit, not 99% of total model accuracy. Straight-through updates must preserve sparse gradients where the optimizer requires them. Log saturation by row frequency; cold rows may never adapt during a short QAT phase.

## 4. Looped/recurrent core — four technique families

### R1. Fixed shallow recurrence as baseline; make depth increases earn their cost

**REPORTED:** Universal Transformers shares transformations across refinement steps and reports +0.9 BLEU on WMT14 En–De. This is translation evidence, not a 90M causal-LM result. [S16: Universal Transformers, ICLR 2019 / arXiv:1807.03819](https://arxiv.org/abs/1807.03819)

**REPORTED:** Ouro's main models are 1.4B/2.6B trained on 7.7T tokens. In its 20B-token small-model study, the unshared model's average benchmark advantage over a 170M looped model is 2.1 points at two steps and 3.9 at four; the comparison is not equal unique-parameter capacity. These results caution against equating recurrence with additional stored knowledge. [S17: Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/html/2510.25741v1)

**HYPOTHESIS:** train fixed two loops at context 256 first. Keep separate state/KV semantics per virtual attention layer unless a different architecture is explicitly trained and validated. Compare four loops at both equal positions and equal training FLOPs/time. A 1→2→4 depth curriculum is plausible but not verified here; changing depth also changes router loads, activation statistics and quantization error. Any curriculum must finish and be evaluated at the deployed depth. Full backpropagation through two to four loops is preferable initially; truncation is another approximation, not a free optimization.

### R2. Try small loop identity/adapters only against full sharing

**REPORTED:** Relaxed Recursive Transformers initializes a shared block from pretrained layers and adds loop-specific low-rank deltas. Gemma-family uptraining plus KD reaches improvements up to 4.1 average few-shot points over its 15B-token uptraining condition; this combines longer training (60B tokens) and KD. High-rank recovery is not evidence that rank-8 will recover the same benefit. [S18: Relaxed Recursive Transformers, ICLR 2025](https://arxiv.org/html/2410.20672)

**HYPOTHESIS:** compare no loop-specific parameters with a tiny loop embedding/bias, then rank-8 adapters only where useful. At two loops and width 512, two 512-element loop embeddings are merely 1,024 parameters. Adapters are larger and add MACs. If different adapters are merged into different full matrices, weight sharing and its memory savings are lost; export either shared base plus cheap deltas or account for the duplication.

Teacher hidden-state alignment requires trained projections and layer/loop correspondence. Prefer final output KD first because the LFM hybrid teacher and proposed student do not have matching blocks.

### R3. Stable input reinjection and cautious per-loop supervision

**REPORTED:** Closing the Loop reports a 1.4B looped model trained on 310B tokens beating a parameter-matched dense model by approximately +14 GSM8K, +10 MATH and +22 DROP points. Its dense-conversion recipe uses a learned input-mixing scalar and an exit-loss smoothing floor. Rank-32 stepwise LoRA gives inconsistent differences within two points; the third loop improves instruction-mixture training loss by less than 0.001 nats. [S19: Closing the Loop, arXiv:2610.00673v1, 2026](https://arxiv.org/html/2610.00673v1)

**REPORTED counterevidence:** the RRT appendix finds that co-training intermediate outputs during uptraining can damage the final output; late early-exit training with a small intermediate coefficient works better. [S18, Appendix J](https://arxiv.org/html/2410.20672)

**HYPOTHESIS:** use final-loop CE/KD as the reference, then add late intermediate supervision with total weight 0.05–0.1 while preserving final-loop weight. Apply the same valid teacher output target to the earlier exit; do not force every intermediate hidden vector to equal the teacher's final hidden vector. Stop-gradient self-distillation from the final loop is an alternative control, not equivalent to external-teacher KD.

Try a learned scalar reinjection of the original embedding and monitor state norms/gradient norms per loop. Use warmup and modest global gradient clipping; avoid simultaneously adding deep loops, strong auxiliary losses and aggressive quantization. If adaptive exits are later introduced, monitor the exit distribution directly and give every trained exit a nonzero learning floor. Fixed two-loop deployment needs no exit controller.

### R4. Select and train quantization at the deployed recurrent depth

**REPORTED:** Loopy selects shared quantization transformations by full target-depth loss. For Ouro-1.4B W4A4, it reports 36.5% lower LAMBADA perplexity than SpinQuant. This is an improvement relative to another quantizer, not to FP16, and W4A4 is not the proposed W4/Q6 mixed format. [S20: Loopy, arXiv:2610.05265v1, 2026](https://arxiv.org/html/2610.05265v1)

**ANALYTIC:** with recurrent Jacobian J and local quantization perturbation e, a first-order error model is delta_h_(r+1) ≈ J_r delta_h_r + e_r. Error may amplify or contract; the same shared weight perturbation is reused, so independent-noise intuition is unreliable.

**HYPOTHESIS:** calibrate all loop visits, not just loop one, and run QAT through the complete deployed unroll. Protect small, sensitive router/norm/gate parameters with higher precision; ablate Q6 on sensitive projections or the output head while retaining INT4 bulk weights. Record route flips and per-loop quality after export. No source verifies which Tensor64 modules survive INT4. Rotation-based methods must include any unfused rotation cost in N64 timing.

## 5. Joint training / distillation — five decisions

### J1. Resolve the vocabulary mismatch before selecting a KD loss

**REPORTED:** DSKD-CMA aligns different tokenizations/representation spaces. For Qwen1.5-1.8B→GPT2-120M, average ROUGE-L is 18.02 versus 16.13 sequence KD, 17.46 MinED and 17.11 ULD, across five seeds. This is the closest verified student scale in this review for cross-tokenizer soft KD, but it is instruction tuning of a pretrained student. [S21: Dual-Space Knowledge Distillation, EMNLP 2024](https://arxiv.org/html/2406.17328)

**HYPOTHESIS:** validate either a frozen, trained student-space target interface or sequence KD before cache expansion. DSKD requires more than stored top-k teacher logits: it uses representations/projections and alignment. If those artifacts are unavailable, do not label a heuristic ID remapping “DSKD.” Teacher continuations retokenized into 16K are the straightforward fallback, with the acknowledged loss of distributional targets.

### J2. Keep a CE anchor and tune modest temperature/mixture choices

**REPORTED:** Hinton et al. motivates softened targets, a hard-label term and T² scaling. Switch's best compression recipe mixes 0.25 teacher probabilities with 0.75 ground-truth labels plus compatible initialization, retaining about 30% of the teacher's improvement in a 223M dense student. That fraction is neither 30% absolute accuracy nor evidence of the optimum lambda here. [S22: Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), [S1, Tables 6–7](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf)

**HYPOTHESIS baseline, conditional on compatible target events:**

L_final = (1 − lambda) CE(y, p_student at T=1)
          + lambda × T² × KL(p_teacher,T || p_student,T).

Start T=1, lambda=0.25; compare lambda=0.5. Test T=2 only after the interface and normalization pass checks. Keep training-corpus ground truth distinct from teacher-generated hard labels; their trust and objective differ. Normalize losses by valid target positions, with explicit document/padding/prompt masks. On student-generated trajectories, do not add a CE term that simply teaches the student's own sampled mistakes; mix in separate reference batches instead.

Add load balance and z-loss averaged over routed layers/visits. If using intermediate losses, normalize their weights so increasing loop count does not silently increase total auxiliary strength.

### J3. Preserve omitted probability mass in cached top-k targets

**ANALYTIC, no empirical Tensor64 effect size:** after a valid mapping to common events, let S be the teacher's saved top-k support, t_tail = 1 − sum_(i in S) t_i, and s_tail = 1 − sum_(i in S) s_i. Use

KL_bucket = sum_(i in S) t_i log(t_i/s_i) + t_tail log(t_tail/s_tail).

This is exact KL for the coarsened k+1-event distribution and a lower bound on full KL. It retains tail **mass**, not the omitted tail's shape. Never renormalize the selected teacher entries to sum to one and call it full KD. Compute student probabilities with the full student-vocabulary normalizer; a softmax over the selected entries alone is wrong.

Cache logits plus logZ(T) at each intended temperature, or directly normalized top-k probabilities plus tail at each T. One tail mass at T=1 cannot reconstruct the tail at T=2. Use stable log-sum-exp/log1mexp and assert finite values and near-unit mass. A coarsened reverse KL is not MiniLLM's full objective.

**ANALYTIC storage:** for 100M positions, k=32 student-space targets with uint16 IDs and FP16 values need 12.8 GB plus metadata/tail; k=64 needs 25.6 GB. At 200M, double these. A 128K teacher ID needs more than uint16. This is host training storage, not cartridge content.

### J4. Use sequence KD as an inexpensive baseline and cross-tokenizer fallback

**REPORTED:** Kim & Rush's translation student (two-layer LSTM versus four-layer teacher) gains 4.2 BLEU with greedy decoding and 1.7 with beam search over its baseline; the best student runs 10× faster. Distillation plus pruning reaches 13× fewer parameters with 0.4 BLEU loss. These are NMT results, not open-ended reasoning guarantees. [S23: Sequence-Level Knowledge Distillation, EMNLP 2016](https://aclanthology.org/D16-1139/)

**HYPOTHESIS:** mix concise teacher continuations with permitted corpus text; retokenize, preserve boundaries and include both successful factual answers and executable-code examples where the task calls for them. Use task checks on development data to filter obvious teacher errors. With a 256-token student context, favor examples whose relevant premise and answer fit the actual window; do not train on targets dependent on teacher-only unseen context without labeling that privileged-context setting. Long reasoning traces can consume the entire budget without teaching the final behavior.

### J5. Reserve on-policy feedback for a competent, stable student

**REPORTED:** GKD starts from pretrained/fine-tuned T5 students of 77M/250M/800M and a roughly 3B teacher. Relative gains over the initial student are 2.1×, 1.7× and 1.9× the gains from its baseline KD methods on summarization, translation and arithmetic; these are ratios of improvements. Divergence preference depends on the task. [S24: On-Policy Distillation of Language Models, ICLR 2024](https://arxiv.org/html/2306.13649)

MiniLLM separately supports testing reverse KL at student sizes down to 120M; its recipe includes specialized on-policy optimization and is not merely reversing the arguments of an offline top-k loss. [S25: MiniLLM, ICLR 2024](https://openreview.net/pdf?id=5h0qf7IBZZ)

**HYPOTHESIS:** after off-policy training stabilizes, allocate a 0.25–1M-position pilot to student-generated prefixes scored by the fixed teacher. Compare against an equal-compute cached-data continuation. Keep rollouts short and refresh them; repeatedly replaying an old student's trajectories is off-policy. Begin with forward KL in a valid common space, then test a mode-seeking divergence if generation quality/diversity warrants it. Cached corpus targets cannot answer the teacher's distribution on new prefixes. Cross-tokenizer alignment remains necessary on-policy.

## 6. Proposed joint schedule for 100–200M student target positions

**All numbers in this section are HYPOTHESIS.** Position counts refer to student prediction events; report teacher positions, unique text, replayed exposures and loss-bearing positions separately. The budget is small relative to most cited pretraining studies. From-scratch and continued-training results must not be conflated.

| Stage | Share; example at 150M | Train / freeze | Purpose and exit check |
|---|---:|---|---|
| A. Scaffold and targets | 10%; 15M | Train core, head and experts; tables absent or weakly gated. Teacher fixed. | Establish non-collapsed routes and improving validation loss. Use compatible checkpoint upcycling only if one actually exists. |
| B. Memory warmup | 10%; 15M | First 2–5M: optionally freeze core/experts, train rows, projections and gates; then unfreeze. | Measure table residual fit, collision/frequency behavior; abandon a freeze that harms held-out performance. |
| C. Joint learning | 60%; 90M | Train all student modules with separate table LR/optimizer; fixed two loops. | Main CE/KD learning. Freeze neither router nor tables prematurely. Run small ablations from comparable checkpoints. |
| D. Deployment adaptation | 20%; 30M | Fake-quantize export format at every deployed loop. Lower LR; keep all student weights adaptable initially. Freeze final scales and balancing biases for export. | INT8/INT4 rows, INT4/Q6 core; optional late weak intermediate supervision. Replace up to 1M positions with the on-policy pilot only if affordable. |

Start with backbone AdamW, peak LR around 3e−4, 2–5% warmup, cosine decay and global gradient-norm clip 1 as **search seeds**, not established optima. Continue from a pretrained checkpoint at a lower LR if loss spikes. Table LR multipliers 1×/5× and zero table decay are explicit controls; Adagrad requires its own scale. Choose accumulation so expert counts are estimable without exceeding 24 GB; record actual loss-bearing positions per optimizer step.

Freezing is brief and diagnostic. A permanently frozen core can force tables to memorize local statistics while leaving compositional failures untouched. Keep the rank-128 head trainable during joint learning so its subspace can adapt; a fixed incompatible head can bottleneck both experts and tables.

## 7. Ranked experiments — eight maximum

**These are proposed HOST experiments with SIM timing analysis where stated, not launched work.** The first three are the immediate shortlist. Reuse valid cached targets. Short screenings do not justify a winning claim: promote promising variants to a longer continuation and repeat at least the final paired comparison across three seeds when budget permits.

Common development metrics: NLL in nats per student token; compatible-target KL; byte-normalized loss when comparing tokenizers; executable task success/accuracy; generation repetition and truncation; expert load/route flips; table head coverage/collisions/saturation; per-loop loss; packed cartridge size; full RDRAM/DMEM ledger; end-to-end decode time at context 256. Use document-level paired confidence intervals, not independent-token error bars. Thresholds below are selection criteria chosen here.

**Cost assumptions (ANALYTIC):** one unspecified 24 GB GPU, student-only cached-target updates at 2,000–10,000 positions/s, with 25% overhead for validation/checkpoints/data movement. Thus H = 1.25 × positions / (3,600 × throughput). Four-loop work is provisionally costed at twice the two-loop work. These are planning ranges, not benchmarks; the exact admitted GPU/kernel mix may be outside them.

| Rank | Concrete comparison and screening budget | Success criterion | Rough GPU-hours on one 24 GB GPU |
|---:|---|---|---:|
| 1 | **Target correctness and calibration.** CPU audit of token boundaries, shift, masks, provenance and normalization; 0.1–1M-position admitted student throughput/memory probe and a tiny full-distribution versus bucketed-loss audit. | Zero known boundary/mask/role errors; normalized targets; finite loss; export format specified; measured throughput and peak VRAM. Reject incompatible raw teacher-ID KD. | **0.2–1.0**, excluding any new bulk teacher scoring. CPU audit alone is 0 GPU-hours. |
| 2 | **CE versus valid KD.** Three 20M-position arms: CE/reference baseline, lambda=.25 and .5 at T=1. If only text targets exist, compare equal-budget corpus CE versus sequence-KD mixtures and label accordingly. | At least 0.02 nat/token validation improvement or a task-success improvement with paired CI above zero; no material regressions in required tasks. | **2.1–10.4** for 60M updates. A T=2 follow-up is additional, not included. |
| 3 | **Router budget.** Three 10M arms: top-1+aux balance, top-1+loss-free bias, top-2+aux; equal-position and measured-cost views. Keep expert width/count fixed. | No dead experts after warmup or silent dropped tokens; select top-2 only if its quality gain survives the bytes/latency budget. Seek ≥10% predicted end-to-end latency reduction at ≤0.01 nat loss for an efficiency winner. | **1.0–5.2**, provisional; top-2 may exceed this range and must be recalibrated. |
| 4 | **Memory contribution and initialization.** Five 5M arms: no table, random rows+Adam 1×, random+Adam 5×, row-wise Adagrad, and smoothed-count/SVD initialization at the best established optimizer setting. Keep table bytes/head count fixed. | Joint memory improves NLL by ≥0.02 nat; no rare-ngram/collision-tail regression hidden by common rows. Report the diagnostic KD-discrepancy reduction, without calling it knowledge percentage. | **0.9–4.3** plus CPU statistics/SVD preparation; no new teacher calls assumed. |
| 5 | **Loop utility.** Five 10M arms: fixed two-loop reference, two-loop scalar reinjection, two-loop rank-8 adapters, two-loop late weak auxiliary supervision, and four loops. Four-loop work counted double. | Extra loops/adapters need ≥0.02 nat or a verified task gain, with throughput feasible at the deployed depth. Check per-loop gradient/norm health and final-loop regression. | **2.1–10.4** for about 60M two-loop-equivalent updates. |
| 6 | **Export-matched QAT.** Three 10M continuations: floating reference, INT8-row adaptation, INT4-row plus mixed INT4/Q6 adaptation; evaluate PTQ of the same starting checkpoint as an extra no-training control. | Packed-model NLL increase ≤0.02 nat versus floating reference, task success within 1 percentage point with CI reported, and ≥95% of the measured table-induced NLL improvement retained. Route flips must be measured, not ignored. | **1.2–5.7**, including a small calibration/evaluation allowance; kernel-dependent. |
| 7 | **PI lookahead.** Three 5M arms: exact late routing, trained early routing, static token/ngram routing; also fit a cheap prefetch predictor from exact-router training traces. Replay identical held-out traces through calibrated cache/PI simulation. | Exact-router+predictor path must preserve outputs; an early/static router must stay within .01 nat and 1 task point while reducing SIM end-to-end latency ≥10%. Log miss stalls, wasted bytes and predictor CPU cost. | **0.7–3.2** plus CPU/SIM work. No console run included. |
| 8 | **Winner confirmation and limited on-policy pilot.** Continue one justified configuration through 100–200M positions using the joint schedule; compare its last phase with/without 0.25–1M fresh student-prefix targets, preserving matched continuation cost. | Confirm quality gains over CE-only and component controls; no collapse after packing; whole-model SIM reaches ≥1 token/s only with documented calibration and uncertainty. This still does not demonstrate PHYS throughput. | **5–49** including assumed 20–200 complete on-policy positions/s overhead; excludes bulk teacher-cache creation and extra seed repeats. |

All eight screenings plus one confirmation sum to roughly **13–90 GPU-hours**, before fresh bulk teacher scoring or full three-seed confirmation. Do not interpret this as an overnight promise or initiate a queued experiment after the cutoff.

**Teacher cost is separate.** If 100–200M aligned teacher targets do not already exist, assume only for planning 200–2,000 teacher positions/s: with 25% overhead, that is approximately **17–347 GPU-hours**, multiplied by the actual teacher-position/student-position ratio. Measure this rate with the exact quantized teacher and alignment method. A 24B BF16 model alone is about 48 GB; even FP8 raw weights are about 24 GB before workspace. One 24 GB GPU therefore needs an appropriate low-bit/offload scoring path, whose speed and fidelity are unverified. Run teacher scoring and student updates sequentially when necessary. Full teacher-router training, all-expert SAR, SCONE generator training and repeated seed runs are **not** hidden inside the listed student estimates.

At 100M positions per run, top-1 with 64 uniformly used experts would expose each expert to about 1.56M routed positions **per layer visit**; two visits to a shared expert bank can double that only if both reach it. Actual skew and repeated text reduce effective coverage. More experts are not free capacity under this data budget.

## 8. Streaming acceptance and architecture comparisons

**ANALYTIC:** prefetching hides transfers only when there is an available computation window. For transfer size B, effective PI bandwidth b and setup cost a, estimate transfer time a+B/b. A fully overlapped region is bounded below by max(compute_time, transfer_time), not their sum; nonoverlapped routing, synchronization, decompression, sampling and the first miss still add. Use measured/calibrated values, not nominal bus bandwidth.

For every candidate, account for resident core weights, token/output embeddings, KV or recurrent state, row cache, expert cache, two in-flight buffers, RSP tiles, scratch, code, framebuffer and other runtime allocations. Report cold-cache and warm-cache behavior, p50/p95 token latency, first-token latency, actual misses and overlap. A cache-hit percentage without transferred bytes and miss penalties is insufficient.

Compare the sparse student, Mamba2 and diffusion alternatives on the **same permitted task set, output lengths, tokenizer accounting and context requirement**, with their own full inference schedules. Count every diffusion refinement pass and every recurrent loop. Use task quality/byte-normalized measures when perplexities are not directly comparable. There is no new ranking of those architectures here because their calibrated end-to-end data was not available to this research assignment.

## 9. Primary-source register

Each citation below is primary evidence. “Preprint” is intentional where peer review was not verified. Mutable documentation/model cards were read on 2026-10-29; no weight file was fetched and no model revision hash is claimed.

| ID | Title, venue or identifier, year | Evidence inspected |
|---|---|---|
| S1 | [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf), JMLR 23; arXiv:2101.03961, 2022 | Tables 4, 6–7; top-1 method and KD mixture. |
| S2 | [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906), arXiv:2202.08906, 2022 | §3, Tables 2–4; capacity and z-loss. |
| S3 | [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664v1), arXiv preprint, 2024 | Table 2 and bias-update ablations. |
| S4 | [Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055v2), ICLR 2023 | Initialization and detailed T5-Base comparisons. |
| S5 | [Balanced Knowledge Distillation for Large Language Models with Mix-of-Experts](https://ojs.aaai.org/index.php/AAAI/article/download/39543/43504), AAAI 2026 | Table 1, constructed-model setup, four-expert regime. |
| S6 | [Every Expert Matters: Towards Effective Knowledge Distillation for Mixture-of-Experts Language Models](https://arxiv.org/abs/2502.12947v1), arXiv preprint, 2025 | §4–5, Table 1; exact KA/SAR semantics. |
| S7 | [Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference](https://www.microsoft.com/en-us/research/uploads/prod/2024/05/isca24_pregated_moe_camera_ready.pdf), ISCA 2024 | Tables I–II; §V–VI, end-to-end versus block timing. |
| S8 | [Prefetch-Steered Routing: Deterministic Cache-Aware Expert Selection for Offloaded Mixture-of-Experts Decoding](https://arxiv.org/abs/2610.34721v1), arXiv preprint, 2026 | Abstract and deterministic-cache formulation; very recent, unreplicated here. |
| S9 | [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372v1), arXiv preprint, 2026 | §2, §6.2, Appendix A. |
| S10–12 | [SparseAdam](https://docs.pytorch.org/docs/main/generated/torch.optim.SparseAdam.html), [FBGEMM Table Batched Embedding Training](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html), current docs; [Adaptive Subgradient Methods for Online Learning and Stochastic Optimization](https://jmlr.org/beta/papers/v12/duchi11a.html), JMLR 12, 2011 | Optimizer semantics/support; no Engram-specific benchmark. |
| S13 | [Hash Embeddings for Efficient Word Representations](https://arxiv.org/abs/1709.03933), NeurIPS 2017 / arXiv:1709.03933 | Multi-hash embedding formulation and abstract scope. |
| S14 | [Scaling Embedding Layers in Language Models](https://arxiv.org/html/2502.01637v2), NeurIPS 2025 / arXiv:2502.01637v2 | SCONE §4.1.3; training-budget caveat in Appendix E. |
| S15 | [Low-Bit N-Gram Embeddings for Language Models](https://arxiv.org/abs/2610.31646v1), arXiv preprint, 2026 | Tables 1–2 and 8; §3.5; Appendix B.4. Recent, not independently reproduced. |
| S16 | [Universal Transformers](https://arxiv.org/abs/1807.03819v3), ICLR 2019 | Architecture and WMT14 reported effect. |
| S17 | [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741v1), arXiv preprint, 2025 | Main scale/training setup; Appendix D/Table 18. |
| S18 | [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://arxiv.org/abs/2410.20672v3), ICLR 2025 | §3.6 and Appendices I/J; conflicting early-exit training evidence. |
| S19 | [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/abs/2610.00673v1), arXiv preprint, 2026 | §3–4; controlled comparison and adapter ablation. |
| S20 | [Loopy: Low-Bit Quantization Framework for Looped Language Models](https://arxiv.org/abs/2610.05265v1), arXiv preprint, 2026 | Target-depth selection and W4A4 Ouro result. |
| S21 | [Dual-Space Knowledge Distillation for Large Language Models](https://arxiv.org/html/2406.17328v3), EMNLP 2024 | Table 1 Qwen→GPT2 cross-tokenizer comparison. |
| S22 | [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), arXiv:1503.02531, 2015 | Temperature, hard/soft targets and gradient scaling. |
| S23 | [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/), EMNLP 2016 / arXiv:1606.07947 | NMT scale, speed and BLEU effects. |
| S24 | [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/html/2306.13649v3), ICLR 2024 | Student scales, initialization, improvement-ratio interpretation. |
| S25 | [MiniLLM: Knowledge Distillation of Large Language Models](https://openreview.net/pdf?id=5h0qf7IBZZ), ICLR 2024 / arXiv:2306.08543 | Reverse-KL method and scope. Use conference version; later revisions may differ. |

## 10. Verification, artifacts and exact next step

**Verified in this assignment:** the cited primary-source methods, selected effect sizes and experimental scales; the public teacher-card match; and analytical storage/time/loss arithmetic. **Not verified:** any Tensor64 quality, speed, packed-model correctness, target compatibility, GPU fit, physical hardware behavior, contamination status or experiment outcome.

No source commits were made: this assignment explicitly excludes repository access. No training/test commands against Tensor64 were run. Local execution was limited to writing these research artifacts, running the CPU-only analytical checker, readback and hashing. Command: python3 reports/SCO-141/verify_research_math.py > reports/SCO-141/verification.txt. It exited 0 and produced seven PASS checks for memory, target storage, cost ranges, bucketed-KL decomposition, the temperature counterexample, schedule accounting and report coverage. The system Python launcher emitted sandbox cache/FSEvents warnings; the checker nevertheless completed and its output was read back. These checks validate arithmetic and synthetic probabilities, not a model implementation. The SHA-256 manifest accompanies the report.

Workspace artifacts are under reports/SCO-141/:
- report.md — this report.
- verify_research_math.py — standard-library-only analytical checks.
- verification.txt — actual command output.
- manifest.json — SHA-256 and byte sizes for the report, checker and output.

**Exact next step:** the implementing owner should perform experiment 1's CPU target-interface audit using the actual draft and cache manifest, then obtain the CEO's fresh timestamped, hashed read-only WRX admission from SCO-136/SCO-124 before the small GPU calibration. If the cache is raw LFM-token logits, select sequence KD or implement/validate a student-space alignment before bulk scoring. Promote experiments 2–3 only after that audit; enforce the 18:00Z initiation cutoff. No new privacy approval or repeat training approval is requested by this research report.
