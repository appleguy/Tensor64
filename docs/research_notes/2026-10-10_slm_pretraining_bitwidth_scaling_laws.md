# Precision as a Co-Design Variable: Pareto-Optimal Low-Bit Pretraining for 10M–100M Language Models on Tensor64

**Research date:** 2026-10-10; **freshness/verification update:** 2026-10-11
**Portfolio lane:** M — Models & Quality, with H — Hardware & Execution constraints
**Status:** Literature synthesis, quantitative storage/transfer analysis, and falsifiable experiment proposal. **No model-quality measurements or N64 ternary/INT2 kernel benchmarks were performed in this research task.**
**Target:** 64,000,000-byte cartridge allocation (also show the alternative 64 MiB interpretation), 4,000,000-byte *nominal* resident weight window, and Nintendo 64 with Expansion Pak (8 MiB = 8,388,608 bytes of total RDRAM).
**Primary question:** Under a fixed deployed byte budget, should a 10M–100M-parameter SLM use more low-precision parameters or fewer higher-precision parameters, and when does an entirely resident looped core defeat a streamed large model?

## Abstract

There is **no presently defensible single optimal bit width** for 10M–100M autoregressive models across data, compute, architectures, and N64 execution. The best evidence favors **measuring a 2–4-bit mixed-precision frontier**, with native ternary (1.58 information bits/weight; typically 1.6–2.0 *physical* bits/weight) as a serious but higher-risk candidate. BitNet b1.58 demonstrates viable low-bit *pretraining*, while the unusually relevant 6M–48M study by Nielsen and Schneider-Kamp finds that ternary models can recover small-model quality by increasing width, **but not reliably at every size** [1–3]. ParetoQ finds an important representational transition between 2 and 3 bits and favorable size/quality frontiers for ternary through 3-bit QAT, mostly at much larger scales and after full-precision training [4]. Compute-Optimal QAT (2026) shows that the best precision and the proportion of full-precision versus QAT training vary with compute and model size; its smallest experimental network is 86M, so transferring its fitted coefficients to a 10M model would be unsupported [5]. PTQ scaling laws are not QAT scaling laws [6–8].

Tensor64 adds a decisive **residency discontinuity**. For full-per-token cartridge streams at the repository's physically measured approximately 11.982 MB/s PI rate, 50M weights need a *minimum* 2.09 s/token of bus time at INT4 but 0.83 s/token at densely packed ternary, before scales, DMA staging, attention, or arithmetic. By contrast, a sufficiently compact 4-bit or ternary shared core held in RDRAM can be reused across recurrent passes with no steady-state cartridge-weight bytes/token, subject to quality and real hardware validation. **Avoid selecting precision by cartridge capacity alone.**

### Executive decisions

1. **Build the reference around 4-bit QAT / mixed precision**, including the existing Tensor64 INT4 tile format and compact/tied vocabulary; this is the conservative implementation and quality baseline, not a claim that 4 bits is globally optimal.
2. **Run two challengers:** 2-bit 4-level weights (packing-friendly and likely the best first extreme-low-bit implementation), and native ternary BitLinear with both 2-bit fixed codes and five-trits-per-byte storage experiments. Include **3-bit QAT** as a crucial quality/control point near the reported 2-to-3-bit transition.
3. **Make native-from-step-zero QAT the principal study**, with staged FP-to-QAT retained as a *separately labeled optimization comparator*. Staged training starts at random initialization but its initial FP phase means it is **not** native low-bit training throughout. Evaluate under matched compute and token budgets, and never merge staged results into the native Pareto cohort.
4. **For a 4 MB resident weight window, prioritize a tied, looped 6–12M-ish unique-parameter core at 4 bits**, versus perhaps 12–18M at 2/ternary bits *if* overhead and quality allow. Compare token throughput and accuracy to 20M–50M streamed alternatives. The resident-window upper bounds are mathematical maxima, not achievable whole-model counts.
5. **Make the decision empirical:** jointly Pareto-filter held-out cross-entropy, syntactic acceptability, long-context robustness, model/metadata bytes, RAM high-water mark, physical tok/s, and training FLOPs. A model that is fewer bytes but slower on the RSP is not a hardware Pareto improvement.

**Evidence grades:** A = direct relevant measurements; B = direct experiments but mismatched scale/hardware; C = mathematical bound or physically calibrated *component* measurement; D = testable design hypothesis. Small-model ternary language-model results [3] are **A for feasibility, B for Tensor64-specific outcome**; the precision optimum for this project is **D until trained**. The PI bandwidth is a previously measured project input, **not a benchmark repeated for this report**.

---

## 1. Define a meaningful Pareto frontier

### 1.1 The constrained optimization problem

Let $a$ specify architecture (dense Transformer, sparse MoE, or parameter-tied looped core); $N(a)$ is its number of distinct learned scalars, $b_i$ is the physical representation per tensor, $D$ is training tokens, $C$ training FLOPs, $R$ resident RAM bytes, and $T$ measured seconds per generated token. Choose a deployment subject to

$$
\begin{aligned}
B_{\mathrm{ROM}} &= B_{\mathrm{weights}} + B_{\mathrm{scales}} + B_{\mathrm{emb}} + B_{\mathrm{tokenizer}} + B_{\mathrm{code}} + B_{\mathrm{tables}} + B_{\mathrm{padding}} \le 64{,}000{,}000,\\
B_{\mathrm{resident\ weights}} &\le 4{,}000{,}000\quad\text{(scenario assumption, *not* total usable RDRAM)},\\
B_{\mathrm{OS/video}}+B_{\mathrm{runtime}}+B_{\mathrm{KV}}+B_{\mathrm{DMA}}+B_{\mathrm{weights}}&\le 8{,}388{,}608,\\
C_{\mathrm{train}}&\le C_{\mathrm{budget}}.
\end{aligned}
$$

The physical 8 MiB is shared by everything; the proposed 4 MB “resident” allowance must be reconciled with live framebuffer, runtime, scratch, activations, KV cache, and any persistent retrieval index. **64 MB = 64,000,000 bytes** here. A cartridge described as **64 MiB** contains 67,108,864 bytes, 4.86% more; use actual ROM image limits when packaging.

For packed tensor families, the correct quantity is **effective bits per parameter**, not the mathematical entropy of one weight:

$$
b_{\mathrm{eff}} = \frac{8B_{\mathrm{weights+metadata}}}{N_{\mathrm{represented}}}
=\frac{\sum_i N_i b_{\mathrm{payload},i}}{\sum_i N_i}
+\frac{8(B_{\mathrm{scales}}+B_{\mathrm{indices}}+B_{\mathrm{alignment}})}{N_{\mathrm{represented}}}.
$$

Example: one signed 16-bit scale and signed 16-bit zero/offset for each 512-weight INT4 tile incurs 4/512 bytes/weight on top of 0.5 bytes/weight: **4.0625 effective bits/weight**, before alignment and other metadata. Tensor64's documented tile layout should be verified for *which tensors actually use both fields*; never apply one universal overhead coefficient to every layer. Five ternary weights per byte take 8/5 = **1.600** physical bits/weight with independent byte decoding, rather than $\log_2 3 = 1.58496$; fixed 2-bit ternary codes take 2.000 bits/weight [2,9].

The deployed objective is multi-dimensional:

$$
\mathcal P=\operatorname{ParetoMin}_{(a,\{b_i\},N,D)}
\left[
L_{\mathrm{val}}\ (\downarrow),\quad
1/\mathrm{BLiMP}\ (\downarrow),\quad
B_{\mathrm{ROM}}\ (\downarrow),\quad
R_{\mathrm{peak}}\ (\downarrow),\quad
T_{\mathrm{token}}\ (\downarrow),\quad
C_{\mathrm{train}}\ (\downarrow)
\right].
$$

“Best bits per parameter” is therefore not a scalar without a target quality, clock-time, and training-compute constraint. **For matched bytes**, lower $b$ permits more $N$; **for matched FLOPs**, growing $N$ reduces available tokens or increases training cost. Both comparisons matter.

### 1.2 Exact, idealized weight-byte accounting

Assume $1\ {\rm MB}=10^6$ bytes, *no* per-tensor overhead, no embeddings counted separately, and that every weight is independently packed. These are **payload-only lower bounds**:

| Unique weights | Ternary 5 trits/byte (1.6b) | INT2 (2b) | INT3 (3b) | INT4 (4b) |
|---:|---:|---:|---:|---:|
| 10M | 2.00 MB | 2.50 MB | 3.75 MB | 5.00 MB |
| 20M | 4.00 MB | 5.00 MB | 7.50 MB | 10.00 MB |
| 30M | 6.00 MB | 7.50 MB | 11.25 MB | 15.00 MB |
| 50M | 10.00 MB | 12.50 MB | 18.75 MB | 25.00 MB |
| 100M | 20.00 MB | 25.00 MB | 37.50 MB | 50.00 MB |

Under the same strictly theoretical **4 MB all-weight resident window**, the weight-only ceilings are: **20M ternary, 16M INT2, 10.67M INT3, 8M INT4**. Reserving 10% of the window for weight-format metadata and packing overhead changes these to 18M, 14.4M, 9.6M, and 7.2M, respectively. Neither table makes room for nonweight runtime memory. In a real N64 design, reserving 4 MB resident weights leaves about 4.39 MB for *all remaining RDRAM uses*; high-water-mark tests, not spreadsheet arithmetic, are authoritative.

At 64 MB weight-only capacity, ceilings would be 320M ternary, 256M INT2, 170.7M INT3, and 128M INT4. **These are not viable full model sizes without storage for code, vocab, scales, alignment, metadata, and potentially retrieval; they also say nothing about tok/s.**

### 1.3 PI bandwidth turns bytes into a hard latency floor

The canonical physical Tensor64 work reports approximately **11.982 MB/s PI bandwidth** at the selected timing profile. For any model whose *distinct* weight payload has to be read *every token*, the inescapable bus occupancy is

$$
t_{\mathrm{PI,lower}} \ge \frac{B_{\mathrm{stream}}}{11.982\times10^6\ {\rm byte/s}},
\qquad
r_{\mathrm{max,PI-only}}\le\frac{11.982\times10^6}{B_{\mathrm{stream}}}\ {\rm token/s}.
$$

| All weight payload streamed every token | Ternary PI floor | INT2 PI floor | INT3 PI floor | INT4 PI floor |
|---:|---:|---:|---:|---:|
| 20M | 0.334 s | 0.417 s | 0.626 s | 0.835 s |
| 50M | 0.835 s | 1.043 s | 1.565 s | 2.087 s |
| 100M | 1.669 s | 2.087 s | 3.130 s | 4.173 s |

These figures exclude metadata, embeddings, repeated reads, PI setup, SP DMA, RSP unpack/GEMV, attention/KV, and cache/prefetch. Parallelized CPU/RSP work can overlap PI transfers; **do not simply sum subsystem floors**, but total latency cannot be below the largest unhidden critical-path component. The project's U08 PI/SP and CPU/PI overlap results are encouraging for pipelining, yet do not constitute measured ternary decode throughput. Conversely, weights resident once in RDRAM have essentially **zero steady-state PI weight traffic per token**. RDRAM access and vector arithmetic still cost time.

Relevant local provenance: [looped-core analysis](2026-10-10_looped_recurrent_transformers.md), [ternary RSP decoder](2026-10-10_bitnet_ternary_simd.md), [vocabulary/head accounting](2026-10-10_vocab_compression_and_lm_head.md), [current project status](../CURRENT_PROGRAM_STATUS.md), and [owner requirements](../USER_REQUIREMENTS.md). Their proposed model runtimes should be treated as *predictions* until physically measured.

### 1.4 Stress test: 250M W2, 300M ternary, 125M W4, 64M W8

The four examples in the research brief are **hypothetical storage points, not published head-to-head pretraining outcomes**. MB means 1,000,000 bytes. The times are pure PI-transfer lower bounds assuming the entire weight payload is read once per generated token at 11.982 MB/s; they exclude metadata, inference arithmetic and stalls.

| Hypothetical dense network | Ideal packed weight payload | Space left in 64 MB ROM | PI-only floor if fully streamed | Matched QAT PPL/reasoning evidence |
|---|---:|---:|---:|---|
| 250M uniform INT2 (four levels) | 62.50 MB | 1.50 MB | 5.22 s/token | **None** |
| 300M ternary (five trits/byte) | 60.00 MB | 4.00 MB | 5.01 s/token | **None** |
| 125M uniform INT4 | 62.50 MB | 1.50 MB | 5.22 s/token | **None** |
| 64M uniform INT8 | 64.00 MB | 0 MB | 5.34 s/token | **None** |

For 300M ternary, naive fixed two-bit codes occupy **75 MB**, so this candidate requires efficient 1.6-bit trit packing (theoretical entropy is ~1.58496 bits/weight). The W2/W4 rows leave almost no room for scales, norms, embeddings/head, tokenizer or executable; the W8 row leaves none whatsoever. Keeping an optimistic 4 MB of weights resident in RDRAM still imposes ~4.67–5.01 s/token of remaining traffic if other weights must stream once/token. These models partly exceed the proposed **10M–100M** range, and extrapolating either 2B-scale BitNet or large staged-QAT results to their reasoning is unsupported.

For intuition only, set effective parameter count `N_eff = N η_b`, where `η_b` is an *empirically measured* precision-specific capacity factor on the same data/topology. At matched packed weight bytes, INT2 beats INT4 on a monotonically decreasing capacity loss term only if `η_2/η_4 > 0.5`; five-trit ternary beats INT4 only if `η_tern/η_4 > 0.4`. These are necessary *toy-model* inequalities, **not validated loss predictions**. Data budget, architectural width/depth, quantizer stability, training compute, excluded full-precision tensors, and N64 execution can reverse any resulting ranking.

**Answer:** there is no rigorous published demonstration that the 250M W2 or 300M ternary model beats the 125M W4 or 64M W8 model on perplexity *and* reasoning at this 64 MB budget. The dense variants are also too slow for Tensor64's desired interactive decode without dramatically changing the activated-weight set.

---

## 2. Research evidence: which comparisons are actually established?

### 2.1 Taxonomy: PTQ versus QAT versus native low-bit training

| Method | What happens during training | Deployment | Relevant inference about fixed bytes |
|---|---|---|---|
| **PTQ** | Train ordinary FP16/BF16 model, subsequently compress its fixed learned weights (e.g., GPTQ, QuIP#, AQLM) | Low-bit weights, often high-bit activations | Quickly creates an accuracy *baseline at the same $N$*. Extreme PTQ losses cannot prove a different low-bit-native architecture cannot learn. |
| **Late QAT / fine-tuning** | FP pretrain then pass simulated quantized weights/activations in forward while optimizing FP shadow weights; may use distillation | Low-bit | Often better than PTQ and full-duration QAT at matched budgets in ParetoQ; optimal FP/QAT allocation is compute-dependent [4,5]. |
| **QAT from initialization** | Randomly initialize FP shadow weights but apply a low-bit forward quantizer throughout training | Low-bit | The correct direct test of whether *constrained precision can acquire syntax*, not merely preserve previously learned syntax [1–3]. |
| **BitNet b1.58** | Architecture uses BitLinear and ternary forward weights with STE and typically per-token INT8 activations, trained with FP shadow parameters | Ternary weights, usually A8 | Is **not** simply binary weights or PTQ, and ternary precision need not include all embeddings/norms. |
| **INT2/INT3/INT4 native** | Uniform/symmetric codebook-aware forward quantizer from initial training or from an FP checkpoint | Two/four/eight/sixteen levels | Generally needs distinct QAT hyperparameters and runtime cost modeling; 2-bit is not equivalent to ternary. |
| **Mixed precision** | Keep sensitive projections, routers, embeddings, norm, and/or output head at increased precision | Weighted-average precision | May dominate a uniform-bit choice, especially at 10M–50M [10,11]. |

The main fairness pitfall: **“same nominal bit width” ≠ same stored bytes, trained information, or arithmetic cost.** Report which parameters are quantized and what fraction remain FP16, and distinguish W2A8 from W2A2. An arbitrary 2-bit PTQ model does not benchmark the learning capacity of native 2-bit weights. QuIP# [12] and AQLM [13] are valuable PTQ quality ceilings/counterfactuals but add codebook/transform decode burden versus RSP-friendly uniform or ternary codes.

### 2.2 BitNet and its limits

Ma et al.'s *The Era of 1-bit LLMs* (2024) and Wang et al.'s peer-reviewed *BitNet* (JMLR 2025) establish that an architecture designed for ternary-weight pretraining can approach same-$N$ FP16 quality at **large** model scales [1,2]. The released BitNet b1.58 2B4T checkpoint trains approximately 2B parameters on 4T tokens [14]. Important distinctions:

- These are evidence of **large-network viability**, not a measured 10M-tokenizer-specific or N64-bit-optimum law.
- The reported compute advantages require efficient low-bit kernels. A GPU/x86 bitnet.cpp speedup does not transfer automatically to an N64 RSP.
- Activations are generally INT8, with select embedding/output and normalization operations handled differently. “1.58 bits everywhere” is not the literal deployed representation.
- Master weights and optimizer state still consume much higher precision and host training memory; only inference weights are densely packed.

### 2.3 Crucial direct evidence at 6M–48M

Nielsen and Schneider-Kamp, *BitNet b1.58 Reloaded* (2024), trained small language models, using approximately **1.35B tokens over 10 epochs** for their language setup [3]. Their Table 1 supplies unusually relevant, direct numbers:

| Model parameters | Best FP16 test PPL at that size | Best ternary PPL at that size | Interpretation |
|---:|---:|---:|---|
| 6M | 77.8 | 116.6 | Ternary loses at fixed $N$ |
| 12M | 36.7 | 60.0 | 12M ternary **beats 6M FP16** with fewer bytes |
| 24M | 21.4 | 36.3 | 24M ternary approximately matches **12M FP16** (36.7) |
| 48M | 16.6 | 26.8 | 48M ternary **does not match 24M FP16** (21.4) |

Best scores are across reported mean/median, learning-rate, and weight-decay settings, so they are **within-experiment best-case**, not repeated-seed confidence intervals. Their parameter count roughly doubles as the displayed hidden-layer size doubles; this is a property of **their particular architecture**, not a general Transformer identity (where widening usually drives $d^2$ terms). The paper observes effective capacity loss at fixed size and potential recovery by widening. **It does not show a uniform “double N and ternary always wins” theorem.** Data and tokenizer differ from Tensor64.

For the matched-*deployed-bytes* question, compare e.g. 24M ternary at ideal 4.8 MB against 6M FP16 at 12 MB or 12M INT4 at 6 MB, **not merely** 24M ternary against 12M FP16. The authors did **not** publish our requisite fully matched Tensor64 INT2-versus-INT4 from-scratch grid. This paper argues strongly for an experimental search, not an automatic choice.

### 2.4 Low-bit “viability” is method-specific

**ParetoQ** (Liu et al., NeurIPS 2025) standardized binary, ternary, 2-, 3-, and 4-bit QAT and reports a behavioral transition **between 2 and 3 bits**: networks fine-tuned at ≥3 bits remain closer to the original full-precision representations; at ≤2 bits representations reorganize more dramatically [4]. Across its investigated model and model-size/storage frontier, ternary, 2-, and 3-bit configurations are competitive and often outdo INT4, whereas binary is worse. But these evaluations are primarily **FP-pretrained → QAT**, frequently hundreds of millions or more parameters, and the best curve **is not proof of scratch-trained 10M models**.

As a reality check, the authors' public MobileLLM 125M release has reported fixed-parameter WikiText perplexities **BF16 15.1, ternary 20.0, 2-bit 18.2, 3-bit 15.0, 4-bit 14.1** (their released-model evaluation; different from N64) [15]. This confirms a meaningful low-bit quality gradient **at equal $N$** and also illustrates why size–quality and equal-parameter results are distinct. It should not be used to interpolate a 20M outcome.

The phrase **“Are 2-bit LLMs Viable?”** was not independently identified as a unique, citable paper title in this search. The relevant verified sources are QuIP, *2-Bit Quantization of Large Language Models With Guarantees* [16] (PTQ), QuIP# [12] (PTQ), ParetoQ [4] (fine-tuning), and the genuinely sub-100M small-model ternary study [3]. **Do not miscite PTQ viability as scratch-pretraining viability.**

### 2.5 Actual precision scaling laws and the memory optimum

A classical token/parameter empirical approximation is

$$
L_{\mathrm{FP}}(N,D)=E + A N^{-\alpha}+ C D^{-\beta},
$$

with fit-dependent exponents and data-mixture assumptions. For a low-bit *trained* model use $L(N,D,b,a,q)=L_{\mathrm{FP}}(N,D)+\Delta_{\mathrm{train}}(N,D,b,a,q)$, where $q$ includes quantizer, grouping, and schedule. **There is no established universal penalty $\Delta$ for Tensor64's scale and architecture.**

Kumar et al., *Scaling Laws for Precision* [6], fit an “effective parameter count” model that shrinks the capacity of low-precision training, and find that larger lower-precision models may be compute-optimal. Their evidence comprises over 465 pretraining runs, validated up to 1.7B parameters and 26B tokens. This is strong qualitative evidence against a fixed optimal precision but not an independently validated 10M extrapolation.

Ouyang et al. [7] fit **post-training quantization** degradation on 160M–12B Pythia models. One illustrative fitted form is

$$
\Delta_{\mathrm{PTQ}}(N,D,b) \simeq k\,D^{\beta}/(N^\alpha b^\gamma),\qquad \alpha,\beta,\gamma>0,
$$

finding that PTQ becomes more damaging for **smaller and more fully trained** networks. Its reported exponents pertain to that model family/quantizer and must **not** be inserted as native ternary QAT penalty coefficients.

Chen et al., *Scaling Law for Quantization-Aware Training* (ICML 2026) [8], performed 268 4-bit W4A4 QAT experiments. Their fitted QAT degradation depends on $N$, $D$, and quantization group size $G$. More training tokens can increase the *relative* low-bit gap, and activation outliers, especially in FC2, can dominate. **W4A4 behavior should not be transplanted without adjustment to W2A8 or ternary A8.**

Dremov et al., *Compute-Optimal Quantization-Aware Training* (2026) [5], train 86M–2.2B-parameter models with FP and then QAT, mainly 1/2/4/6 bits. Their key result is that the loss-optimal **fraction of tokens spent in QAT grows with tokens per parameter-byte**; the ParetoQ heuristic of a roughly 10% QAT stage is **not constant**. Their section 4.3 models the bit precision that minimizes loss under memory and training-FLOP constraints; increasing training compute shifts the optimum toward lower bits in their experimental setting. The paper explicitly cautions about model-family dependence.

At matched stored weight bytes $M$ and homogeneous physical precision $b$, $N\simeq 8M/b$. At matched training compute $C\simeq 6ND$, $D\simeq C/(6N)\simeq Cb/(48M)$. Thus a naive argument that “halve bits → double parameters → lower loss” **ignores that at fixed $C$ it also halves training tokens**, and ignores nonlinearly growing quantization penalty. Correct analysis minimizes

$$
b^*(M,C,a)=\arg\min_b L\!\left(N=\frac{8(M-H_b)}{b},\quad D=\frac{C}{6N},\quad b,\quad a,\quad q_b\right),
$$

where $H_b$ comprises real packing, special-precision tensors, embeddings, and code overhead. For tied/looped or sparse models, $6ND$ is only an **approximate dense training FLOP proxy**, not a valid universal operation count. Fit from actual training runs, not a large-model curve transplanted into a different topology.

### 2.6 Why 4 bits remains a necessary control

There is an empirical tension worth preserving rather than voting one study “correct”: ParetoQ finds ternary/2/3-bit attractive in the **model size vs quality** trade-off after high-quality QAT [4]; Sun et al.'s 2025 scaling analysis of **floating-point quantized training** suggests broadly 4–8-bit cost-performance optima for a different precision family [17]; and small-model ternary [3] still shows major equal-parameter perplexity gaps. Those studies optimize different objects and formats.

For Tensor64, **3- and 4-bit controls** help distinguish an expressivity or optimization collapse at very low bit widths from insufficient tokens, calibration mismatch, defective decoder packing, or training instability.

### 2.7 2026 evidence refresh: optimize gradients, but do not mistake checkpoint QAT for native pretraining

**Strict evidence boundary for this report:** The question is *pretraining with deployment quantizers active from initialization*. Full-precision initialization/shadow accumulators during STE training are legitimate; **an extended FP-trained checkpoint followed by brief low-bit fine-tuning is a different experiment**. No cited 2024–2026 paper establishes the entire 10M–100M, W1.58/W2/W3/W4, 64 MB, scratch-trained Pareto curve. QAT fine-tuning studies are useful for optimization hypotheses, **not direct measurements of native small-model capacity**. PTQ-only works are background counterexamples and are excluded from the evidence-ranked frontier.

The newly verified studies deepen the *optimization* agenda:

- **StableQAT** (Chen et al., 2026, arXiv:2601.19320) replaces identity STE with a smooth, bounded surrogate derived from the rounding operator's discrete Fourier analysis. The authors report more robust 2–4-bit QAT with low training overhead [27]. Public code is initially Llama-3.2-1B-oriented, **not a 10M scratch pretrained Tensor64 demonstration**. Its surrogate is a worthwhile ablation only after an STE baseline.
- **WinQ** (Li et al., ICML 2026) diagnoses low-bit QAT plateaus via vanishing Hessian eigenvalue magnitudes near saddle regions; its interpolated quantized/full-precision weight resets plus noise injection reportedly accelerate QAT up to 4x across studied setups [28]. The released example expects a pretrained model path, so no claim that this reproduces 4x speedup in native scratch training.
- **JacQuant** (Yi et al., 2026 preprint) learns diagonal/block-diagonal local Jacobian surrogates and reports stronger <=2-bit QAT than conventional STE [29]. Promising as an optional fallback; unverified for our sizes and in need of a parameter/compute overhead audit.
- **High-Dimensional Learning Dynamics of Quantized Models with STE** (Ichikawa et al., ICML 2026) derives a limiting dynamical model where quantization range changes the length of a plateau before improvement [30]. This is a *stylized model*, not an LLM loss law, but supports logging saturation, threshold occupancy and time-to-first-improvement.
- **LC-QAT** (Wang et al., ICML 2026) improves learned 2-bit **vector-codebook** QAT after strong PTQ initialization [31]. It does not justify copying its fidelity or speed to simple four-level N64 RSP integer weights, and its pretrained-checkpoint setting falls outside the strict primary cohort.

**Evidence weighting:** treat Nielsen & Schneider-Kamp 6M–48M scratch runs [3] as the best directly small-scale evidence; BitNet/JMLR and 2B4T [1,2,14] as scratch feasibility at larger scale; and ParetoQ, Compute-Optimal QAT, StableQAT, WinQ, JacQuant and LC-QAT as *secondary optimization-transfer evidence*. Keep their incompatible protocols in separate rows rather than combining reported PPL into one invented fitted curve.

---

## 3. Does ternary/2-bit quantization destroy syntax at 10M–50M?

**Answer:** There is **no verified evidence of an inevitable syntactic collapse threshold at 1.58 or 2 bits** in all models below 50M. There **is** evidence of a substantial effective-capacity and optimization penalty at the same small-model size [3], and evidence that ≤2-bit fine-tuning modifies internal representations more radically than ≥3-bit [4]. Whether parameter expansion fully compensates depends on tokenizer, training tokens, layer topology, precision exceptions, and which grammatical generalizations are measured.

### 3.1 Separate three explanations

1. **Intrinsic expressive bottleneck.** With $Q$ discrete levels per parameter and $N$ weights there are at most $Q^N$ distinct *weight-code configurations* before continuous scales and high-precision tensors. This code-count bound is **not** a bound on expressible syntactic grammars, generalization, or VC dimension. Increasing $N$ adds configuration choices and connectivity; it may or may not recover an optimization or architectural deficit.
2. **Optimization or gradient-surrogate bottleneck.** Ternary plateaus, threshold crossings, layer-scale drift, and discontinuous early representations can slow or destabilize acquisition. A staged training schedule, optimized STE, learned scale, gradient clipping, or teacher loss can restore quality without changing the deployed number of bit codes [4,5,10].
3. **Compute/data bottleneck.** A wider ternary student receives fewer tokens under matched FLOPs, and small-language data mixtures are particularly sensitive to tokenization, repetition, and curriculum. A degradation in single-run perplexity is not a controlled demonstration that a morphology or agreement rule is unrepresentable.

### 3.2 Evaluate syntax directly, not by cherry-picked samples

For a matched-tokenizer autoregressive model, report **held-out negative log-likelihood (nats/token)** and perplexity as general metrics, then direct syntactic minimal-pair acceptability. Recommended:

- **BLiMP** (Warstadt et al. [18]): all **67** suites, plus category stratification for subject–verb agreement, filler-gap, islands, binding, negative polarity, ellipsis, and argument structure. Score each pair by length-normalized *or* total sentence log-probability, pre-register which convention is used, and use the same convention for all models. Standard BLiMP tests compare sentence probabilities, so retain the canonical protocol as the primary score.
- **SyntaxGym** targeted constructions and controlled agreement-at-distance, subject-number interference, and recursive-depth sweeps (use a documented licensing/evaluation split) [19].
- **TinyStories**-like lightweight fluency/coherence probes with held-out generation scored by blinded raters or a calibrated judge; syntax and prose fluency are separate endpoints [20].
- **Memorization controls:** unseen content-word recombination, nonsensical but grammatical sentences, and balanced morphological rules; recent work demonstrates syntax can be tested even when semantic plausibility is systematically ablated [21].
- **Longer context and recurrent robustness:** compare 64/128/256/512 token contexts, subject–verb dependency distance, and repeated-loop iteration count. Report truncation rate and KV precision.

Be careful: a model that simply recognizes local n-gram distributions may score strongly on common grammar pairs while failing agreement over larger distances. Also, a 4,096-token vocabulary changes tokens/word relative to an 8,192-token model; same loss **per token** only supports fair comparisons when tokenization is identical. For across-tokenizer studies report loss/bits **per byte** as well.

### 3.3 What would be convincing evidence of under-fitting?

Call it **precision-specific under-fitting** only if (i) loss plateaus after adequately tuned training and data; (ii) widened low-bit runs stay worse at *matched bytes* and *matched compute*; (iii) several seeds agree; (iv) the same training pipeline improves the 4-bit baseline; and (v) BLiMP/SyntaxGym gaps replicate, beyond held-out entropy differences. A 2-bit model with slow convergence is not automatically at its capacity limit. The smaller the dataset, the more important these tests become.

A good first hypothesis to test is **“INT3 or 4-bit backbone learns syntax faster per training FLOP, while 2-bit/ternary wins at a large enough model-byte budget and training duration.”** This is a hypothesis derived from the divergent research observations, *not* an established law.

### 3.4 Layer-depth/hidden-width minimum: what is and is not known

**No experimentally demonstrated universal threshold exists** for the minimum width or depth at which a 1.58-bit/INT2 micro-Transformer acquires semantics. A model failing grammar at `d=128` need not fail because of ternary weights; it could fail because four layers, tiny attention head dimensions, context, undertraining or vocabulary consume its useful budget.

The most relevant 6M/12M/24M/48M study [3] used **four-layer Mistral-like models** with hidden sizes **32/64/128/256**, respectively, **8,000-token BPE**, and **135M unique training tokens recycled for 10 epochs (1.35B token presentations)**. The parameter count there scales approximately linearly with its hidden-size sweep, **not the quadratic width law of an independently redesigned standard Transformer**. Consequently, its impressive small-model coverage **does not test eight or twelve deep layers at d=256–512**, does not isolate novel-token sample efficiency, and does not provide a critical threshold for BLiMP, long-range agreement or mathematical reasoning.

For a conventional gated-FFN decoder with `f=4d` and conventional full projections, an approximate block count is `16 d²` weights, *before embeddings/norms/head*. A falsifiable first architecture grid is:

| Unique physical depth L | Hidden d | Approximate block weights | Purpose |
|---:|---:|---:|---|
| 4 | 192 | 2.36M | low-capacity collapse diagnostic |
| 8 | 256 | 8.39M | 10M–15M whole-model starting point |
| 8 | 384 | 18.87M | ~20M–30M study point |
| 12 | 512 | 50.33M | optional streamed ~50M–60M test |

These are **engineering design candidates**, not experimentally discovered minima. GQA, narrower FFN, weight sharing, and tied/factorized embeddings change the counts. The scientific protocol should compare `L=4/8/12` and `d=192/256/384` only where the *exact full serialized image* fits the designated budget, sweeping one dimension at a time before a complete 2D search. A precision-specific semantic threshold must be established by reproducible held-out loss *and* grammar and reasoning probes over seed/token scaling, not by whether an individual sample sounds coherent.

---

## 4. Architectural effects: a shared bit budget is not a shared optimum

### 4.1 Dense Transformer

For a decoder block of width $d$, head count $h$, and FFN intermediate width $f$, a conventional attention/FFN block has roughly

$$
N_{\mathrm{block}}\approx 4d^2 + 3df+\mathcal O(d)
$$

for full-query/key/value/output attention plus a gated three-matrix FFN. Grouped-query attention changes the $K,V$ projection counts; factorized embeddings and tied output heads change the whole-model budget substantially. These non-quadratic bookkeeping details become material below 50M.

**Likely precision sensitivity (to test, not a hard ranking):** embeddings, normalization, final head and some attention/output/down projections may merit 8–16 bits even with an INT2/ternary backbone. The output head is especially large when $V$ is not aggressively compressed. Use a tied/factorized vocabulary as in the local [vocab note](2026-10-10_vocab_compression_and_lm_head.md); a 4,096 × 512 FP16 tied head by itself would be ~4.19 MB, exhausting a nominal 4 MB weight window. Its compression policy is therefore part of the *architectural* choice, not an afterthought.

A **W2A8** weight stream differs from a **W2A2** network; low-precision weights must still be paired with valid 16-bit RSP arithmetic and overflow-safe accumulators. In Tensor64's RSP, extracting bit pairs or ternary digits, distributing lanes, maintaining VCC compare state, and accumulating wider results can dominate any multiplication savings. An optimized INT4 packed-dot kernel may run faster than an inferior ternary implementation, **despite moving twice as many weight bytes**.

**Initial dense policy:** INT4 weight tensors; INT8 activations; selected INT8/FP16 scale/head paths; then mixed INT2/INT3 QAT and native ternary variants. Use real effective bytes and actual physical timing.

### 4.2 Sparse mixture of experts: large stored N, small activated N

For $E$ experts each with $N_e$ parameters, $k$ active per token, and shared/router parameters $N_s$,

$$
N_{\mathrm{stored}}=N_s+\sum_{e=1}^{E}N_e,\quad
N_{\mathrm{active/token}}\approx N_s+\sum_{e\in\mathrm{Top}k}N_e,
$$

while the approximate per-token **PI** traffic depends on actual expert cache misses and router timing:

$$
B_{\mathrm{PI/token}} \simeq B_{\mathrm{shared,notresident}}
+\sum_{e\in\mathrm{Top}k\setminus \mathrm{cache}} B_e
+B_{\mathrm{routing/metadata}} .
$$

An MoE can turn cartridge ROM capacity into greater *conditional* parameter count without reading every expert every token. This is attractive when bandwidth is scarce, but only if experts are physically banked in contiguous DMA blocks and router decisions are available early enough to prefetch. Unbalanced routing or token-by-token expert churn can defeat both cache hit rate and predictable latency. Packing a 2-bit expert in 0.5 MB does not make its precision free if loading it evicts a resident shared projection.

MoE low-bit studies document heterogeneous expert sensitivity and calibration populations. MoEQuant [22], MxMoE [23], and MoPEQ [24] support **mixed precision by expert and matrix**, though they are principally larger-model/compression investigations rather than N64 sub-50M scratch-training proofs. In particular:
- Keep **router / top-k decision / shared trunk** higher precision initially (e.g. INT8/INT16); route flips are discontinuous and may have more impact than small expert output errors.
- Start experts at INT3/4, then attempt INT2/ternary in **less sensitive or well-trained experts**. Higher-precision down-projections or critical specialists may cost little relative to duplicating experts.
- Use balanced expert-token counts in training/calibration and track per-expert visitation. A rare expert seeing $n_e\ll D$ samples has noisy estimates and sparse learning opportunities.
- Report **effective storage bytes for every expert**, route-code footprint, **mean/p95/p99** miss latency, and cache pressure. A larger MoE may have lower mean PI cost yet a worse p99 interactive experience.

For an N64 first prototype, a *tiny* top-1 MoE with resident shared trunk and ROM-paged specialist FFNs is more testable than a deep many-expert network. Estimate routing predictability before investing in expensive expert specialization.

### 4.3 Looped/parameter-tied recurrent core

For $K$ *physical* blocks reused $R$ times, effective depth is $K R$ but distinct block parameters remain $K N_{\mathrm{block}}$:

$$
h^{(r+1)}=F_{\theta,b}(h^{(r)},x,r),\quad r=0,\ldots,R-1.
$$

**Why this changes optimal precision:** in a dense streamed stack each new layer requires a distinct set of weight bytes. In a resident looped core, reducing precision may allow an additional physical block or larger width *without any per-token PI transfer*. However, if an INT4 version already fits resident RAM, compressing it to 2-bit may gain *nothing* in PI time and can lose quality, unless freed space improves width/embedding/KV and the 2-bit kernel also improves compute. Thus **the optimum can shift upward to 4-bit when model weights already fit resident memory**, while a streamed model has stronger pressure toward 2/ternary.

Looping amplifies some kinds of quantization error. Linearize the repeated block around the FP trajectory:

$$
\delta h_{r+1}\approx J_r\,\delta h_r+\epsilon_{b,r},\quad
\delta h_R\approx\sum_{r=0}^{R-1}\left(\prod_{j=r+1}^{R-1}J_j\right)\epsilon_{b,r}.
$$

When the *same quantized weights* are reused, the error terms $\epsilon_{b,r}$ can be **correlated**, not fresh independent roundoff. If local Jacobian singular values exceed one, fixed quantization bias can accumulate or amplify across loops. Under a loose norm upper bound with $\|J_r\|\le\rho$ and $\|\epsilon_{b,r}\|\le e_b$:

$$
\|\delta h_R\|\ \le\ e_b \sum_{j=0}^{R-1}\rho^j
=\begin{cases}e_b (1-\rho^R)/(1-\rho),&\rho\neq1\\R e_b,&\rho=1.\end{cases}
$$

This is **a theoretical sensitivity bound**, not a predicted Tensor64 degradation. Residual scaling, layer normalization, per-pass embeddings/gates, and loop-aware QAT can greatly change the trajectory. The key experiment is *jointly* training and evaluating the **unrolled repeated quantized block**, not quantizing a pretrained single-pass block and assuming repeated use is benign.

Suggested resident candidate: the repository's proposed **3 physical layers × 4 recurrent passes, $d=512$, compact FFN**, with ~6.7M core parameters reported at ~3.34 MB INT4, plus separate compressed vocab/head and runtime budgets. The published local figures are **design estimates**, not a validated packed whole-model image or measured tok/s; verify every tensor. Use an INT3/ternary variant only if freeing resident RAM produces a measurable model-quality, context-capacity, or latency improvement.

### 4.4 Architecture-by-precision decision matrix

| Architecture | First trustworthy baseline | Main low-bit challenger | Dominant risk | What lower precision buys |
|---|---|---|---|---|
| Dense full-depth, cartridge streamed | W4A8 QAT | W2A8 and ternary A8 | PI bandwidth, decoder overhead, syntax accuracy | More unique weights/ROM byte, fewer transfer bytes/token |
| Tiny MoE, shared trunk resident | Shared W4/8; experts W4 | Experts W2/ternary mixed | Poor routing balance, expert misses, p99 stalls | More experts/storage byte, cheaper cold expert loads |
| Looped fully resident core | W4A8 or mixed | W3/W2/ternary with enlarged core | Recurrent quantization error and compute repetitions | Possibly more width/layers in RAM; **not automatically less PI traffic** |

The **frontier is architecture-specific**: optimize $(a,b)$ jointly, not $b$ with a fixed $a$ followed by an unrelated architecture search.

---

## 5. Gradient-estimator mathematics for the sub-100M regime

### 5.1 Weight quantizers and STE

For a simple symmetric signed integer quantizer with step $s>0$, clipping integer range $[-Q,Q]$:

$$
q_s(w)=s\,\operatorname{clip}\left(\operatorname{round}(w/s),-Q,Q\right).
$$

The exact derivative $\partial q_s/\partial w$ is **zero almost everywhere** and undefined at bin boundaries. Backpropagating through the physical forward quantizer naively cannot optimize shadow weights. A clipped straight-through estimator (STE) instead chooses the **surrogate** Jacobian

$$
J_{\rm STE}(w)=\mathbf1\{|w|<s(Q+\tfrac12)\},\qquad
\hat g_w=g_q\,J_{\rm STE}(w),\quad
g_q=\frac{\partial\ell}{\partial q}.
$$

Unclipped identity STE uses $J_{\rm STE}=1$ throughout. Both are *biased coarse gradients*; they are **not** derivatives of the piecewise-constant quantized loss. Yin et al. [25] rigorously show that for a specific small activation-quantized network and suitable STE, the expected coarse gradient can be positively aligned with the population gradient; they also show poor STE choices can be unstable. **That proof does not establish an unbiased or universally optimal STE for 20M-parameter language models.**

For ternary weights using thresholds $\pm\delta$ and scale $s$,

$$
q_{\rm tern}(w)=s\big[\mathbf1(w>\delta)-\mathbf1(w<-\delta)\big].
$$

Actual BitNet implementations usually normalize by a group statistic (e.g. AbsMean) then round/clip, often with per-token AbsMax for INT8 activations [2]. Group-scale gradients and constraints must be specified; a mathematically tidy threshold quantizer is a reference abstraction, **not** a claim of exact BitNet kernel equivalence.

### 5.2 Variance cannot be attributed to deterministic STE alone

**Crucial distinction:** if the weights, batch, quantization thresholds, and STE rule are fixed, the STE backward pass is deterministic. STE itself does not inject stochastic variance. The observed variability comes from minibatch sampling, stochastic rounding/quantization if used, dropout, randomized data order, and optimization dynamics.

Let random minibatch $X$ induce a per-example surrogate gradient $Z(X)=g_q(X)J_{\rm STE}(w,X)$; with $m$ independent examples,

$$
\mathbb E[\hat g]=\mathbb E[Z],\qquad
\operatorname{Var}(\hat g)=\frac{\operatorname{Var}[Z]}{m},
\qquad
\operatorname{MSE}(\hat g,g^*)=
\big(\mathbb E\hat g-g^*\big)^2+\operatorname{Var}(\hat g).
$$

Here $g^*$ needs an explicit reference: e.g. gradient of an expected stochastic-quantized objective, of a *smoothed* objective, or of the FP model objective. **There is no conventional nonzero exact gradient to compare against for the deterministic discontinuous hard quantizer away from boundaries.** Variance and bias must be evaluated separately, rather than using “STE has high variance” as shorthand for discretization instability.

For a generic scalar example with hard clipping mask $I$ and per-example upstream gradient $G$, $\operatorname{Var}(GI)=\mathbb E[G^2 I^2]-(\mathbb E[GI])^2$. When a small model has fewer redundant channels, a noisy or systematically misaligned gradient may be more consequential to capacity, but **there is no established inverse-$N$ STE variance law** just from being under 100M.

### 5.3 Stochastic rounding: an exact local variance bound

If $w/s=k+p$, integer $k$, fractional $0\le p\le1$, and a stochastic code $Q_w=s(k+B)$ uses $B\sim\mathrm{Bernoulli}(p)$, then (away from saturation)

$$
\mathbb E[Q_w\mid w]=w,\qquad
\operatorname{Var}(Q_w\mid w)=s^2p(1-p)\le s^2/4.
$$

This is **quantizer-output variance**, not automatically the variance of the nonlinear network's parameter-gradient estimator. A local linearization $G(w)\approx G(q)+G'(q)(Q_w-w)$ gives an approximate additional variance $[G'(q)]^2s^2p(1-p)$ if other randomness is held fixed. It breaks down for wide threshold crossings and nonlinear attention. Stochasticity may reduce rounding bias but increase update noise; test it rather than assuming a free improvement.

### 5.4 Smooth surrogate gradients

One tunable *smooth* ternary approximation is

$$
\tilde q_{\tau}(w)=\frac{s}{2}\left[
\tanh\left(\frac{w+\delta}{\tau}\right)+
\tanh\left(\frac{w-\delta}{\tau}\right)\right],
$$

with derivative

$$
J_{\tau}(w)=\frac{s}{2\tau}\left[
\operatorname{sech}^2\left(\frac{w+\delta}{\tau}\right)+
\operatorname{sech}^2\left(\frac{w-\delta}{\tau}\right)\right].
$$

This gives nonzero gradients near the two thresholds and approaches hard ternary as $\tau\to0$, while almost vanishing within distant plateaus. If the **forward** path uses $\tilde q_{\tau}$ it is an ordinary smooth relaxation but suffers a training-to-hard-inference mismatch. If the forward path remains hard and only $J_\tau$ is used backward, it is a **surrogate gradient**, with no guarantee it differentiates a single globally consistent scalar objective.

For fixed $w$ and minibatch-random upstream $G$, the surrogate estimates are $\hat g_{\rm STE}=GJ_{\rm STE}$ and $\hat g_\tau=GJ_\tau$; conditional on fixed $J$:

$$
\operatorname{Var}(\hat g_{\rm STE}\mid w)=J_{\rm STE}^2\operatorname{Var}(G\mid w),\quad
\operatorname{Var}(\hat g_\tau\mid w)=J_\tau^2\operatorname{Var}(G\mid w).
$$

A larger $J_\tau$ **can increase**, not necessarily decrease, absolute gradient variance near thresholds; a smaller derivative often means an overly biased/vanishing update. The relevant criterion is mean-squared error or update alignment with an independently estimated smoothed-objective gradient, plus final model loss and stability, **not minimum raw variance**.

For learned quantization scale $s$, include its estimated gradient, account for $\partial q/\partial s$ or a surrogate thereof, and normalize it by group size (LSQ-style) [26]. The chosen clipping/range policy can matter as much as the nominal code width [4].

### 5.5 Shared recurrent weights and MoE create additional gradient statistics

For a shared weight traversed $R$ times, its backpropagated estimator is $\hat g=\sum_{r=1}^{R}g_r$. Consequently

$$
\operatorname{Var}(\hat g)=
\sum_r\operatorname{Var}(g_r)+2\sum_{r<u}\operatorname{Cov}(g_r,g_u).
$$

If pass contributions correlate positively, growth can approach $R^2$ rather than $R$; if they cancel, the effect can be smaller. This follows from elementary covariance algebra and **does not claim Tensor64 has measured these correlations**. Log per-pass cosine similarity and gradient norm during looped QAT.

For an MoE expert $e$ activated on $n_e$ *effective* training examples, its sample-mean gradient variance scales approximately $\sigma_e^2/n_e$ under independent samples. Router imbalance means that two equally sized experts may see radically different gradient noise and have different quantization sensitivity. Monitor tokens per expert, gradient signal-to-noise, and the fraction of dead or saturated ternary weights rather than treating $N_{\rm stored}$ as equally trained capacity.

### 5.6 Proposed low-bit optimization diagnostics

Per layer and selected steps record: zero/+/- ternary fractions; quantization threshold crossings per 1k updates; scale distribution and clipping fraction; batch-gradient variance versus bias/alignment; actual loss spikes; cosine between FP-reference and surrogate gradients; entropy and KL of token distributions; activation max/outlier rates; and, for loops, passwise hidden-state drift and gradient covariance. Use the same microbatch sizes to make variance comparisons meaningful. **Train FP shadow weights on the Mac Pro/WRX80**; the Nintendo 64 only needs quantized inference.

### 5.7 Which estimator should actually run first?

| Host-training rule (all with actual low-bit **forward** weights) | Strength | Micro-model failure mode | Decision |
|---|---|---|---|
| **Identity/clipped STE + statically calibrated AbsMean** | Fewest knobs; direct BitNet-style scratch reference | Weight-code freezing, sensitive clipping, early PPL gap | **P0 control**, including signed-zero occupancy |
| **Clipped STE + trainable per-channel/per-group scale (LSQ-style)** | Adapts code spacing and saturated tails | Small groups/noisy scale gradients, runaway range, extra metadata | **P1** for W2/W3/W4 and ternary scale variants |
| **Smooth bounded backward surrogate; hard forward quantizer** | Nonzero/graded threshold updates, potential stability improvement (StableQAT [27]) | Biased updates and vanishing tails as temperature tightens | **P2** after P0/P1 establish plateaus |
| **WinQ-style periodic grid projection/noise [28]** | May escape flat low-bit optimization plateaus | Resets can perturb native learning from step zero | **Conditional rescue**, not a default |
| **Learned Jacobian surrogate [29]** | Data-adaptive correction of local gradient mismatch | Calibration/optimizer state cost; unvalidated scratch transfer | **Research-only** unless simpler methods fail |

For LSQ with `v=w/s`, `k=clip(round(v),q_min,q_max)`, and `q_s(w)=s k`, an illustrative STE approximation to the scale derivative is `∂q_s/∂s ≈ k-v` for unclipped values, and `q_min` or `q_max` at the corresponding clipped ends. The common scale-gradient normalization is proportional to `1/sqrt(n q_max)` (with a convention appropriate to signed ranges). This is **not** an unbiased derivative of rounding; log scale trends, clip rates and exact output-code histograms. Every candidate should retain BF16/FP32 shadow weights and optimizer state during *host* pretraining; the low bitwidth constraint is on the **quantized forward graph and final deployed image**, not the transient Adam state.

To separate estimator quality from raw optimizer tuning, run matched-seed matched-token `P0: STE`, `P1: STE+learned-scale`, and `P2: smooth-surrogate+same-scale` tests at W2 and ternary; track (a) first 10% of training loss, (b) held-out final NLL, (c) seeds with irreversible plateaus, (d) optimization FLOPs/time, and (e) packed scale bytes. Promote P2 only on a measured improvement. In the presence of sparse experts repeat the analysis conditional on expert visit count; for recurrent cores, include correlated cross-pass gradients from §5.5.

---

## 6. Actionable Tensor64 implementation plan

### 6.1 Three physical regimes to benchmark separately

**Regime A: fully resident core.** A *whole deployable candidate* (all necessary shared weights, embeddings/head, scales, buffers, and state) fits within its allocated RDRAM, with no parameter PI traffic after initialization. This has the cleanest latency behavior. INT4 deserves a strong preference unless a lower-bit alternative uses freed memory to improve quality/throughput or reduce compute. For $d=512$ and a compact factorized head, pursue the already proposed 3×4 tied recurrent candidate, then a 2/3-bit widened version trained independently. If the head, KV, or framebuffer push it past 8 MiB, it is **not** resident even if the core alone fits.

**Regime B: full or partial stream each token.** The data-plane must sustain repeated PI→RDRAM→SP DMA reads and decode. Use 20M, 30M, and 50M unique-weight dense candidates, alongside 4-bit, 3-bit, 2-bit, and native ternary. The relevant target is **seconds/token at a target perplexity/grammar score**, not params/MB in isolation. Resident cache a sensitive layer or embeddings if cheaper than further quantizing it.

**Regime C: conditional cartridge memory.** A compact shared trunk and routing code remain resident; experts or frozen engram tables occupy additional ROM. Measure actual *bytes transferred per token*, expert/retrieval misses, and overlap, rather than counting every stored MoE or memory-table parameter as if it were compute-active. Existing local [Engram research](2026-10-10_engram_retrieval_slm.md) has an independent two-tier lookup hypothesis with no physical no-stall proof.

These regimes should be allowed on a common Pareto plot but **not** collapsed into a single “bits per parameter” headline. A 100M model with 2 bits/weight fits the 64 MB ROM in principle, but may execute much more slowly than an 8M INT4 resident tied core.

### 6.2 Hardware-compatible storage policies

| Format | Payload | Decoder/system tradeoff | Initial recommendation |
|---|---|---|---|
| Tensor64 existing INT4 tile | 2 weights/byte + per-tile metadata | Mature baseline; vector unpack and accumulation still required | **P0 baseline** |
| INT3 | 8 weights/3 bytes ideally; alignment/group overhead | Cross-byte unpack; potential expensive RSP bit manipulation | **Quality frontier control**, choose RSP-friendly fixed-size tiles |
| Uniform INT2 | 4 weights/byte, with symmetric 4-level codebook and scale | Simple bit shifts/masks; more complex scalar product than add/sub/skip | **P1 primary extreme low-bit** |
| Ternary fixed-2b | 4 ternary weights/byte; one of four patterns unused | Simple direct extraction and zero detection | **First native ternary kernel control** |
| Ternary base-3 | 5 ternary weights/byte = 1.6 physical b/w | Division/modulo or table-driven decoding; alignment may affect SIMD | **Compression challenger; validate real decode throughput** |
| FP8/INT8 exception | 1 byte/weight or scalar/activation | Higher memory, often cheaper to handle accurately | **Routers, sensitive matrices, scales/head** |
| FP16 exception | 2 bytes/weight | Expensive resident budget | **Very small tensors only** |

For binary/ternary multiplication-free notation, the desired mathematical dot product is

$$
y_j = s_j\left(\sum_{i:w_{ji}=+1}x_i-\sum_{i:w_{ji}=-1}x_i\right).
$$

The RSP does not have unlimited flexible predication: VMRG consumes vector-compare VCC state and VADD/VSUB saturate signed 16-bit lanes. Use bounded accumulation tiles, a verified wider reduction, and compare both **fixed-2b** and **five-trits/byte** kernels at matched output accuracy. The local [ternary SIMD research](2026-10-10_bitnet_ternary_simd.md) proposes a conservative 128-element inner tile; it is a starting point, not a demonstrated best kernel.

**Packaging discipline:** scales are physically stored and counted; per-tile channel/tensor alignment is counted; emb/head exceptions and tokenizer assets are counted; memory decompression buffers and page-size alignment are counted. Lossless cartridge zstd compression, if attempted, must be evaluated as **decompressed bytes/token and CPU decompression time**, not merely compressed ROM occupancy. The 64 MB *storage limit* and 4 MB *resident limit* constrain different resources.

### 6.3 Reference reproducible budget calculator (host only)

The following is **budget-estimation pseudocode**, not a verified Tensor64 packing implementation:

~~~python
from math import ceil

ROM_LIMIT = 64_000_000
RESIDENT_WEIGHT_WINDOW = 4_000_000
RDRAM_TOTAL = 8 * 1024 * 1024
PI_BYTES_PER_SECOND = 11.982e6  # previously measured, check target profile

def packed_bytes(n_weights, fmt, groups=None, scale_bytes_per_group=0,
                 alignment=1):
    if fmt == "ternary_base3":
        payload = ceil(n_weights / 5)            # 5 trits/byte
    elif fmt == "ternary_2bit" or fmt == "int2":
        payload = ceil(n_weights / 4)
    elif fmt == "int3":
        payload = ceil(3 * n_weights / 8)
    elif fmt == "int4":
        payload = ceil(n_weights / 2)
    elif fmt == "int8":
        payload = n_weights
    elif fmt == "fp16":
        payload = 2 * n_weights
    else:
        raise ValueError(fmt)
    metadata = (groups or 0) * scale_bytes_per_group
    total = payload + metadata
    return ceil(total / alignment) * alignment

def assess(tensors, code_bytes, tokenizer_bytes,
           runtime_rdram_bytes, kv_bytes, dma_bytes):
    # tensors: list of dicts with bytes, residency and per-token stream flag.
    rom = sum(t["bytes"] for t in tensors) + code_bytes + tokenizer_bytes
    resident = sum(t["bytes"] for t in tensors if t["resident"])
    streamed = sum(t["bytes"] for t in tensors if t["stream_every_token"])
    rdram = resident + runtime_rdram_bytes + kv_bytes + dma_bytes
    return {
        "rom_bytes": rom,
        "rom_ok": rom <= ROM_LIMIT,
        "resident_weight_bytes": resident,
        "resident_window_ok": resident <= RESIDENT_WEIGHT_WINDOW,
        "rdram_bytes": rdram,
        "rdram_ok": rdram <= RDRAM_TOTAL,
        "pi_lower_bound_s_per_token": streamed / PI_BYTES_PER_SECOND,
    }
~~~

This calculator does **not** count on-demand expert misses, memory-bank fetches, actual concurrent DMA arbitration, binary codebooks, tensor-specific unpack scratch, or activation lifetimes unless supplied explicitly. Integrate the canonical Tensor64 allocator/manifest and physical telemetry before treating its outputs as acceptance evidence.

### 6.4 Pretraining methods to compare

Choose one tokenizer (4,096 byte-fallback BPE as a primary candidate), one deduplicated train corpus, and a *separate untouched* validation/grammar test. Baseline setup: autoregressive causal loss, matched context, matched token sequence, FP32/BF16 shadow weights/optimizer on host, and deployment-accurate quantization in forward. Keep hidden-state/KV quantization separately configurable.

**Track S0, full-precision scratch control only:** train FP16/BF16 to the target total compute, using exactly the shared tokenizer, corpus, topology, evaluation and held-out split. Report its learning curve and model-wide training FLOPs. **Do not include post-training-only quantized checkpoints as competitors in the precision frontier**: they answer a different question from this report's explicit native-discrete/QAT-from-initialization scope.

**Track S1, staged FP→QAT (separate transfer/optimization comparator, excluded from the native-only Pareto cohort):** start from the *same randomly initialized* model family as S0; perform FP training for fraction $1-f$, then QAT at the selected format for $f$. Sweep $f\in\{0.1,0.25,0.5\}$ first, extending to 0.75 where the best result pushes that boundary. Use WSD or documented warmup/cooldown schedules; hold *total token and FLOP budgets* fixed when comparing allocation fractions. Importantly, a 2025 ParetoQ result favors roughly 10% QAT for its studied settings [4], while the 2026 compute-optimal study finds $f^*$ **changes with tokens/parameter-byte** [5]. We should not assert either value is universally optimal.

**Track S2, native low-bit from step zero (PRIMARY experimental cohort):** random FP shadow initialization, low-bit forward quantizers throughout pretraining, with BitLinear's ternary recipe and improved learned range alternatives. Sweep group width, scale training, clipped STE vs smooth surrogate, and two or three learning rates; do not default to a learning rate borrowed from a 2B model. At 10M–50M, allocate explicit tuning budget, since Nielsen and Schneider-Kamp found different hyperparameter behavior from large-model recipes [3].

**Track S3, optional teacher-assisted:** FP teacher trained on the same allowed corpus provides soft-token KL or feature matching, combined with the ordinary causal objective. Label as **distilled**, not pure scratch training. This can be useful for a deployable final model but must not silently contaminate the scientific comparison of scratch QAT methods.

A minimal QAT step:

~~~python
# Pseudocode: modern accelerator host training, NOT executable N64 code.
for batch in common_dataloader:
    for module in quantized_modules:
        # Save differentiable shadow weights in BF16/FP32.
        module.forward_weights = fake_quantize(
            module.shadow_weights,
            format=module.format, scales=module.learned_or_stat_scales,
            estimator=module.surrogate)
    logits = model(batch.tokens, act_quant="int8",
                   kv_quant=chosen_kv_format)
    loss = cross_entropy(logits, batch.next_tokens)
    if teacher_is_enabled:
        loss += lambda_kl * kl_div(student=logits, teacher=teacher_logits)
    loss.backward()       # STE or selected surrogate, shadow parameters updated
    optimizer.step()
    optimizer.zero_grad()
    # Regularly export actual packed inference bytes, never only fake-quant tensors.
~~~

The scaled forward and backward implementations must be numerically tested against a high-precision host reference before consuming significant training compute. Native BitNet may have specific sublayer norms, activation quantization, and initializer; a fair experiment includes both (i) a **BitNet-native architecture**, and (ii) a **same-topology quantizer ablation**. Otherwise a quality gain could come from different normalization or feed-forward nonlinearity rather than bit precision itself.

### 6.5 Controlled evaluation matrix, without an uncontrolled combinatorial explosion

**Phase E0: kernel and export contract (no training).** Verify INT4, INT3, INT2, ternary-2b, and ternary-5trit exact packing/unpacking, tile tail lengths, invalid codes, endian details, alignment, per-group scaling, accumulator saturation, and bit-exactness against a host oracle. Record bytes, CPU/RSP cycles, PI/SP DMA occupancy, and steady-state model loading. Use **synthetic matrices and activations**, not a fake language-model quality claim. Treat per-kernel output error and speed separately.

**Phase E1: matched-topology feasibility sweep.** Train the same 10M–12M dense model at FP16 control, W4A8, W3A8, W2A8 and ternary A8, with both S1 and S2 for low-bit arms, at least 3 seeds per finalist (early screens may use one seed). Fixed tokenizer, training tokens, context, and architecture. Isolate effects of precision on convergence and syntax.

**Phase E2: matched-ROM-byte search.** Fit model configurations to target **4 MB**, **8 MB**, **16 MB**, and **32 MB** *total model image budgets* with exact metadata. For each target compare at least a dense INT4, dense INT3, dense INT2, and native ternary. Also carry a 64 MB limit but be explicit that 10M–100M models leave some ROM unused. A useful initial grid is unique $N\in\{8,12,16,20,30,50\}$ million, with only *feasible byte-matched pairs* trained to convergence. Include 100M only for selected streamed/MoE arms, not an expensive first-round full grid.

**Phase E3: matched-FLOP search.** For each shortlisted $(a,b,N)$ and shared training compute $C$, set token count to the realized FLOP meter rather than $6ND$ if architecture is sparse or looped. Construct learning curves at 25%, 50%, and 100% budget and measure both *best checkpoint* and *final checkpoint*. This prevents “the wider 2-bit model saw twice as much compute” from masquerading as bit-depth superiority.

**Phase E4: architecture interaction.** Fix a 3×4 shared-core model and compare native W4 versus W3/W2/ternary, preferably with at least one widened low-bit model that fills the same resident window. Compare with a dense 20M or 30M streamed model and a small top-1 MoE with measured expert residency/misses. Test recurrent depth $R=1,2,3,4$ and both final-pass-only vs passwise auxiliary loss if architecture supports it. Hold effective context and tokenizer fixed.

**Phase E5: physical N64 acceptance.** Export the chosen finalists; measure verified end-to-end generation on physical console (after warm-up, identical prompt, same context, fixed sampler); collect median and p95 **wall seconds/token**, PI bytes and stall ratio, SP-DMA/RSP/CPU occupancy, RDRAM peak, packed ROM bytes, and output numerical agreement with the host fixed-point reference. Set physically meaningful run lengths long enough to expose head/attention/context effects, not only a single 64-token steady-state burst. The existing N64 physical benchmarking and contention discipline controls measurement provenance.

#### Example reproducible run manifest

~~~yaml
run_id: t64-bitwidth-e2-dense-n20m-ternary-seed1
task: causal-lm-next-token
architecture_id: dense-v1
unique_parameter_count: 20000000
tokenizer_id: bpe4096-byte-fallback-v1
train_corpus_hash: REQUIRED
validation_corpus_hash: REQUIRED
train_tokens: REQUIRED
train_flops_measured: REQUIRED
precision:
  weights:
    backbone: ternary_5trit_per_byte
    embeddings: int8
    norm: fp16
    output_head: int8
  activations: int8
  kv: int8
  scale_group_size: 512
quantization_training:
  method: scratch_bitlinear
  fp_phase_fraction: 0.0
  estimator: clipped_ste
  master_weight_dtype: bf16
  seed: 1
deployment:
  rom_image_bytes: MEASURE
  resident_weight_bytes: MEASURE
  peak_rdram_bytes: MEASURE
  pi_bytes_per_token: MEASURE
  rsp_cycles_per_token: MEASURE
metrics:
  val_nll_nats_per_token: MEASURE
  blimp_overall_and_categories: MEASURE
  physical_tokens_per_second: MEASURE
evidence:
  source_commit: REQUIRED
  hardware_profile_hash: REQUIRED
  packing_oracle_hash: REQUIRED
~~~

This is a **proposed reporting schema**, not an assertion that existing Tensor64 tooling accepts these exact fields. Names and values should be migrated into the repository's canonical eval manifests rather than spawning an incompatible parallel evaluator.

### 6.6 Statistics and decision gates

For every serious comparison: repeat at least **three seeds**; bootstrap held-out document/sample differences (and report **95% confidence intervals**), use the same held-out corpus, give all 67 BLiMP suite scores rather than only a mean, and preserve paired per-sample outputs for later audit. Physical timing: collect multiple complete runs, include median/p95 and environmental state, and tag **physical**, **host**, **simulation**, and **analytic bound** separately.

The following thresholds are *proposed Tensor64 engineering gates*, **not scientific universals**:

1. A lower-bit candidate is a **quality non-inferiority finalist** if held-out NLL is within **0.03 nats/token** of the best same-byte INT4 control (with uncertainty interval), BLiMP overall is within **2 percentage points**, and no high-priority grammar category collapses by **more than 5 points** without further investigation.
2. It is a **throughput win** if median measured physical tok/s is at least **10% higher** and p95 latency is not worse by more than 10% at a matched context; otherwise its packed byte advantage is insufficient to justify switching the implementation.
3. It is **resident** only if total measured RDRAM high-water mark is within 8 MiB **including** code/runtime, stack, buffers, head and KV, and if steady-state PI model bytes per token are zero within telemetry uncertainty.
4. It is a **new precision Pareto point** only if, with reasonable uncertainty, no evaluated point is at least as good simultaneously in quality, measured latency, ROM and RAM, and training cost. Report a separate frontier when the data/compute constraint is different.

A stricter optional service target is the project's owner-level **1–2 tok/s with the highest attainable quality** [local owner requirements], but treat “>1 tok/s” as a service threshold, not a replacement for objective quality evaluation.

### 6.7 Stop conditions and prioritization

- **Stop lower-bit training, not literature analysis,** if export/host-N64 equivalence or saturation diagnostics are broken; fixing data plane correctness comes first.
- **Do not promote 1.6-bit storage** merely for better compression when 2-bit ternary packing runs faster under the same end-to-end output quality. It may still be useful for ROM-based experts/retrieval assets where bandwidth is dominant.
- **Do not spend the entire 64 MB on unique dense weights** while an unmeasured recurrent alternative could fit 4 MB; validate the resident candidate early.
- **Do not equate lower learned perplexity with a human-quality chatbot.** At 10M–50M syntax, facts, coherent completion, and instruction compliance need separate probes.
- Keep historical Falcon-H1-90M as a reference/oracle workload only. The current project explicitly prioritizes N64-native architecture quality and physical hardware co-design, not preserving Falcon token output.

### 6.8 Recommended sequence of small repository increments

**M1 (analysis-only):** freeze candidate tensor inventory and exact serialized-byte bill-of-materials for current INT4 model, including head, scales, tokenizer, code, and resident staging.
**H1 (independent hardware):** synthetic RSP INT2 and fixed-2b ternary decode kernels with oracle checks and physical performance vs existing INT4.
**H2:** measure five-trits/byte decode and address/prefetch penalties; report when entropy-dense packing actually wins.
**M2:** pilot 10–12M FP16/W4/W3/W2/ternary matched-token training, validate reproducibility.
**M3:** staged-vs-native QAT and three-seed grammar evaluations for winners.
**M4/C1:** matched-byte, matched-FLOP 20M–50M dense configurations with quality-runtime Pareto fit.
**M5/C2:** repeat in the proposed fully resident 3×4 loop and a small streamed expert system.
**C3:** hardware-in-the-loop acceptance and frontier selection with held-out model/simulator predictions.

Maintain a short execution cursor with **completed, evidence source, next action, and blocker** for each increment; small commits to main and frequent pushes follow repository policy. Any agent should be able to stop after a validated substep without invalidating other agents' results.

---

## 7. Conclusions and decision boundaries

The evidence supports **low-bit training as an opportunity, not a mandate**. The strongest direct 6M–48M comparison shows that ternary constraints hurt equal-parameter perplexity substantially, yet additional parameters can often compensate and reduce footprint. The largest studies show a different picture: when low-bit algorithms and staged schedules are well tuned, ternary/2/3-bit models can lie on a strong size–quality frontier. The **disagreement itself** is the reason to experiment at Tensor64's actual small scale, topology, bytes, and hardware.

**Default candidate:** compact **INT4 W4A8 parameter-tied recurrent core**, with compressed/tied/factorized vocabulary, measured whole-image residency, and a dense streamed INT4 quality control.

**High-upside alternative:** **INT2 W2A8**, trained with learned range and staged QAT, with the resulting capacity spent on *more resident or conditional useful parameters* instead of an untestably giant streamed dense network.

**Research frontier:** **native ternary BitNet**, for which 1.6-bit ROM storage and multiply-free RSP math offer compelling bus savings but require both (i) repeatable 10M–50M quality evidence and (ii) a physical decoder/accumulator implementation that realizes the hypothetical arithmetic benefit. A credible 3-bit control guards against mistakenly treating the distinct 2-to-3-bit training transition as a smooth monotonic effect.

**Most important discriminator:** a head-to-head **same total ROM bytes, same effective RDRAM high-water, same training FLOPs, same data/tokenizer, and same N64 wall-clock decode** comparison. Until it exists, claims that “2 bits is optimal” or “ternary definitely beats INT4” should be tagged **hypotheses**.

---

## 8. References and provenance

The numbered references below point to identifiable primary works, peer-reviewed proceedings where available, and associated releases. Publication dates are retained where helpful. Some reported scaling laws are preprints or are fit only on larger models; **no coefficient is treated as universally transferrable to Tensor64**.

[1] **Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., and Wei, F.** (2024). *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*. arXiv:2402.17764. https://arxiv.org/abs/2402.17764

[2] **Wang, H., Ma, S., Ma, L., Wang, L., Wang, W., Dong, L., Huang, S., Wang, H., Xue, J., Wang, R., Wu, Y., and Wei, F.** (2025). *BitNet: 1-bit Pre-training for Large Language Models*. **Journal of Machine Learning Research**, 26(125), 1–29. https://jmlr.org/papers/v26/24-2050.html

[3] **Nielsen, J., and Schneider-Kamp, P.** (2024). *BitNet b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks*. arXiv:2407.09527; DeLTA 2024. **Direct 6M–48M small-language-model experiments and PPL table.** https://arxiv.org/abs/2407.09527

[4] **Liu, Z., Zhao, C., Huang, H., Chen, S., Zhang, J., Zhao, J., Roy, S., Jin, L., Xiong, Y., Shi, Y., Xiao, L., Tian, Y., Soran, B., Krishnamoorthi, R., Blankevoort, T., and Chandra, V.** (2025). *ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization* (also circulated as *ParetoQ: Scaling Laws in Extremely Low-bit LLM Quantization*). **NeurIPS 38**. DOI: 10.52202/085713-3055. https://papers.nips.cc/paper_files/paper/2025/hash/83b17fb3369b1effa97ca5409526b02e-Abstract-Conference.html ; https://arxiv.org/abs/2502.02631

[5] **Dremov, A., Grangier, D., Katharopoulos, A., and Hannun, A.** (2026 revision). *Compute-Optimal Quantization-Aware Training*. arXiv:2509.22935v2. **Models 86M–2.2B; FP-to-QAT compute allocation; memory-optimal bit-width modeling.** https://arxiv.org/abs/2509.22935

[6] **Kumar, T., Ankner, Z., Spector, B. F., Bordelon, B., Muennighoff, N., Paul, M., Pehlevan, C., Ré, C., and Raghunathan, A.** (2024). *Scaling Laws for Precision*. arXiv:2411.04330. https://arxiv.org/abs/2411.04330

[7] **Ouyang, X., Ge, T., Hartvigsen, T., Zhang, Z., Mi, H., and Yu, D.** (2025). *Low-Bit Quantization Favors Undertrained LLMs: Scaling Laws for Quantized LLMs with 100T Training Tokens*. **ACL 2025**, 32338–32348. DOI: 10.18653/v1/2025.acl-long.1555. https://aclanthology.org/2025.acl-long.1555/

[8] **Chen, M., Zhang, C., Liu, J., Zeng, Y., Xue, Z., Liu, Z., Li, Y., Ma, J., Huang, J., Xun, Z., and Luo, P.** (2026). *Scaling Law for Quantization-Aware Training*. **ICML 2026**, Proceedings of Machine Learning Research 306, 18317–18336. https://proceedings.mlr.press/v306/chen26gl.html

[9] **Tensor64 project research** (2026-10-10). *BitNet b1.58, extreme 2-bit quantization, and ternary GEMV on N64 RSP*. Local prior design note, **not an external peer-reviewed source**. [Local document](2026-10-10_bitnet_ternary_simd.md).

[10] **Zhang, W., and Liu, B.** (2026). *pQuant: Towards Effective Low-Bit Language Models via Decoupled Linear Quantization-Aware Training*. **Findings of ACL 2026**, 31334–31351. DOI: 10.18653/v1/2026.findings-acl.1566. https://aclanthology.org/2026.findings-acl.1566/

[11] **Huang, X., Shen, Z., Dong, P., and Cheng, K.-T.** (2023). *Quantization Variation: A New Perspective on Training Transformers with Low-Bit Precision*. arXiv:2307.00331. https://arxiv.org/abs/2307.00331

[12] **Tseng, A., Chee, J., Sun, Q., Kuleshov, V., and De Sa, C.** (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. **ICML 2024**, PMLR 235, 48630–48656. https://proceedings.mlr.press/v235/tseng24a.html

[13] **Egiazarian, V., Panferov, A., Kuznedelev, D., Frantar, E., Babenko, A., and Alistarh, D.** (2024). *Extreme Compression of Large Language Models via Additive Quantization*. **ICML 2024**. arXiv:2401.06118. https://arxiv.org/abs/2401.06118

[14] **Ma, S., Wang, H., Huang, S., Zhang, X., Hu, Y., Song, T., Xia, Y., and Wei, F.** (2025). *BitNet b1.58 2B4T Technical Report*. arXiv:2504.12285. https://arxiv.org/abs/2504.12285 ; released checkpoint: https://huggingface.co/microsoft/bitnet-b1.58-2B-4T

[15] **Meta AI ParetoQ authors.** (2025). *ParetoQ public implementation and MobileLLM-ParetoQ 125M model evaluation table*. **Model-release data, not an independent small-scale scratch-QAT experiment.** https://github.com/facebookresearch/ParetoQ ; https://pytorch.org/blog/paretoq-scaling-laws-in-extremely-low-bit-llm-quantization/

[16] **Chee, J., Cai, Y., Kuleshov, V., and De Sa, C. M.** (2023). *QuIP: 2-Bit Quantization of Large Language Models With Guarantees*. **NeurIPS 36**. https://arxiv.org/abs/2307.13304

[17] **Sun, X., Li, S., Xie, R., Han, W., Wu, K., Yang, Z., Li, Y., Wang, A., Li, S., Xue, J., Cheng, Y., Tao, Y., Kang, Z., Xu, C.-Z., Wang, D., and Jiang, J.** (2025). *Scaling Laws for Floating–Point Quantization Training*. **ICML 2025**, PMLR 267, 57544–57570. https://proceedings.mlr.press/v267/sun25j.html

[18] **Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F., and Bowman, S. R.** (2020). *BLiMP: The Benchmark of Linguistic Minimal Pairs for English*. **Transactions of the ACL**, 8, 377–392. DOI: 10.1162/tacl_a_00321. https://doi.org/10.1162/tacl_a_00321

[19] **Gauthier, J., Hu, J., Wilcox, E., Qian, P., and Levy, R.** (2020). *SyntaxGym: An Online Platform for Targeted Evaluation of Language Models*. **ACL 2020 System Demonstrations**. https://aclanthology.org/2020.acl-demos.10/

[20] **Eldan, R., and Li, Y.** (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759. https://arxiv.org/abs/2305.07759

[21] **Winston, E., and Kolter, J. Z.** (2026). *Learning syntax without semantics: Disentangled tiny language models*. **ICML 2026**, PMLR 306, 135133–135160. https://proceedings.mlr.press/v306/winston26a.html

[22] **Chen, Z., Hu, X., Yang, D., Xu, Z., Chen, X., Yuan, Z., Zhou, S., and Yu, J.** (2025). *MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance*. **ICML 2025**, PMLR 267, 8245–8260. https://proceedings.mlr.press/v267/chen25aa.html

[23] **Duanmu, H., Li, X., Yuan, Z., Zheng, S., Duan, J., Zhang, X., and Lin, D.** (2025). *MxMoE: Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design*. **ICML 2025**, PMLR 267, 14793–14806. https://proceedings.mlr.press/v267/duanmu25a.html

[24] **Chitty-Venkata, K. T., Ye, J., and Emani, M.** (2025). *MoPEQ: Mixture of Mixed Precision Quantized Experts*. **ICCV Workshops 2025**, 4082–4091. https://openaccess.thecvf.com/content/ICCV2025W/BiVision/html/Chitty-Venkata_MoPEQ_Mixture_of_Mixed_Precision_Quantized_Experts_ICCVW_2025_paper.html

[25] **Yin, P., Lyu, J., Zhang, S., Osher, S., Qi, Y., and Xin, J.** (2019). *Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets*. **ICLR 2019**. https://arxiv.org/abs/1903.05662

[26] **Esser, S. K., McKinstry, J. L., Bablani, D., Appuswamy, R., and Modha, D. S.** (2020). *Learned Step Size Quantization*. **ICLR 2020**. https://openreview.net/forum?id=rkgO66VKDS

[27] **Chen, T., Chen, S., Qu, X., Zhao, D., Yan, R., Ko, J., Liang, L., and Cameron, P.** (2026). *StableQAT: Stable Quantization-Aware Training at Ultra-Low Bitwidths*. arXiv:2601.19320. **Smooth bounded discrete-Fourier gradient surrogate; experiments are not 10M scratch pretraining.** https://arxiv.org/abs/2601.19320 ; code: https://github.com/microsoft/StableQAT

[28] **Li, D., Liu, Z., Yi, K., Zhang, Z., Zhao, C., Krishnamoorthi, R., Khaitan, H., Zhang, H. R., and Li, S.** (2026). *WinQ: Accelerating Quantization-Aware Training of Language Models Around Saddle Points*. **ICML 2026**, PMLR 306, 68772–68794. **Optimization/convergence diagnostics and weight-reset/noise methods, primarily pretrained-model QAT.** https://proceedings.mlr.press/v306/li26dr.html ; https://arxiv.org/abs/2605.17471

[29] **Yi, K., Vivekraja, V., Khaitan, H., and Li, S.** (2026). *JacQuant: STE-Free Quantization-Aware Training via Learned Jacobian Surrogates*. arXiv:2605.25469. **Learned local backward surrogate, not established for scratch-trained micro-SLMs.** https://arxiv.org/abs/2605.25469

[30] **Ichikawa, Y., Kashiwamura, S., and Sakata, A.** (2026). *High-Dimensional Learning Dynamics of Quantized Models with Straight-Through Estimator*. **ICML 2026**, PMLR 306, 49452–49484. **Theoretical STE plateau sensitivity to quantizer range, not a trained-LLM precision scaling law.** https://proceedings.mlr.press/v306/ichikawa26a.html

[31] **Wang, H., Yu, X., Zhao, H., Wang, F., and Han, X.** (2026). *LC-QAT: Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization*. **ICML 2026**, PMLR 306, 132007–132020. **Pretrained-init vector QAT, not native-from-step-zero uniform INT2 training.** https://proceedings.mlr.press/v306/wang26kc.html

### Source and limitations register

- **Peer-reviewed direct small language experiments:** [3]. These do not include the required matched-byte INT2/INT3/INT4 N64 frontier or grammar tests.
- **Large pretraining from scratch:** [1,2,14]. Do not infer exact small-scale thresholds.
- **Primarily staged QAT / fine-tuning:** [4,5,15]; [5] was updated in 2026 and extends the earlier ~10% heuristic. These are not all from-zero low-bit studies.
- **PTQ only or chiefly PTQ:** [7,12,13,16]. Historical context only; **excluded from the native-from-scratch frontier and proposed primary model-training experiments**.
- **Different bit family:** [17] floating-point, **not** uniform fixed-point 2-bit weights.
- **Other architecture / optimization sensitivity:** [10,11,22–26]. Recent 2026 gradient/plateau/low-bit QAT [27–31] are optimization-transfer evidence, not the missing from-zero micro-SLM frontier. External relevance is qualitative until a matched Tensor64 experiment is done.
- **Tensor64-specific physical numbers and architectural plans:** [9] and linked project notes. Clearly distinguish previously measured component bandwidth from untested runtime model/packing predictions.

**Open empirical question:** What is the *measured* 10M–50M matched-byte, matched-compute frontier for Tensor64 on physically correct RSP code? Answering that, rather than adopting a 2B-parameter scaling curve by analogy, is the recommended next research stage.
