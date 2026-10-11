# Tensor64 cartridge MoE: 2024–2026 focused research addendum

**Date:** 2026-10-11  
**Status:** literature synthesis + independently recomputed analytic ledgers; **no new trained micro-MoE or measured end-to-end N64 result**  
**Baseline (unchanged):** [2026-10-10_moe_64mb_cartridge_optimization.md](2026-10-10_moe_64mb_cartridge_optimization.md)  
**Scope:** pretraining from random initialization with native/QAT low-bit expert forward passes; flat directly mapped cartridge ROM, not bank switching or SD paging.

This is an ADDENDUM, not a replacement. The baseline contains the primary N64 physical constraints, earlier model ledgers, expert packing, and execution dependency model. This document adds (i) 2026 on-device and load-balancing evidence, (ii) a controlled **matched-capacity, matched-activation expert-granularity experiment**, (iii) a specific syntax-protecting Top-2 architecture with full resource accounting, and (iv) decision gates for native low-bit MoE training.

## Executive decision

1. **First implement a conservative M20-S2-Q4**: 8 layers, hidden width 384, vocabulary 4096 tied, 20 routed experts/layer, 224 SwiGLU intermediate per routed expert, Top-2, INT4 QAT for experts and shared matrices; resident INT8 routers; **two resident width-64 shared FFNs in layers 0 and 7**. It has **46,215,168 counted weights**, **23,967,744 B (22.857 MiB) estimated ROM image**, **3,688,448 B working set at 384-token context**, and **2,093,056 B useful expert PI payload/token**. The shared FFNs are a *new ablation*, not a proven improvement over baseline M20-Q4. Keep baseline M20-Q4 as exact control.
2. **Make the key granularity experiment independent of size**: compare 8×512/Top-1, 16×256/Top-2, 32×128/Top-4, and 64×64/Top-8 (all 8 layers, hidden 384). Each is ~42.5M total weights, ~2.38–2.42 MB streamed/token, active intermediate width 512 per layer, and per-expert assignment probability k/N = 1/8. This is a more meaningful test of DeepSeek-style *segmentation* than holding Top-2 while multiplying the expert count.
3. **Stability:** start with layerwise batch-level load balancing + z-loss; benchmark DeepSeek-V3 **bias-based loss-free load control** and **2026 phi-balancing** against the same seeded data/compute. Do not treat soft routing as a free or exact equivalent to sparse hard inference; do not claim any mechanism eliminates collapse in all tiny-data regimes.
4. **Precision:** start from scratch with INT4 expert QAT while keeping INT4 resident attention/head and INT8 routing constant. Test native INT2 and BitNet-style ternary on the *identical* architecture before increasing expert size to spend the freed bytes. A larger low-bit expert pool may help, but no cited result demonstrates that it actually compensates for INT2/ternary degradation at 10–50M parameters.
5. **Never extrapolate smartphone offload speedups directly to N64 PI.** CoSMoEs' temporal routing loss reduces switching, but the ROM-to-PI read can only be skipped if the relevant per-layer expert remains in RDRAM. Eight layers of two retained ~128-KiB experts would require about 2.09 MB beyond the standard staging allocation, exceeding the current 4.0M-B model-working-set contract.

**Evidence designations:** [L] paper result, [A] analytic consequence under the stated Tensor64 format, [H] falsifiable architecture/training hypothesis, [P] project physical measurement already established in baseline.

## 1. Literature that changes or sharpens the baseline (2024–2026)

| Work | What is established | Scope boundary for Tensor64 |
| --- | --- | --- |
| Dai et al., **DeepSeekMoE**, ACL 2024 [L1] | Segment N experts into mN finer experts, select mK; isolate common shared experts to reduce duplicated generic functions. Demonstrated at 2B+ parameters. | Splitting N without increasing K is **not** the controlled DeepSeek segmentation experiment; common language competence may need an always-on path. |
| Ludziejewski et al., **Scaling Laws for Fine-Grained Mixture of Experts**, ICML 2024 [L2] | Treats expert granularity as its own scaling variable with model size and token count; argues against rigid dense-sized experts. | Fitted regimes and FLOP budgets are not an experimentally calibrated optimum for width-384, 42M models with a PI bus. |
| Muennighoff et al., **OLMoE**, 2024 [L3] | From-scratch, dropless fine-grained experts at 7B total / ~1B active, 64 experts and Top-8, long token exposure and load/z-loss. | Top-8 on 64 gives k/N=1/8 exposure, whereas Top-2 on 64 gives only 1/32. These are materially different training regimes. |
| DeepSeek-AI, **DeepSeek-V3 Technical Report**, 2024/2025 [L4] | Expert-wise bias for Top-K selection, not for weighted gating; stronger quality than sequence-aux-only in reported billion-parameter ablations. Includes a **small complementary sequence-wise aux loss** in actual V3. | Bias-only on small correlated batches has not been validated at micro scale. V3's comparisons were at 15.7B and 228.7B total, not 15.7M. |
| Liu et al., **MobileLLM**, ICML 2024 [L5] | Small-model performance improves with deep/thin backbone, tied embeddings, GQA and sharing. | **MobileLLM is primarily a dense architectural study, not evidence about optimum MoE expert count**. Borrow backbone lessons, not nonexistent MoE results. |
| Wang et al., **Q-Sparse**, 2024 [L6] | Training-time sparsification of **activations** using Top-K and STE; can complement BitNet-style low-bit arithmetic. | **Q-Sparse is not MoE routing or an expert-quantization study**. Q-Sparse's Top-K activations do not establish a 2-bit expert-vs-4-bit expert quality ordering. |
| Wang et al., **BitNet: 1-bit Pre-training**, JMLR 2025 [L7] | From-scratch low-bit pretraining recipe with ternary BitLinear/b1.58 and competitive larger-model results. | Does **not** establish 1.58-bit native sparse experts at 42M, nor guarantee bit-exact efficiency on N64 RSP. |
| Huber et al., **CoSMoEs**, ALVR/ACL 2026 [L8] | Fairer on-device MoE comparisons, weight-decomposed experts, and block-wise expert selection (BlES) to reduce offload switches. Their experiments reach wearable-scale ~377M total (188M active), use 8 experts with Top-2, and are still substantially larger than this design. | Their reported switch/latency savings presume useful expert retention; cannot be subtracted from compulsory N64 PI bytes unless caches survive between tokens **at the same layer**. |
| Chen et al., **phi-Balancing for Mixture-of-Experts Training**, ICML 2026 [L9] | Formulates balancing population expected routing, with convex potential, mirror descent, and EMA-based routing adjustment. Reports improvements over Switch-style and loss-free controls in its experiments. | A particularly relevant training **ablation**, not independently demonstrated to cure every tiny MoE or specialized-domain imbalance. |
| Huber et al. 2026 and CoSMoEs additional ablations [L8] | Increasing activated experts improves quality with diminishing returns; increasing total experts at fixed activated number improves capacity but consumes more peak memory if all resident. | Neither justifies 64×Top-2 as a universal optimum below 50M. |
| 2026 small TinyStories MoE artifact [L10, exploratory] | One publicly described d64, five-layer, 8–128-expert Top-2 sweep reports improving CE as **total model size rises**. | Author-reported model cards, not a peer-reviewed matched-byte result: **do not use as a Pareto optimality claim**. |

**Notable quantitative on-device evidence:** CoSMoEs' wearable experiment reports zero-shot average benchmark scores 39.90 (189M active dense), 43.22 (188M active/377M total MoE), and 43.24 (188M active/377M total weight-decomposed MoE). A different 380M dense model scores 42.91; these are not equal comparisons of both size and compute simultaneously. For BlES, expert replacement metric was **43.82% → 6.55%** and their measured generation speed **15.02 → 23.10 tokens/s** in the reported offloading setup; balancing measure moves **9.60 → 9.67**, with some task-quality regression. These measurements are not physical N64 timings. [L8]

**Notable 2026 training nuance:** DeepSeek-V3 notes 1B-MoE validation losses of 2.258 with sequence-wise aux vs **2.253** with either loss-free bias or **batch-wise aux**; at 3B, **2.085** vs **2.080** for both batch alternatives. This says **the aggregation scope itself matters**, not just whether the balance regularizer has a gradient. On 15.7B MoE, loss-free improved reported Pile-test BPB **0.727 → 0.724**. It cannot resolve the micro-SLM choice without training. [L4]

## 2. A fully controlled expert-granularity sweep under 50M weights

### 2.1 The clean segmentation comparison

Use L=8, hidden d=384, tied vocab V=4096, six 64-dim query heads/two 64-dim KV heads, attention INT4, embeddings INT4, router INT8, expert INT4, 384-token INT8 KV cache. Experts use bias-free three-matrix SwiGLU, 3df weights per expert. **Identical trained initialization strategy, data, sequence schedule, optimizer, token budget, quantization scales and RSP integer format.**

The four variants are precisely the DeepSeek-style *mN, mK, f/m* family with fixed Nf, kf, and k/N. Every split increases routing flexibility but decreases the per-expert width:

| Variant | N experts/layer | f | Top-K | Expert packed B | Total parameters | Model ROM incl. 512KiB reserve | Expert PI B/token | PI-only floor at 11.982 MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G8-1 | 8 | 512 | 1 | 297,472 | 42,491,904 | 21,962,752 B (20.945 MiB) | 2,379,776 | 198.6 ms |
| G16-2 | 16 | 256 | 2 | 149,248 | 42,516,480 | 22,052,864 B (21.031 MiB) | 2,387,968 | 199.3 ms |
| G32-4 | 32 | 128 | 4 | 74,752 | 42,565,632 | 22,134,784 B (21.109 MiB) | 2,392,064 | 199.6 ms |
| G64-8 | 64 | 64 | 8 | 37,888 | 42,663,936 | 22,495,232 B (21.453 MiB) | 2,424,832 | 202.4 ms |

**Recalculated [A], not learned/tested results.** Image ROM includes:
- All routed expert bodies, with 64-byte header/expert, 16-bit scale per 8×64 tile, 256-byte matrix/expert alignment.
- 1,589,248 B INT4 packed attention; 786,432 B tied embedding/head.
- L×N×d bytes INT8 router weights.
- 524,288 B code/tokenizer/image reserve.
- Minor router scales/norm/directory headers provisionally rely on the reserve; **these must be itemized by final linker before production**.

The expert allocations are **37.0, 73.0, 145.75 and 290.5 KiB** for G64-8, G32-4, G16-2, and G8-1 respectively. Thus the coarse cases require tiled PI stages smaller than a full expert with the current 2×128-KiB buffers. Do not silently enlarge resident staging.

Mathematically, under equally used experts:

- Routed weights **P_routed = L×N×3df**, nearly constant because Nf=4096.
- Activated SwiGLU intermediate per layer **Kf=512** for all four.
- Expected assignments per expert/layer after T tokens **T×K/N=T/8** for all four. For 2B training tokens this is **250M expected assignments/expert/layer**, before imbalance and correlated samples.
- Total useful PI bytes/token **L×K×S_e**, approximately equal because Kf is constant; small differences are pack/tile/header overhead.
- Distinct nonlinearity basis functions, router combination combinatorics and actual specialization differ, which is what the experiment should measure.

**Crucial subtlety:** identical expected number of routed assignments **does not mean equal effective training information**. Correlated documents, repeated patterns, unequal domain routing and N-dependent diversity can all change the information each expert receives. Report distribution and effective sample size by layer/domain, not just T/8.

This four-arm comparison directly answers whether increasingly fine specialists preserve *factual association memory* at equal weight budget, compute, expected exposure and traffic. It does **not** assume that Top-8 is feasible or quality-positive on 64 narrow width-64 experts: width-64 may lose useful nonlinear expressivity, while Top-1 may underfit conditional mixtures.

### 2.2 A separate, unconfounded Top-2 deployment sweep

For the more economical default, hold Top-2 fixed: baseline M16 (16×224, 37.80M), M20 (20×224, 46.07M), M32-narrow (32×144, 47.28M). Here activated widths and byte transfer **are not equal**, so label these as a real N64 latency-vs-quality frontier, not pure granularity. M32-narrow needs **1,347,584 B/token** but activates only f=288 per layer; M20 needs **2,093,056 B/token** and activates f=448. Some additional M32 fine-graining quality may be lost simply because it has ~36% less active intermediate width.

At a broader ~71M total capacity tier (not sub-50M), compare **8×896/Top-1**, **16×448/Top-2**, **32×224/Top-4**, **64×112/Top-8**. Their active width is 896, and per-expert exposure again is T/8; expect ~4.17–4.19 MB/token expert traffic. This tests whether conclusions from the sub-50M segmentation sweep persist when narrow-expert bottlenecks relax.

### 2.3 What “factual knowledge retention” must mean

A routing-specialization metric alone can be fooled: high entropy and distinct domain experts do not guarantee retained facts. Pre-register:

1. **Held-out factual associations** (entities, relations, attributes), with no duplicated evaluation strings in train; separate long-tail vs frequent facts and unseen compositions. Report exact-match and conditional log loss.
2. **Knowledge interference**: paired fact updates or contradicting domains, evaluated without fine-tuning the model after a training run; report semantic confusion, not only token CE.
3. **Compositional tests**: multi-hop fact combinations and calibrated abstention; distinguish false confident answers from omissions.
4. **Language-control tasks**: grammar agreement, delimiters, repeated-token loops, coreference, short narrative coherency and the existing Tensor64 Falcon reference where applicable.
5. **Route-conditioned analysis**: per-domain (not only aggregate) actual expert loads, expert ablation effect, effective number of experts and accuracy. Avoid declaring a “geography expert” from only a topical token histogram.

Use >1 seed (ideally three), equal tokenizer/data/samples and learning-rate schedule, and report the same checkpoints at matched train tokens **and separately** matched train FLOPs. Early 50M-token training is collapse triage, not a definitive factual-recall ranking.

## 3. Router stability: algorithmic recommendations

### 3.1 Loss-free bias control (DeepSeek-style)

For hidden state h, scores s_i=σ((W_r h)_i), and learned/current balance bias b_i, choose the K indices with largest **s_i+b_i**. Compute the actual selected gate weights from **unbiased s_i**, normalized over the selected set. **Never multiply expert output by s_i+b_i**. During training maintain layer-local counts c_i and target load q=K/N:

    EMA_i ← β EMA_i + (1−β) (c_i / (B K))
    b_i ← clip(b_i + γ sign(1/N−EMA_i), −bmax, +bmax)

This is a Tensor64 **illustrative smoothed/clamped variant**, not a verbatim DeepSeek implementation or a claimed optimal update. DeepSeek's described rule adjusts bias for under-/over-used experts; phi-balancing [L9] gives a principled alternative to minibatch-noise heuristics. Tune γ, β, bmax and update interval experimentally. If a batch contains mixed domains, batch-level control allows specialization without requiring every prompt to dispatch every expert.

Freeze export-time b_i along with router weights, quantify it in the route oracle, and verify that it survives INT8 router quantization. Removing biases only at inference can change Top-K sets and is not equivalent to the trained model. Route values should remain deterministic at equal logits using a documented tie-break.

### 3.2 Three comparator training regimes

| Regime | Why try it | Failure and quality tests |
| --- | --- | --- |
| **A. Layerwise batch-level auxiliary balance + small z-loss** | Cheap, transparent initial reference; avoids the proven pathology where aggregate across layers looks balanced while each layer collapses. [L3, L8] | Tune auxiliary coefficient; over-regularization fights useful expert specialization. Report validation CE and per-domain load. |
| **B. Loss-free Top-K expert-wise bias + logit stability control** | Avoids direct interference gradient and has strong large-scale results [L4]. | No guarantee that bias adaptation will rescue rarely updated tiny experts. Require dead-expert, high-CV and route-margin gates. |
| **C. EMA/population-oriented phi-balancing** | ICML 2026 directly addresses noisy minibatch counts, a particularly relevant issue with 32–64 experts [L9]. | Implement only after verifying the exact published update and testing against A/B at matched tokens; do not improvise a formula and label it phi-balancing. |

**Warmup options (only as ablations):** a brief higher-temperature routing period, temporary small router perturbations, soft Top-K/continuous support during early training, or a dense/soft-teacher phase. A full soft mixture across N experts alters both training FLOPs and the model seen during hard Top-K inference. If used, record the step of conversion to hard Top-K and test resulting quality at equal additional training cost. Never use “soft routing eliminates collapse” as a theorem.

**Dispatch:** use token-choice dropless routing for language model training. An expert-capacity buffer and dropped-token mechanism on GPU is unrelated to single-token RSP inference and changes training behavior. If an expert sees under 1% of uniform expected assignments in the monitoring window (baseline alert threshold), do not pronounce it dead without inspecting domain distribution and batch count; flag/retrain the ablation.

### 3.3 What to measure every validation interval

- Layerwise expert selection histogram; CV, Gini, min/max vs uniform, effective expert count exp(H), domain-conditioned load.
- Kth vs (K+1)th router score margin; percentile of fragile route choices under exported INT8/fixed-point router perturbation. For max absolute logit perturbation ε, margins >2ε certify unchanged Top-K selection on that token.
- Fraction of dead or rarely selected experts; token update coverage by domain; quality on top and bottom utilization deciles.
- Gate saturation and overflow; bias drift/clamp hits; gradient norm per expert; route selection changes through early checkpoints and QAT formats.
- Batch-local vs population EMA imbalance separately; record the effective sample size rather than assuming iid token draws.
- If temporal routing experiments are run, mean expert-ID overlap for **consecutive decoded tokens of the same layer** and actual **cache-hit bytes saved**.

## 4. CoSMoEs' temporal offload finding: a useful but dangerous extrapolation

The 2026 CoSMoEs BlES objective trains temporally coherent expert selection using differences in soft routing distributions over adjacent tokens, with a hard switch-count factor [L8]. In ordinary offloaded systems, staying with an expert between tokens can avoid a storage read. This is compelling for Tensor64 **only if RAM can retain it until the same layer in the next token**.

Under current M20 baseline stage buffers, two full experts occupy 2×130,816 = **261,632 B** but the buffers are reused at the *next layer*, so they are not per-layer persistent caches. Saving both selected experts of all eight layers requires **8×2×130,816 = 2,093,056 B** of persistent expert space (before metadata). Baseline M20's full 384-context resident working set is **3,612,672 B**, leaving only **387,328 B** under the strict 4,000,000 B contract. Therefore **full per-layer caching does not fit**. BlES alone cannot cut compulsory expert PI bytes from 2.09MB to 0.35MB per token on this topology.

For uniformly random successive Top-2 sets from N=20, the expected number of overlapping experts in the same layer is K²/N=**0.2 experts**, or 10% of a two-expert selection, if *perfect* per-layer caching were available. Increasing temporal coherence only helps actual cartridge traffic where an expert remains resident. Measure observed conditional reuse and the RDRAM residency policy; no predicted speedup from the CoSMoEs 6× replacement count may be claimed without physical bytes/timing.

**Feasible limited pilot [H]:** reserve up to ~260KiB for two expert bodies of a *single strategically selected layer* (if the application and scratch work set permit), apply BlES only there (or soft penalty on its router), and test total PI bytes/token. Note that a single always-resident expert can suppress only a limited fraction of the eight-layer transfer cost; that fraction is measured, not inferred from route distribution alone. Another route is choosing genuinely smaller expert banks for multiple resident layer slots, but this changes the topology and must be rebudgeted.

The BlES paper also cautions that a balance loss aggregated across layers may appear globally uniform while one expert dominates each layer; therefore every balancing signal must be layer-local or explicitly checked per layer.

## 5. Low-bit from-scratch training: where the extra experts may or may not help

### 5.1 Correctly distinguish three questions

**A. Same model architecture, different precision.** Train M20-Q4, M20-Q2 and M20-Tern *from random initialization* with their deployment quantizers in the forward pass from early training, FP/BF16 optimizer masters permitted. If experts get worse at 2-bit here, adding experts in a second experiment cannot hide it.

**B. Same packed ROM bytes, expand expert pool/width.** If 2-bit makes an expert half as many bytes, hold total packed **expert bank** fixed and increase f or N (or depth, if RAM admits). Recompute active MACs and exact RSP unpack cost. INT2 doubles arithmetic at fixed bytes when f doubles; it does not come with free compute.

**C. Same critical-path latency.** Native RSP ternary decode may replace multiplies with vector additions, but five-trits/byte unpack, deinterleaving and DMEM scratch can cost more than simple nibble decode. Benchmark PI, SP DMA, vector MAC/add, packing and activation nonlinearities together. A nominal “1.58-bit weight” means ~1.585 information bits, while **5 trits/byte requires 1.6 actual packed bits/weight**, with row and scale overhead.

| Expert forward format | Effective code structure | Why it might work | Why it might fail |
| --- | --- | --- | --- |
| **INT4 QAT** | e.g. signed symmetric 15 code values with per-tile scales; INT8 activations | Most stable initial target; good hardware pack and unpack | Costs ~2× bit payload relative to INT2 |
| **INT2 QAT** | Explicit 4-code signed/offset mapping, STE and scale training; one code must represent zero if desired | More width/experts for same bytes | Four levels can underspecify narrow FFN; poor gradients for undertrained experts; larger active MAC count |
| **Ternary b1.58-style QAT** | {-1,0,+1}, absmean weight scale, INT8 per-token absmax activation scale, STE; Tensor64 tile scales are a modification | Multiplication-free vector add/sub/zero masks after unpack; compact pool | 5-trit unpack complexity, per-expert scale drift, router sensitivity, weak tail-expert learning |
| **FP-pretrain then PTQ low-bit** | Quantize full-precision trained model afterward | Diagnostic upper/lower control | **Not** native low-bit pretraining; cannot substitute for A/B/C |

All three formats require exact export calibration and fixed-point host oracle. Keep INT4 attention/tied embeddings and INT8 router unchanged initially so an expert precision failure is attributable. Extreme low-bit expert robustness is **not guaranteed by overparameterization**: a 64-expert Top-2 pool can train only K/N=1/32 of each layer's tokens per expert on average, and the output may change discontinuously if quantization perturbs routing at the next layer. Conversely, well-conditioned domain-specialized experts might tolerate per-expert scale calibration unusually well. Both claims are hypotheses.

**Q-Sparse clarification:** sparse activations [L6] are orthogonal to sparse conditional expert selection. An interesting later combination is Q-Sparse activations inside the selected expert GEMVs plus 2-bit/ternary expert weights, but it must be evaluated as a distinct extra optimization, not counted as published evidence for 2-bit MoE.

### 5.2 Falsification criteria for “lower bit precision wins”

Reject a candidate for the quality-frontier claim if, under matched data/training:
- Held-out CE / bits per byte / factual association accuracy fall outside pre-registered confidence intervals compared with INT4, **even if** its total nominal parameters are larger.
- Hard route stability drops substantially after export; frequency of unstable small-margin tokens rises sharply.
- Low-utilization experts suffer meaningfully worse quality or gradients while aggregate loss hides them.
- Physical RSP+SP/PI pipeline loses decoding throughput, or the candidate's byte packing exceeds flat ROM or resident RDRAM budgets.

The winner should be the Pareto set across **quality**, **actual flat ROM bytes**, **resident bytes**, **end-to-end wall-clock latency**, and **training compute**, not a single perplexity number nor bits per nominal weight.

## 6. Proposed complete default topology: M20-S2-Q4

This is a conservative, falsifiable improvement candidate over the existing M20-Q4 baseline, not a replacement for it.

### 6.1 Layer structure and execution

- Decoder-only 8 physical pre-norm blocks, d=384, 6 query heads ×64, 2 KV heads ×64, RoPE, INT8 KV context 384. Eight independent attention matrices/routers/expert banks.
- Vocab 4096 BPE tokens; **tied** embedding/output head. Attention and tied embedding INT4 resident; RMSNorm scales resident.
- At each block: attention -> residual -> FFN pre-norm -> Top-2 routed SwiGLU with 20 experts each of f=224; unbiased gated mixture -> residual.
- **Layers 0 and 7 additionally** add a width-64 shared SwiGLU branch with fixed contribution, trained from scratch, **resident INT4**. Train/compare without the branch. If the shared branch weakens syntax or changes scaling adversely, remove it. Fixed mixing scale learned/validated on host; include its export metadata in reserve.
- Routed bodies are contiguous in ROM. Router weights INT8 in RDRAM, INT32 dot accumulation, quantized logits/gates with frozen selection bias and deterministic tie-break. Use exact routing only; optional speculated DMA misses must fall back to correct expert.
- Two ~128KiB PI stage buffers in RDRAM reused between experts/layers (no claim of persistent per-layer caching); RSP DMEM tile operations not charged as model-resident full experts. One PI stream and one RSP consumer; schedule against measured PI↔SP/CPU contention DAG.
- For quality test, compare no shared branch, shared on layers 0/7 only, and two dense-FFN-replacement layers; do not change all three simultaneously.

### 6.2 Verifiable analytic parameter/byte ledger

Baseline format: routed expert parameter count 3×384×224 = **258,048/expert**; exact packed allocation **130,816 B/expert** under the documented 8×64 scales and alignment.

| Item | Counted weights | ROM bytes | Resident RDRAM B | Per-token routed PI B |
| --- | ---: | ---: | ---: | ---: |
| Routed SwiGLU, 8×20×f224 INT4 | 41,287,680 | **20,930,560** | 0 | **2,093,056** |
| Attention GQA INT4 | 3,145,728 | **1,589,248** | **1,589,248** | 0 |
| Tied embedding/head V4096×384 INT4 | 1,572,864 | **786,432** | **786,432** | 0 |
| Routers 8×20×384 INT8 | 61,440 | **61,440** | **61,440** | 0 |
| Shared resident SwiGLU f64, layers 0/7 | 147,456 | **75,776** | **75,776** | 0 |
| Code/tokenizer/header/image reserve | — | **524,288** | counted outside model resident | 0 |
| INT8 KV, 8×384 tokens×2×128 | — | 0 | **786,432** | 0 |
| Two 128KiB stages + 64KiB scratch | — | 0 | **327,680** | 0 |
| Two sets of norm scales/layer | — | included in reserve | **12,288** | 0 |
| Scalar/router scale/index/margin allowance | — | included in reserve | **49,152** | 0 |
| **Totals** | **46,215,168** | **23,967,744 B** | **3,688,448 B** | **2,093,056 B** |

The *ROM total* is a planning ledger using the same reserve assumptions as the baseline, not a linked cartridge executable. Final directory, scale, tokenizer and binaries must be reconciled with actual emitted bytes; no double-counting the shared FFNs as separately streamed. Shared f64 branch allocation is 37,888 B each (with same format conventions as expert). Resident headroom under **strict 4,000,000 B** is **311,552 B** at context384. At context512, KV rises by 262,144 B and resident reaches **3,950,592 B**, leaving only **49,408 B**: no hidden extra caches or debug scratch may be assumed.

ROM utilization is about **37.45% of 64,000,000 decimal bytes**, intentionally leaving room for quality ablations, wider vocab, other families or a *separately measured* engram knowledge table. **Unused ROM does not itself improve an MoE.** The source image also meets 64MiB binary window. Physical 11.982 MB/s gives PI-only **174.7 ms/token**, corresponding to 5.72 tokens/s as a *bound*, not an estimate of achieved end-to-end generation. RSP compute, FFN nonlinearities, head logits, DMA scheduling and inter-layer dependencies add time.

### 6.3 Footprint options and constraints

- **Higher factual coverage via larger vocab:** V8192 adds 786,432 B to the resident tied INT4 head and therefore **breaks** M20-S2-Q4's 4.0M-B working-set budget unless context/attention/staging or resident placements are changed. Keep V4096 for direct comparison; make token fragmentation a measured semantic-quality covariate.
- **Resident shared FFNs vs width:** two shared f64 paths cost ~76KiB; sharing every layer would cost ~303KiB more plus overhead, not automatically within a long-context budget. Test both quality benefit and headroom.
- **Expert granularity vs staging:** baseline f224 expert (130,816B) fits one 128KiB stage; coarse f512/f896 experts do not, so implement true subchunk streaming for the matched granularity suite.
- **ROM headroom use:** do not fill it with 64 experts by default. Additional experts consume training exposure and router state; extra corpus variety and better trained shared backbone may beat dormant parameters. An alternate banked 512MB program is a separate experiment and outside this flat-ROM contract.

## 7. Reproducible execution plan and gates

**Gate 0: static architecture and byte ledger.** Programmatically derive expert bytes from matrix shapes and 8×64 scale tiles, check total parameter ledger and caps; write deterministic ROM directory including expert layer/index and validated offsets. Assert current baseline unchanged. No training-result claim.

**Gate 1: small shape/gradient/selection smoke test.** Train all three router regimes on identical 1–10M token shards and one seed, test that STE gradients reach every eligible expert and all intended weights/scale masters update. This is a *mechanical test* only, not a quality test. Record dead/cold experts, route-bias state and quantization overflows.

**Gate 2: controlled micro-quality benchmark.** First run baseline M20-Q4 vs M20-S2-Q4 and the clean G8/G16/G32/G64 granularity family under fixed random seeds and data. Prefer staged 50M, 250M, 1B, 2B+ token checkpoints if feasible. Report CE, BPB, syntax and factual accuracy with bootstrap intervals, per-expert domain load, training FLOPs and wall time. Repeatedly check whether the shared branch specifically protects syntax rather than merely changing parameter count.

**Gate 3: router sweep.** At least three seeds for the best two topologies: A=batch-layer auxiliary, B=loss-free bias, C=proper published phi-balancing. Track domain-biased data batches, load/CV, output quality and exported route margin. Include an explicit large-batch vs microbatch ablation: a “loss-free” claim at microscopic effective B may be materially underdetermined.

**Gate 4: precision sweep with all other variables frozen.** Native INT4/INT2/ternary from random initialization, matched tokens and data, same expert topology. Then separate equal-ROM expand-N vs expand-f controls; preserve scale/packing specifications and exact exported forward math.

**Gate 5: physical execution.** First bit-exact INT4 M20 native run. On real N64 measure CP0 cycles, actual bytes moved, PI rate, SP/DMEM stalls, RSP vector throughput, router and head latency, true tokens/s p50/p95. Use established CP0 calibration and canonical PI timing; Ares for control flow, not evidence of physical timings. No PING in timed windows. Distinguish actual streamed bytes from ideal payload; a burst/misalignment penalty is not “free”.

**Gate 6: optional temporal cache pilot.** Only after M20 performance exists, test two-expert persistent cache for one layer with/without BlES and compare actual useful vs speculative/repeated PI bytes. Unchanged Top-K must remain mathematically correct. Stop if moving cached material violates 4MB or reduces inference speed.

### Acceptance decisions

- **Stay with M20-Q4** if M20-S2 adds no significant syntax/factual gain per incremental resource and training variance.
- **Favor G16/G32 fine granularity** only if it wins at matched *42M* ROM/activation/traffic **and** meets route-utilization and low-level RSP timings. A G64 collapse is informative, not an obligation to force 64 experts.
- **Promote low-bit** only on measured overall quality-vs-ROM-vs-PI/RSP Pareto dominance (or a clearly bounded latency/quality trade).
- **Stop and investigate** any physical tape-style invariant analog: N64 PI bandwidth changing unexpectedly from its accepted 11.982 MB/s reference under the same benchmark; avoid “improving” a model by masking a bus regression.

## 8. Independent arithmetic reproducibility

Under baseline scale packing:

    align256(x) = ceil(x/256)*256
    matrix4(m,n) = align256(ceil(m*n/2) + 2*ceil(m/8)*ceil(n/64))
    expert4(d,f) = align256(64 + 2*matrix4(f,d) + matrix4(d,f))
    Ptotal(L,N,d,f,V,dKV) =
        L*N*3*d*f + L*(2*d*d + 2*d*dKV) + V*d + L*N*d

with dKV=128, L=8, d=384, V=4096. Tied vocab/head counted once. ROM(M20-S2) adds 2×expert4(384,64) to the baseline computed image; RAM adds the identical two resident allocations. Numerical invariants:

    assert expert4(384,224) == 130816
    assert expert4(384,64)  == 37888
    assert 8*2*expert4(384,224) == 2093056
    assert 8*20*130816 + 1589248 + 786432 + 8*20*384 + 2*37888 + 524288 == 23967744
    assert 1589248 + 786432 + 8*20*384 + 786432 + 327680 + 12288 + 49152 + 2*37888 == 3688448

Every number in sections 2 and 6 is an **analytic estimate**, no trained quality or physical decode experiment has been performed for this addendum. These exact checks are sufficient to detect transcription errors in the ledger, not to certify linker/model accuracy.

## 9. Bibliography (2024–2026 primary references)

- [L1] Dai, D. et al. (2024). **DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.** ACL 2024, pp. 1280–1297. DOI: 10.18653/v1/2024.acl-long.70. https://aclanthology.org/2024.acl-long.70/
- [L2] Ludziejewski, J. et al. (2024). **Scaling Laws for Fine-Grained Mixture of Experts.** ICML 2024, PMLR 235:33270–33288. https://proceedings.mlr.press/v235/ludziejewski24a.html
- [L3] Muennighoff, N. et al. (2024). **OLMoE: Open Mixture-of-Experts Language Models.** arXiv:2409.02060. https://arxiv.org/abs/2409.02060
- [L4] DeepSeek-AI (2024; updated February 2025). **DeepSeek-V3 Technical Report.** arXiv:2412.19437, especially Sections 2.1.2, 4.5.2–4.5.3. https://arxiv.org/html/2412.19437
- [L5] Liu, Z. et al. (2024). **MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases.** ICML 2024, PMLR 235:32431–32454. https://proceedings.mlr.press/v235/liu24ce.html
- [L6] Wang, H. et al. (2024). **Q-Sparse: All Large Language Models can be Fully Sparsely-Activated.** arXiv:2407.10969. https://arxiv.org/abs/2407.10969
- [L7] Wang, H. et al. (2025). **BitNet: 1-bit Pre-training for Large Language Models.** JMLR 26(125):1–29. https://jmlr.org/papers/v26/24-2050.html
- [L8] Huber, P., Shrivastava, A., Chang, E., Sankar, C., Aly, A. A., and Sagar, A. (2026). **CoSMoEs: Compact Sparse Mixture of Experts.** ALVR at ACL 2026, pp. 46–56. DOI: 10.18653/v1/2026.alvr-main.4. https://aclanthology.org/2026.alvr-main.4/
- [L9] Chen, L., Li, J., Wang, Q., Liao, R., Li, S., Liang, C., Lao, N., and Liu, Q. (2026). **phi-Balancing for Mixture-of-Experts Training.** ICML 2026, PMLR 306:15228–15245. https://proceedings.mlr.press/v306/chen26br.html
- [L10; exploratory/unreviewed] **tlm26 MoE expert scaling family**, model card: d64, 5 layers, fixed Top-2, 8–128 experts, TinyStories. https://huggingface.co/h1matthew/tlm26. Not an independent scientific validation of fixed-byte micro-SLM expert granularity.

## Relationship to the baseline

The baseline remains the source of the original M16/M20/M32 numeric candidates, physical PI calibration and routing execution graph. This addendum intentionally **adds** new 2026 references, a fully controlled ~42M split experiment, concrete two-shared-FFN topology, and the cache-residency correction to temporal offloading extrapolation. It **does not alter** the original document, does not claim a new optimum has been observed, and does not authorize changing the production physical benchmark timing paths.
