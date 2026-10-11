# Looped depth, KV-cache sharing, Engram memory and pre-gated MoE: literature note

Date: 2026-10-11. Scope: primary sources only (arXiv abstract/HTML pages, official repos, conference pages).

Evidence tags used below:

- `[abs]` number or claim appears on the arXiv abstract page (read directly).
- `[body]` number was extracted from the paper's arXiv HTML by a fetch-and-summarize tool. The source URL is primary, but I did not eyeball the table. Spot-check against the PDF before citing externally.
- `UNVERIFIED` could not be confirmed from a primary source, or two fetches disagreed.

Tensor64 reference point (from `docs/HANDOFF_ML_CODESIGN_AND_ARCHITECTURE_2026-10-11.md`): 10k-step TinyStories sweep gave T64-Recurrent-4L-Loop3 (15.5M) PPL 6.79 vs dense 32.4M PPL 6.69; MoE-16Exp-Top2 PPL 6.83; Engram-Hybrid PPL 6.88. Streaming budget ~9.3 MB/token at 1.5 tok/s; microSD 512 B slot read ~0.8 ms (5.3 ms worst case under PI contention).

---

## 1. Looped / recurrent-depth language models

### 1.1 Huginn: Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach
- Geiping, McLeish, Jain, Kirchenbauer, Singh, Bartoldson, Kailkhura, Bhatele, Goldstein. 2025. arXiv preprint. https://arxiv.org/abs/2502.05171
- Prelude/core/coda = (2, 4, 2) layers, 3.5B params, 800B tokens. Core is iterated r times: effective depth 2+4r+2 (132 at r=32). Embedding re-injected at every iteration via a concat adapter. [abs][body]
- Training r sampled from a log-normal Poisson (mean 32, sigma 0.5) with backprop truncated to the last k=8 iterations, independent of r. Stability: sandwich norms (pre/post attention and MLP), scaled init, embedding scale. [body]
- Test-time r=32: ARC-C 38.23, HellaSwag 65.21, MMLU 31.38. HellaSwag saturates near r=8; GSM8K keeps improving to r=32+. [body] GSM8K CoT figure is UNVERIFIED (two fetches gave 34.80/42.08 and 38.13).
- At equal 180B tokens a fixed-depth baseline scored HellaSwag 37.3 vs 48.8 for the recurrent model at r=32. [body]
- KV sharing: a fixed cache budget with k-step cycling (step i reads slot i mod k) had minimal impact (MTBench 5.86 vs 5.63). [body]
- Implication for Tensor64: the (2,4,2) split with a 4-layer core is the same core size we use; adopt prelude/coda unshared layers, per-iteration embedding re-injection and Poisson-sampled loop counts, and expect easy tasks to saturate at about 3-8 loops.

### 1.2 Ouro: Scaling Latent Reasoning via Looped Language Models
- Zhu, Wang, Hua, ... Bengio, Eshraghian (ByteDance Seed et al.). 2025 (v1 2025-10-29, revised 2026-07-01). arXiv preprint. https://arxiv.org/abs/2510.25741
- 1.4B (24 layers) and 2.6B (48 layers), weight-tied across T=4 recurrent steps, 7.7T tokens; 1.4B/2.6B models match up to 12B dense models. [abs]
- Quality vs loops at 1.4B (MMLU): T=1 41.2, T=2 60.4, T=3 66.7, T=4 67.4, T=5 66.6, T=6 65.8. Peak at the trained T=4; extrapolating beyond degrades. Most gain is in the first 3 loops. [body]
- Stability: reduced loops from 8 to 4 to avoid loss spikes and gradient oscillation; sandwich RMSNorm; KL coefficient 0.1 to 0.05; batch 4M to 8M tokens; low LRs (3e-4 to 1e-5). [body]
- Capacity: synthetic Capo task shows about 2 bits/param for looped and non-looped alike; looping adds manipulation, not storage. [abs][body]
- Decode-time KV: caching only the last loop's KV gives 4x less memory at GSM8K 78.85 vs 78.92 (MATH-500 80.4 vs 82.4); first-loop-only collapses (GSM8K 18.7). [body] See contradiction note in section 5.
- Implication for Tensor64: loops add reasoning not facts, so knowledge must come from MoE/Engram; do not train past about 4 loops without stability work, and train at the loop count you will deploy.

### 1.3 MoEUT: Mixture-of-Experts Universal Transformers
- Csordas, Irie, Schmidhuber, Potts, Manning. 2024. NeurIPS 2024. https://arxiv.org/abs/2405.16039
- Shared-layer transformer with MoE FFN and MoE attention (sigma-MoE style). Beats a parameter-matched dense baseline at 44M to 1B: C4 PPL 18.97 to 18.30 (44M), 13.40 to 13.24 (244M), 11.15 to 10.90 (1B). [body]
- Layer-group size G=2 (group of 2 distinct layers repeated, ABAB order) was best at 244M; G=1 (fully shared) clearly worse; AABB much worse than ABAB. [body]
- Peri-LayerNorm (LN only before linears feeding sigmoid/softmax) improved PPL by about 0.3 (44M) and 0.16 (243M) over pre-LN. Memory comparable to dense (9.0 vs 9.2 GB) while naive UT used 25.9 GB; wall clock 1.7x slower with unoptimized kernels. [body]
- Implication for Tensor64: this is the closest published analog (shared layers plus MoE). Try 2 distinct layers x 2 groups in ABAB order rather than 4 distinct layers repeated in AAAA-style sequence, and use peri-LN.

### 1.4 Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA
- Bae, Fisch, Harutyunyan, Ji, Kim, Schuster. 2025. ICLR 2025. https://arxiv.org/abs/2410.20672
- Recursive Gemma 1B (2 blocks, shared across 2 loops, uptrained) reaches 51.7% few-shot vs 38.2% for a same-size model trained from scratch, vs 61.7% for full Gemma 2B. [body]
- Depth-wise LoRA relaxes tying: rank 512 gives 58.4% (about equals full-size 58.6%), rank 256 57.3%, lower ranks drop; truncated-SVD init of LoRA beats zero init by 6.5 points at rank 512. Costs params: Relaxed Gemma 1.6B. [body]
- First-loop exit loses only 4.6 points (52.5 vs 57.3); CDB plus early exit gives about 2-3x hypothetical throughput. [abs][body]
- Stepwise layer selection is the best init for plain recursion; Average init is best for relaxed. [body]
- Implication for Tensor64: LoRA recovers capacity but at ranks that cost real megabytes; at our 7.7 MB budget only very low ranks are affordable (see Hyperloop 1.8 for cheaper alternatives).

### 1.5 Mixture-of-Recursions (MoR)
- Bae, Kim, Bayat, Kim, Ha, Schuster, Fisch, Harutyunyan, Ji, Courville, Yun. 2025 (revised 2025-10-25). arXiv; venue UNVERIFIED. https://arxiv.org/abs/2507.10524
- Shared stack plus per-token routers choose recursion depth; 135M to 1.7B. [abs]
- Middle-Cycle sharing (unshared first and last layer, shared middle block cycled) beat Cycle, Sequence and Middle-Sequence in ablations at 135M/360M. [body] This is the prelude/coda-with-shared-core pattern.
- Iso-FLOP (16.5e18): vanilla 315M NLL 2.7824 / 42.3% few-shot; recursive Nr=2 (167M) 2.8079 / 42.6%; recursive Nr=3 (118M) 2.8466 / 41.5%; MoR expert-choice Nr=3 (118M) 2.7925 / 42.6%. [body] About 2.7x fewer unique params for +0.01 NLL, with routing.
- At 135M MoR underperformed vanilla ("recursive capacity bottleneck"); the gap closed at 360M+. [body]
- Implication for Tensor64: our 15-90M range is at or below the scale where sharing starts to hurt; budget for unshared prelude/coda and do not expect token-level routing to help at the small end.

### 1.6 Less is More: Recursive Reasoning with Tiny Networks (TRM)
- Jolicoeur-Martineau (Samsung SAIL Montreal). 2025. arXiv preprint. https://arxiv.org/abs/2510.04871
- 2-layer single network, 5-7M params, n=6 latent updates x T=3, up to 16 supervision steps; effective depth 42 per supervision step. Sudoku-Extreme 87.4%, Maze-Hard 85.3%, ARC-AGI-1 44.6%, ARC-AGI-2 7.8%. [abs][body]
- Ablation: 2 layers with n=6 (87.4%) beat 4 layers with n=3 (79.5%); the authors attribute "smaller is better" to overfitting on about 1000 examples. [body]
- Implication for Tensor64: puzzle tasks with tiny data, not language modeling; treat as weak evidence that more loops on fewer layers is fine, and do not generalize to LM pretraining.

### 1.7 How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models
- Schwethelm, Rueckert, Kaissis. 2026. arXiv. https://arxiv.org/abs/2604.21106
- Closest published scale to ours: 30.3M to 98.3M params (r=1), prelude 2 + recurrent block (16/r layers) x r + coda 2, r in {1,2,4,8}, about 50x compute range. [body]
- Fitted L = E + A(N_once + r^phi N_rec)^-alpha + B D^-beta with phi = 0.46: a recurrence is worth about half a unique block. [abs]
- Truncated BPTT lowers phi to 0.38; hyper-connections raise phi to 0.65. [abs]
- At r=4 a 410M looped model matches a 580M non-looped model but costs the training compute of a 1B non-looped one. [abs] Unique params fall to 61%, 41%, 31% of r=1 for r=2, 4, 8. [body]
- Derived (my arithmetic, extrapolated): our 4 shared layers x 3 loops has capacity about 4 x 3^0.46 = 6.6 unique-layer equivalents, vs 12 unique layers at 3x the bytes.
- Implication for Tensor64: loops are a good trade when bytes are the scarce resource and FLOPs are not; avoid truncated BPTT (or keep k large) and test hyper-connections.

### 1.8 Parcae: Scaling Laws For Stable Looped Language Models
- Prairie, Novack, Berg-Kirkpatrick, Fu (UCSD, Together AI). 2026-04-14. arXiv. https://arxiv.org/abs/2604.12946
- Models 100M to 1.3B; training recurrence mean 2-12, test-time up to 24. [body]
- Stability: constrain the injection matrix to a negative diagonal with ZOH discretization so spectral radius < 1, LayerNorm on the injected embedding, per-sequence Poisson depth sampling. Removes residual-state blow-up and mid-training loss spikes; robust over LR 2e-4 to 1e-3. [body]
- Test-time loss follows saturating exponential L(T) = L_inf + Z exp(-zT); quality plateaus near the training recurrence. Optimal mean recurrence and tokens scale as power laws (exponents about 0.40 and 0.78). [body]
- 770M Parcae matches a 1.3B Transformer on Core; vs parameter-matched 1.3B Transformer: 4.3-9.2% lower validation PPL. [body]
- Implication for Tensor64: cheapest published stability recipe for small looped LMs; to get inference-time depth scaling train with sampled r around the deployment value, since quality plateaus near the training depth.

### 1.9 Hyperloop Transformers
- Zeitoun, Torroba-Hennigen, Kim. 2026-04-23 (revised 2026-07-02). arXiv. https://arxiv.org/abs/2604.21254
- Begin/middle/end blocks with the middle looped 3x; hyper-connections (n=4 residual streams) applied only at loop boundaries with a diagonal parameterization, plus loop position embeddings; adds about 150-300K params. [abs][body]
- 135.7M Hyperloop 16L PPL 14.40 vs 238M Transformer 14.65; 579.7M PPL 9.65 vs 990.5M 10.19; about 50% fewer params at equal or better PPL. [body]
- Ablations at 136M: 3 loops chosen (2-6 tried, diminishing returns); hyper-connections every loop (14.40) beat every layer (14.45); diagonal beat Sinkhorn (14.59). LoRA rank-32 per loop gave 14.77 PPL with more params (143M vs 136M). [body]
- Holds under INT4 GPTQ (579M: 9.81 vs 10.24 for plain looped). [body]
- Implication for Tensor64: per-loop adapters are better done as loop embeddings plus cheap diagonal gating than as LoRA; check residual-stream memory (n streams x d) which is trivial for single-token decode.

### 1.10 LoopFormer: Elastic-Depth Looped Transformers via Shortcut Modulation
- Jeddi, Ciccone, Taati. 2026. ICLR 2026. https://arxiv.org/abs/2602.11451
- About 1B params, d=2048; (k blocks x L loops) with k in {1,2,3}, L in {8,12,24}. Trains with sampled shorter trajectories S ~ Uniform{1..L-1}, conditions each loop on time and step size, shortcut-consistency loss (lambda 0.1 each). [body]
- Pile PPL: unlooped 24x1 9.49 vs LoopFormer 3x8 10.28 at full budget; 12-loop budget 11.12 and 6-loop budget 14.3 vs dedicated baselines 9.98 and 11.13. Training costs about 1.5x FLOPs. [body]
- Implication for Tensor64: one model that can run 2, 3 or 4 loops costs measurable quality at the shallow end; useful only if we want runtime quality/speed switching.

### 1.11 Counter-evidence and negative results
- CART: Context-Anchored Recurrent Transformer (Capps, 2026-05-31, https://arxiv.org/abs/2606.01495): 36 configs on consumer GPUs; at d=1024 it loses to a parameter-matched dense baseline by 1-2% at stored-parameter parity and about 10% at effective-parameter parity; variable loop depth at inference degrades. LTI gate keeps spectral radius in 0.79-0.83. [abs] Single-author; treat as a caution, not a refutation.
- Loop the Loopies (Gao et al., 2026-07-17, https://arxiv.org/abs/2607.16051): states that at N x pretraining compute, scaling params N x usually beats looping N x; their MoE models (6B/0.6B-active, 20B/2B-active) claim to beat compute-matched vanilla. [abs] Details not extracted.
- DeepLoop (Li, Zhang, Guo, Gu, Wang, 2026-07-15, https://arxiv.org/abs/2607.13491): Post-LN residual scaling alpha=(2N)^(1/2), beta=(8N)^(-1/2) for unrolled depth N; GPT-2 small/medium; helps only once recurrence is active. [abs]
- Allocating Recurrent Compute in Looped LMs (Lin, Guo, Zhu, Ye, Eshraghian, 2026-08-18, https://arxiv.org/abs/2608.18230): MixerLoop repeats the mixer 4x but the FFN once (Gated DeltaNet, not softmax attention). 15M: CORE 6.52 vs full-loop 5.52 vs no-loop 5.01; 110M: 15.56 vs 17.52 vs 14.16. At 15M repeating only the mixer beat repeating the whole block; at 110M it retained 41.5% of the CORE gain with 45.9% fewer recurrent projection FLOPs. [abs][body] Implication for Tensor64: since bytes/token (FFN weights) are our bottleneck, repeating attention-only while streaming the FFN once per token deserves a test, but the evidence is for Gated DeltaNet mixers, not softmax attention.
- Parallel Loop Transformer / LoopCoder-v2 (https://arxiv.org/abs/2510.24824; https://arxiv.org/abs/2606.18023): at 7B, R=2 loops helped (SWE-bench Verified 43.0 to 64.4) but R=3 regressed to 27.6. [body, single run, UNVERIFIED as general rule]

### 1.12 Related: MobileLLM (sub-billion depth and sharing)
- Liu et al. (Meta). 2024. ICML 2024. https://arxiv.org/abs/2402.14905
- 125M: 30 layers, d=576, 9 query / 3 KV heads; 350M: 32 layers, d=960, 15 / 5 heads. Deep-and-thin beat wide-and-shallow at small scale. [body]
- Immediate block-wise sharing (each block executed twice back to back): +0.7 to 0.8 zero-shot points (125M 46.3 to 47.0; 350M 51.3 to 52.1) for 2.6% extra latency on iPhone 13, and far cheaper than materializing 2x layers (+86% time for 60 unshared layers). [body]
- GQA: +0.4-0.7 points with about 10% fewer params after reallocating them. [body]
- Implication for Tensor64: confirms that sharing a block back-to-back (A A B B instead of A B A B) is a known-good small-model recipe, in tension with MoEUT's ABAB finding; test both, since back-to-back execution lets one weight DMA serve consecutive loops.

### 1.13 Answers to the specific questions
- Loops vs unique layers at fixed params: unique params beat loops per FLOP (phi 0.46 at 30-98M; CART, Loop the Loopies agree), but loops win per byte. Gains saturate fast: Ouro MMLU peaks at T=4, Hyperloop diminishing past 3, Huginn easy tasks by 8. Below about 135M expect a "capacity bottleneck" (MoR).
- Prelude/core/coda: every recent working recipe keeps 1-2 unshared layers at each end (Huginn 2/4/2, Schwethelm 2/x/2, Hyperloop begin/middle/end, MoR Middle-Cycle).
- Per-iteration adapters: LoRA recovers most of the gap at high rank (Relaxed Recursive) but is expensive; Hyperloop's loop embeddings plus diagonal hyper-connections at loop boundaries beat rank-32 LoRA at fewer params; Huginn re-injects the input embedding each loop; LoopFormer conditions on time and step size.
- Randomized loop counts and inference-time scaling: Huginn (log-normal Poisson, mean 32), Parcae (per-sequence Poisson, mean 2-12), LoopFormer (uniform shortcut lengths) all train with sampled depth; Ouro and CART show that without it, quality peaks at or degrades away from the trained loop count.
- Stability: sandwich norm plus scaled init (Huginn, Ouro), constrained injection with spectral radius < 1 plus per-sequence sampling (Parcae), depth-aware residual scaling (DeepLoop), peri-LN (MoEUT), fewer loops (Ouro 8 to 4).

---

## 2. KV-cache sharing across recursion steps and layers

### 2.1 Mixture-of-Recursions: recursive KV sharing
- Bae et al. 2025. https://arxiv.org/abs/2507.10524 (see 1.5)
- Recursion-wise caching costs about (Nr+1)/(2Nr) of vanilla KV memory; recursive sharing (reuse first-recursion KV in later steps) costs about 1/Nr. [body]
- Quality cost: for the expert-choice router, caching scored 42.6% vs sharing 41.9% few-shot; sharing helped token-choice routers. [body]
- Implication for Tensor64: with 3 loops, sharing cuts KV to 1/3 for about 0.7 point few-shot at their scale; must be trained in.

### 2.2 Ouro, PLT, MELT, LLA, ResidualQuant (looped-model KV)
- Ouro (2.2 above, https://arxiv.org/abs/2510.25741): last-loop-only 4x saving, small loss on GSM8K, 2 points on MATH-500. [body]
- Parallel Loop Transformer (Wu et al., ByteDance, 2025-10-28, https://arxiv.org/abs/2510.24824): first-loop KV shared to later loops, plus gated sliding-window attention (window 64) for loop-local context; overhead about 1.4% extra KV vs 100% for naive looping; 10-benchmark average vanilla 34.7, loop-2 39.7, PLT-2 39.7, PLT-3 40.8; latency 1.02-1.06x vanilla. [body]
- MELT (Vendrell et al., Qualcomm AI Research, 2026-05-08, https://arxiv.org/abs/2605.07721): single gated KV state per layer shared across loops, post-trained on Ouro-1.4B; 3-4x less KV (0.197 vs 0.786 MB/token), MATH-500 93.4 vs 94.4, AIME24 46.7 vs 50.2, 256M post-training tokens. [body]
- Looped Latent Attention (O'Neill, Reid, 2026-07-24, https://arxiv.org/abs/2607.15456): low-rank cross-loop KV; 4x compression holds GSM8K 0.80 on Ouro-1.4B; baselines at 4x: cross-layer sharing 0.660, head-axis MLA 0.522. [body]
- ResidualQuant (Kim et al., 2026-10-07, https://arxiv.org/abs/2610.10381): last-loop KV as reference plus 2-bit residuals for other loops; 80.7% less KV storage at BF16-level accuracy. [abs]
- Implication for Tensor64: keeping one KV entry per unique layer per token (not per loop) is established; fine-tuning an existing model can nearly recover it (MELT), training from scratch with sharing is cleaner (MoR, PLT).

### 2.3 Cross-Layer Attention (CLA)
- Brandon, Mishra, Nrusimha, Panda, Ragan-Kelley. 2024. NeurIPS 2024. https://arxiv.org/abs/2405.12981
- CLA2 halves KV vs MQA: 1B model 5,120 vs 10,240 bytes/token at PPL 12.43 vs 12.39. [body]
- CLA3 (13.77) and CLA4 (13.95) are worse than CLA2 (13.60) at matched memory; head dim 32 is much worse (14.37 vs 13.54 at 128). CLA wants higher LR (2.25e-3 vs 1.5e-3). [body]
- No experiments below 1B. [body]
- Implication for Tensor64: our looped design already shares across loops; stacking CLA2 across the 4 unique layers is a further 2x for about 0.04 PPL if the 1B result transfers (UNVERIFIED below 1B).

### 2.4 YOCO: You Only Cache Once
- Sun et al. 2024. NeurIPS 2024. https://arxiv.org/abs/2405.05254
- Self-decoder (gated retention or SWA window 1024) produces one global KV cache reused by a cross-decoder; 160M to 13B comparable to Transformer. [body]
- KV memory about 2x lower at 32K, 9.4x at 1M (3B); 12.4 GB vs 116.8 GB total at 1M. [body]
- Implication for Tensor64: the "one cache for all upper layers" idea matches a 3-loop core that reads one cache; the gains are asymptotic in context length and small at 2K tokens.

### 2.5 Other KV-budget levers
- Layer-Condensed KV Cache (Wu, Tu; ACL 2024; https://arxiv.org/abs/2405.10637): KV only for a subset of layers, up to 26x throughput [abs]; no small-scale numbers extracted.
- Gemma 3 (Gemma Team, 2025-03-25, https://arxiv.org/abs/2503.19786): 5:1 local:global layers with 1024-token window; KV overhead at 32K drops from about 60% to under 15% with minimal perplexity impact, even at 7:1. [abs][body]
- KIVI (Liu et al., ICML 2024, https://arxiv.org/abs/2402.02750): 2-bit asymmetric KV (per-channel K, per-token V), 2.6x lower peak memory. [abs] Tested on 7B+ models.
- GQA at small scale: MobileLLM (1.12) uses 3:1 query:KV heads at 125M with no loss.

### 2.6 Illustrative budget for Tensor64 (my arithmetic, not from a paper)
Bytes per token = 2 x cached layers x KV heads x head dim x bytes/elem. With 2 KV heads, head dim 64, int8: 256 B per layer-token. 12 loop-layers cached: 3 KB/token, so a 2 MB cache holds about 680 tokens. 4 unique layers cached (loop sharing): 1 KB/token, about 2000 tokens. Adding CLA2 (2 cached layers): about 4000 tokens. A sliding window on most layers (Gemma-3 style) extends this further. All assume the quality costs above transfer to 15-90M models, which no paper tested.

---

## 3. Engram and hashed n-gram embedding memories

### 3.1 Engram: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs
- Cheng, Tian, Zeng, Dai, et al. (Peking University, DeepSeek-AI). Submitted 2026-01-12, revised 2026-07-12. arXiv only (no venue found). https://arxiv.org/abs/2601.07372 ; code https://github.com/deepseek-ai/Engram
- Method: hashed 2-gram and 3-gram lookup (K=8 hash heads per order, multiplicative-XOR hash), tokenizer compression, context-aware scalar gate sigma(RMSNorm(h)^T RMSNorm(k)/sqrt(d)), multi-branch fusion, short depthwise conv; added as a residual before attention/MoE in selected blocks. [body]
- Where to inject: 30-block Engram-27B uses layers 2 and 15. Ablation on a 12-layer 3B MoE (0.56B active, 100B tokens): layer 2 alone val loss 1.770, layers 2+6 split 1.768, MoE baseline 1.808. Early injection is best for quality; later injection gives more time to overlap fetch with compute. 4-grams worse than 2+3 under fixed budget. [body]
- Sparsity allocation: U-shaped loss vs MoE share rho; optimum rho about 75-80% (move 20-25% of inactive params from experts to Engram). At about 5.7B total (2e20 FLOPs) gain 0.014 loss; at about 9.9B (6e20 FLOPs) loss 1.7248 (rho=100%) to 1.7109 (rho=80%). [body]
- Table size: log-linear (power-law) loss improvement from 2.58e5 to 1.0e7 slots (up to about 13B params). [body]
- Engram-27B vs iso-param iso-FLOP MoE-27B (262B tokens; 55 vs 72 routed experts): MMLU +3.0, BBH +5.0, ARC-C +3.7, HumanEval +3.0, MATH +2.4; Multi-Query NIAH 84.2 to 97.0. [abs][body]
- Ablations (val loss increase when removed): multi-branch about 0.04-0.05, gating about 0.04, tokenizer compression about 0.03, conv about 0.01. [body]
- Mechanism: layer 5 of Engram-27B aligns with about layer 12 of the baseline by CKA (about +7 effective layers). Suppressing Engram at inference keeps only 29% of TriviaQA but 93% of C3 reading comprehension. [body]
- Systems: a 100B-param table in host DRAM costs 2.8% throughput (8B model); indices are deterministic so lookups can be prefetched. [body]
- Implication for Tensor64: inject at 1-2 early points (after the first prelude layer and optionally at core entry), keep n-gram orders 2-3, and sweep rho in {1.0, 0.8, 0.6} rather than assuming a split; token ids are known as soon as a token is sampled so the 0.8-5 ms SD read can overlap with the prelude.

### 3.2 Small-scale and follow-up evidence
- Tensorizing Engram (TN-gram) (Zhou, Gu, Iacovides, Qiu, Zhao, Mandic, 2026-06-06, https://arxiv.org/abs/2606.08347): 9-layer d=512 and 18-layer d=1024 backbones, vocab 1024, injection at layers 1 and 7 (9L). Val BPB: raw 1.251, Engram 1.209, TN-gram 1.208; CORE (18L) 0.107 vs 0.115 vs 0.120. CP-factorized tables save 20-27% params; most gains by N=5. Hash collisions not studied and no wall-clock kernel work. [body] The backbone sizes (about 30M for 9L d=512) look like the closest published scale to ours, but the summarizer also reported "no small model (<500M) experiments", so the true parameter counts are UNVERIFIED; check the paper's setup table.
- FactorEngram (Yang et al., Baidu, 2026-09-28, https://arxiv.org/abs/2609.35578): 340M backbone (30B tokens) with 1B lookup params (250K bigram + 250K trigram entries), injected at layers 10 and 12 before attention. WikiText PPL 23.19 (dense) to 22.29 (Engram) to 21.29; NIAH-3 58.3% vs 15.0%; replacing basis-level gating with a scalar gate drops NIAH-3 to 9.4%. [body]
- Memory Grafting (Cheng et al., Tsinghua/MSRA, 2026-05-20, https://arxiv.org/abs/2605.20948): at 0.92B total / 0.29B active, 50B tokens, vanilla Engram averaged 45.03 vs 45.62 for the MoE baseline, i.e. it did not help at that scale and recipe; at 2.8B / 0.55B active, 100B tokens Engram 52.43 vs MoE 51.95. Grafted memory from frozen larger-model states beat both. [body] Caution: Engram gains at small active size are not guaranteed.
- Over-Tokenized Transformer (Huang, Zhu, Wu, Zeng, Wang, Min, Zhou, 2025, https://arxiv.org/abs/2501.16975; venue UNVERIFIED): input n-gram vocabulary scaling; loss = 2.6754 - 0.0256 log10(m); 128x larger input vocab lets a 400M model match a 1B baseline; gains at 151M, 400M, 1B; modulo-hash collisions hurt when m is a multiple of the base vocab. [body]
- SCONE: Scaling Embedding Layers in Language Models (Yu, Cohen, Ghazi, ... Zhang, Google, 2025, https://arxiv.org/abs/2502.01637; venue UNVERIFIED): frequent n-grams (up to 5) cached as precomputed contextual embeddings in off-accelerator memory; OLMo-1B + 1B f-grams beats a 1.9B baseline at about 48% fewer inference FLOPs; lookup 1.1 ms at batch 1 from NVMe. [body]
- Implication for Tensor64: with 512 B slots from SD, the practical design question is table slots vs collision rate; Over-Tokenized and Engram both show log-linear gains in slots, so table size (SD capacity) is nearly free quality, while the number of injection points and the gate design matter more per byte.

### 3.3 MoLE: Mixture of Lookup Experts
- Jie, Tang, Han, Li, Tang, Deng, Wang. 2025. ICML 2025. https://arxiv.org/abs/2503.15798
- Experts take token embeddings as input so, after training, each expert becomes a lookup table keyed by token id (vocab x experts x d) stored off-device; all experts active. 160M/410M/1B active; within about 1-2 points of an equal-parameter MoE on 8 benchmarks; per-token transfer about 1/1500-1/2000 of expert offloading (about 0.15M params vs 57M). LUT is 2.4-7.4x larger than the offloaded experts. [body]
- Implication for Tensor64: a hybrid of Engram and MoE where some "experts" are token-keyed tables read from cartridge or SD at near-zero bus cost; test as an alternative to streaming 2 MB experts.

---

## 4. Pre-gated and predictive expert routing for offloaded MoE

### 4.1 Pre-gated MoE (ISCA 2024)
- Hwang, Wei, Cao, Hwang, Tang, Cao, Yang. 2024. ISCA 2024. https://arxiv.org/abs/2308.12066
- Block N's pre-gate picks the experts of block N+1, so expert migration overlaps block N compute; the first block has two gates, the last has none. [body]
- Fine-tuned from pretrained Switch Transformers (256 sequences x 256 tokens, 2,048 steps), top-1 routing only. Accuracy parity: Base-8 SQuAD EM 77.4 to 78.2, F1 85.8 to 86.0; Base-128 EM 81.7 to 82.2; Large-128 EM 82.4 to 81.9, F1 90.1 to 90.2. [body]
- 1.5-1.9x lower latency vs on-demand fetch, 4.2x lower GPU memory vs GPU-only, 81% of GPU-only throughput. [body]
- Implication for Tensor64: training the router one step ahead is cheap and costs about nothing at top-1; we use top-2, which the paper did not evaluate, and we would train from scratch, so run our own loss comparison.

### 4.2 Training-free next-layer prediction (what happens if the model is not trained for it)
- Fate (Fang, Hong, Huang, Lyu, Chen, Yu, Yu, Zheng, 2025, arXiv, https://arxiv.org/abs/2502.12224): uses layer i's gate input to predict layer i+1's experts; Qwen1.5-MoE (top-4) and DeepSeekMoE (top-6); about 97% with a confidence-refined scheme; raw single-layer decode accuracy around 77-84%; shallow layers (0-3) are the worst. No training. [body] Number breakdown UNVERIFIED.
- HOBBIT (Tang et al., 2024, arXiv, https://arxiv.org/abs/2411.01433): Mixtral-8x7B next-layer top-1 prediction 96%, 2-3 layers ahead about 90%; consecutive-layer gate input cosine similarity 0.99. [body]
- Speculating Experts (Madan, Singhania, Bhatele, Goldstein, Panda, 2026-03-09, https://arxiv.org/abs/2603.19289): speculating with the current state and the next router: Qwen3-30B-A3B recall@2 about 90% late, 60-70% early; executing the speculated experts drops its average task score 0.817 to 0.641 (GSM8K 0.950 to 0.576), while GPT-OSS-120B is unchanged (0.849 to 0.857). Small trained estimators (4-45M params) reach about 90% hit rate; TPOT -5 to -14%. [abs][body]
- Read-ME (Cai et al., 2024, arXiv, https://arxiv.org/abs/2410.19123): a decoupled pre-gating router (1 layer, 18M params) sees only token embeddings, enabling arbitrary lookahead, prefetch and cache scheduling; Belady-style caching 44-88% hits; up to 30% latency gain from prefetch. [body]
- PreScope (Yu, Zhang, Dong, Wu, Liao, 2025-09-28, https://arxiv.org/abs/2509.23638): learned predictor over 90% top-4 accuracy, 2-layer lookahead scheduling. [body]
- Implication for Tensor64: routing one step early is nearly free if trained that way (Pre-gated MoE) and can cost large accuracy if bolted on (Speculating Experts on Qwen3); a loop-step-to-loop-step pre-gate on shared layers has the extra property that consecutive states are similar by construction, but no paper measured that.

---

## 5. Contradictions and open items
- Final-loop KV reuse: Ouro reports last-loop-only decoding is near lossless (GSM8K 78.85 vs 78.92), while LLA reports "final-loop reuse" collapses to 0.0 GSM8K on the same Ouro-1.4B at 4x budget. Probably different protocols (what the prefill and the current token use); UNVERIFIED which applies to us. Resolve by testing in our own training harness.
- ABAB vs AABB: MoEUT found ABAB (alternating group repeats) far better than AABB at 244M; MobileLLM found immediate back-to-back block repetition works at 125M/350M. Different tasks and baselines; test both.
- Whether Engram helps below about 1B total: Engram and FactorEngram report gains at 340M+ dense; Memory Grafting shows vanilla Engram below the MoE baseline at 0.92B/0.29B-active; TN-gram helps at 9L d=512 (tiny vocab). No paper tests 15-90M active with a 2-3 MB cache budget.
- No paper evaluates recurrence plus pre-gated MoE plus Engram together at under 100M params. All our combinations are extrapolations.
- Venues not confirmed: MoR, Over-Tokenized Transformer, SCONE, Engram (arXiv only as far as found).

---

## 6. Ranked experiments for Tensor64

All on the existing TinyStories 10k-step harness first (compare against T64-Recurrent-4L-Loop3 PPL 6.79), then confirm on FineWeb/Instruct mixes because TinyStories can flatter small models.

1. Stable recurrence recipe with sampled loop count. Prelude 1 + core 4 + coda 1 (unshared ends), per-iteration embedding re-injection with LayerNorm, Parcae-style negative-diagonal injection (spectral radius < 1), per-sequence Poisson r (mean 3, range 1-6), full BPTT. Evaluate NLL at r = 1..6 and compare to fixed r=3. Success: equal NLL at r=3 and monotone gain to r=4-5 at no extra stored bytes. Evidence: Huginn, Parcae, Schwethelm, LoopFormer, Ouro.
2. KV budget sweep trained from scratch. Four variants: (a) per-loop KV (baseline), (b) first-loop KV shared, (c) last-loop KV shared (all loops attend to the final-loop KV of previous tokens, as in Ouro decoding), (d) (b) plus GQA 3:1 plus CLA2 plus int8 KV; plus optional sliding-window (w=64-256) for loops 2-3 (PLT). Plot NLL and a multi-turn recall probe vs KV bytes/token at the 1-2 MB budget. Evidence: MoR, PLT, MELT, Ouro, CLA, MobileLLM, Gemma 3.
3. Pre-gated expert routing trained from scratch. Router for loop step t+1 (or layer l+1) reads step t's state; top-2; measure NLL delta vs same-step routing, router agreement with a same-step oracle, and the prefetch miss rate that would stall the bus. Variant: MoLE-style token-keyed expert tables for a subset of experts. Evidence: Pre-gated MoE, Speculating Experts, Fate, MoLE.
4. Engram placement and split sweep. Inject after prelude layer 1 only vs layers 1+core entry vs layer 1 + mid-loop; rho (MoE share of non-core params) in {1.0, 0.8, 0.6}; 2-gram only vs 2+3; slots 0.25M to 4M at 512 B; scalar vs per-channel gate (FactorEngram). Include an "Engram off at inference" ablation to confirm it carries facts rather than syntax. Evidence: Engram, TN-gram, FactorEngram, Memory Grafting (negative at small active size).
5. Cheap per-loop differentiation. Compare plain tied core, learned loop-position embedding, Hyperloop-style loop-boundary hyper-connection (n=2-4 diagonal streams), and rank-4/8 LoRA per loop, at matched stored bytes. Also compare AABB vs ABAB ordering (2 distinct layers x 2 groups, MoEUT) since back-to-back execution lets one weight DMA serve consecutive loops. Evidence: Hyperloop, Relaxed Recursive, MoEUT, MobileLLM.

Not ranked but worth a cheap check: attention-only repetition with FFN streamed once per token (MixerLoop; evidence is for Gated DeltaNet mixers only).
