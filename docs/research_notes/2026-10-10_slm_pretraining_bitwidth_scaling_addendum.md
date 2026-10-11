# Tensor64 Addendum: Micro-SLM Ternary Quality, Learning Rates, and Vocabulary Evidence (6M–48M)

**Date:** 2026-10-11. **Primary source:** Nielsen and Schneider-Kamp (DeLTA 2024), *BitNet b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks*, DOI 10.1007/978-3-031-66705-3_20, arXiv:2407.09527v1.

**Scope:** Evidence-focused supplement to [the existing, unchanged bitwidth-scaling report](2026-10-10_slm_pretraining_bitwidth_scaling_laws.md), specifically relevant to the proposed Tensor64 8.8M-parameter resident core and 20M–48M model candidates. This document does **not** report newly trained models, validated Tensor64 quality, or physical N64 performance.

**Evidence status:** [DIRECT] numerical results transcribed from primary paper Tables 1–2 and methods; [DERIVED] arithmetic from those results; [ABSENT] an experiment the authors did not run/report; [PROPOSED] a reproducible Tensor64 pilot, not a paper prescription. Literature restricted to modern, from-scratch QAT, with no PTQ comparisons used as evidence.

## Executive corrections and conclusions

1. **The 2024 study reports test-set perplexity, not separately documented validation-set perplexity.** Figures 2–3 say 1,020 evaluations on the *test set* across training. Selecting the best hyperparameters from those reported evaluations risks test-set selection bias; no independent untouched validation/test distinction or multi-seed confidence intervals can be extracted. Throughout this addendum, the word **reported PPL** means *paper-reported test PPL after 10 epochs*, not validation PPL. [DIRECT] [1, pp. 5–8 and 14–15]
2. **No INT4 baseline was studied.** Exact 6M–48M INT4-versus-ternary validation gaps are **unavailable**; neither the 2024 paper nor our prior synthesis contains that controlled comparison. The measured small-model contrast is native ternary **versus FP16**, with all runs using an 8,000-entry BPE vocabulary. [DIRECT/ABSENT] [1, §2.2, Tables 1–2]
3. **The 10× LR experiment has the opposite outcome at opposite ends of the range.** At 6M, 0.01 helps both ternary variants versus 0.001, and at 12M it particularly helps AbsMedian. At 24M and 48M it hurts, sometimes severely. The paper tests 0.001 versus 0.01 for all four model sizes and 0.1 only in the 12M tuning study. It does **not** prescribe a universal 2×–5× multiplier or a numerical warmup schedule. [DIRECT] [1, Tables 1–2]
4. **No syntax/grammar benchmark or 4K/32K vocabulary comparison was run.** The paper reports LM cross-entropy/perplexity, not BLiMP, long-distance agreement, compositionality, or multilingual grammar. Every SLM run used an 8K BPE vocabulary, so claims of a quantization-specific grammar collapse or a vocabulary-size tipping point would be invented. [DIRECT/ABSENT] [1, §2.2, §3.1]
5. **Tensor64 action:** benchmark native W4A8 versus W1.58A8, plus W2A8 if available, first at matched architecture/tokenizer/tokens and then matched **serialized ROM bytes**. Give 8.8M and 20M/24M/48M separate LR bands. Do not extrapolate an 8.8M PPL from the 6M and 12M rows as a measured result. [PROPOSED]

## 1. Exact micro-scale evidence and FP16 gap

### 1.1 Protocol behind the numbers

- Four-layer, Mistral-like decoder-only language models, hidden sizes **32, 64, 128, 256**, corresponding to approximate **6M, 12M, 24M, 48M** parameter configurations. Attention/KV heads are set to ceiling(hidden/64): **1, 1, 2, 4**, respectively. The study does **not** sweep layer depth or hidden width independently in a way that identifies a semantic threshold. [DIRECT] [1, §2.2]
- Corpus: **135M tokens**; **10 epochs**, or **1.35B token presentations**, not 1.35B independent tokens. **Single 8,000-token BPE**, trained by the authors; batch size 128; Adam; Hugging Face Trainer; from-scratch random model initialization. [DIRECT] [1, §2.2]
- Quantization: BitLinear with **ternary {-1,0,+1} weights**, **8-bit quantized activations**, layer normalization, AbsMean or AbsMedian scaling, and FP16 shadow weights trained with a straight-through estimator. The study is **W1.58A8 QAT**, *not* every scalar in every model tensor stored at exactly 1.58 bits. [DIRECT] [1, §2.1]
- Primary output: perplexity after 10 epochs. Tables report selected configurations, **not mean and standard deviation over random seeds**. No independent validation PPL, INT4 PPL, or paired syntax benchmark is provided. [DIRECT/ABSENT] [1, Tables 1–2]

### 1.2 Paper's best listed configurations, with exact derived gaps

The best FP16 and best ternary rows below are selected **independently within each size** across the paper's tested learning rates, weight decay and AbsMean/AbsMedian variants. Thus the comparison is *best available versus best available*, not same optimizer settings. A smaller PPL is better.

| Size | Hidden | Best FP16 PPL (LR; WD) | Best ternary PPL (variant; LR; WD) | PPL excess (ternary − FP16) | Relative excess | Extra NLL (nats/token) |
|---:|---:|---|---|---:|---:|---:|
| **6M** | 32 | **77.8** (0.001; 0) | **116.6** (median; 0.01; 0) | **+38.8** | **+49.9%** | **+0.4046** |
| **12M** | 64 | **36.7** (0.001; 0) | **60.0** (median; 0.01; 0.05) | **+23.3** | **+63.5%** | **+0.4916** |
| **24M** | 128 | **21.4** (0.001; 0.05) | **36.3** (mean; 0.001; 0.05) | **+14.9** | **+69.6%** | **+0.5284** |
| **48M** | 256 | **16.6** (0.001; 0) | **26.8** (median; 0.001; 0) | **+10.2** | **+61.4%** | **+0.4790** |

[DIRECT] PPL and configuration fields: [1, **Table 1, PDF page 14**]. [DERIVED] Excess = ternary PPL minus FP16 PPL; relative excess = 100×(ternary/FP16−1); extra cross-entropy in natural units = ln(ternary PPL / FP16 PPL). The values here are arithmetic transformations, *not* newly measured loss curves.

**Crucial distinction:** The absolute PPL gap shrinks with scale in this table (+38.8 to +10.2) while the *relative* PPL excess remains large (+50% to +70%). It is misleading to say the ternary penalty simply vanishes by 48M. These results are neither an INT4 quality estimate nor a fixed-byte Pareto frontier.

### 1.3 Across-size compensation at approximately 2× model count

| Cross-size pair | Reported test PPL | Implication |
|---|---|---|
| 12M ternary vs 6M FP16 | 60.0 vs 77.8 | 2× parameter count more than compensates under **these** settings |
| 24M ternary vs 12M FP16 | 36.3 vs 36.7 | Near parity in PPL |
| 48M ternary vs 24M FP16 | 26.8 vs 21.4 | Doubling **does not** recover FP16 PPL |

[DERIVED from 1, Table 1] These are **not matched physical ROM bytes**, model-layer depth, training FLOPs or activated-weight traffic. The paper's prose describes an approximate doubling of hidden-layer size as recovering quality in the smaller comparisons; it does **not** establish a universal factor-of-two parameter scaling law. The parameter-count series and hidden-size series both double in this **specific** small architecture. A conventional Transformer redesigned at doubled hidden width generally has substantially more than double block parameters.

### 1.4 The Tensor64 8.8M resident core, without fictional interpolation

The paper measures neither 8.8M unique parameters nor Tensor64's tied/looped depth. There is therefore **no exact 8.8M ternary PPL, syntax threshold, or penalty** to extract. If 8.8M scalar weights were *all* quantized and packed uniformly, the ideal payload alone would be:

| 8.8M total scalar weights | Theoretical payload only |
|---|---:|
| FP16 | **17.60 MB** |
| INT8 | **8.80 MB** |
| INT4 | **4.40 MB** |
| INT3 | **3.30 MB** |
| INT2 | **2.20 MB** |
| Ternary packed as 5 trits/byte (1.6 physical bpw) | **1.76 MB** |
| Ternary stored as fixed two-bit codes | **2.20 MB** |

[DERIVED] Here MB = 1,000,000 bytes, and all non-weight resources, scales, alignment, embeddings and mixed-precision tensors are deliberately excluded. **An 8.8M entirely INT4 resident weight set does not fit a 4.0 MB (or 4 MiB) all-weight window even before overhead.** If only the 8.8M *core* weights are counted, additional embedding/head/KV/runtime memory remains to budget. If the deployed Tensor64 8.8M network has fewer quantizable scalar weights, use a tensor inventory instead of this upper-level idealization.

**Inference for Tensor64:** make an 8.8M native W4A8 control and an 8.8M native W1.58A8 candidate with the *same architecture and tokenizer*; separately compare widened ternary cores that actually fit 4 MB including all scales and exceptions. Perform physical RSP kernel and high-water-mark measurements before declaring a Pareto winner.

## 2. Exact learning-rate evidence (no invented warmup prescription)

### 2.1 One-to-one LR comparisons at every parameter size

The following table compares **LR 0.001 vs LR 0.01** *at the same quantizer type and same weight decay*. WD choices are specified to make the comparison reproducible; the 2024 paper uses constant tabulated LR **settings**, but does not fully specify the scheduler curve or warmup. Lower reported PPL is better.

| Model | Ternary quantizer | WD | PPL at LR 0.001 | PPL at LR 0.01 (10×) | Outcome of 10× |
|---|---|---:|---:|---:|---|
| 6M | AbsMean | 0 | 166.2 | 130.1 | Improves (−21.7%) |
| 6M | AbsMedian | 0 | 183.6 | 116.6 | Improves (−36.5%) |
| 12M | AbsMean | 0 | 67.4 | 76.3 | Worsens (+13.2%) |
| 12M | AbsMedian | 0.05 | 68.1 | 60.0 | Improves (−11.9%) |
| 24M | AbsMean | 0.05 | 36.3 | 71.0 | Worsens (+95.6%) |
| 24M | AbsMedian | 0.05 | 37.5 | 38.4 | Slightly worse (+2.4%) |
| 48M | AbsMean | 0.05 | 27.1 | 65.6 | Worsens (+142.1%) |
| 48M | AbsMedian | 0 | 26.8 | 65.1 | Worsens (+142.9%) |

[DIRECT] PPL/LR/WD rows: [1, Table 1]. [DERIVED] Percent = 100×(PPL at 0.01 / PPL at 0.001 − 1). **Note the 6M AbsMean ratio is −21.7%, computed from 166.2→130.1.** Larger LRs can produce *late training instability* rather than just slower cold-start convergence; see Figure 3 and the discussion in §4.

**Best listed ternary LR by size:** 6M **0.01 AbsMedian**; 12M **0.01 AbsMedian**; 24M **0.001 AbsMean**; 48M **0.001 AbsMedian**. The best selection changes both the quantizer statistic and the LR, so simply scaling the 12M hyperparameters up to 48M is not justified.

### 2.2 The dedicated 12M LR/WD experiment (Table 2)

At 12M (hidden 64) Table 2 sweeps **0.001, 0.01, 0.1**, with WD **0, 0.01, 0.05, 0.10**:

| 12M training variant | Best observed PPL at LR 0.001 | Best at 0.01 | Best at 0.1 |
|---|---:|---:|---:|
| FP16 | 36.7 (WD 0) | 44.2 (WD 0.10) | 65.3 (WD 0.10) |
| Ternary AbsMean | 67.4 (WD 0) | 68.2 (WD 0.05) | 173.5 (WD 0.05) |
| Ternary AbsMedian | 68.1 (WD 0.05) | **60.0** (WD 0.05) | 154.0 (WD 0.05) |

[DIRECT] [1, **Table 2, PDF page 15**]. These entries are the *minimum PPL within each LR column across WD settings*; they are not estimates of seed variance. LR **0.1**, which is 100× the 0.001 reference, can grossly destabilize training. Figure 3 (PDF page 7) exhibits loss excursions/spikes, especially for the ternary variants at 0.1. The paper's §4 has a numerical typo calling the very high LR “0.01 (1e-1)”; the **table and plotted legend** establish that **1e-1 means 0.1** while 1e-2 means 0.01. Never propagate the typo as an instruction.

### 2.3 What warmup schedule or 2×–5× LR multiplier did they prescribe?

**None is quantified in the 2024 paper.** Its text specifies optimizer **Adam**, batch size **128**, use of **Hugging Face Trainer**, and tested LR *values*, but does not report the LR scheduler type, linear/cosine decay, warmup steps, warmup percentage, cooldown, or gradient clipping settings. The authors' public BitLinear library is a quantized-layer library, not a documented, exact reproduction of every 2024 SLM training run. Do not infer an actual training warmup from a particular modern version of Hugging Face defaults.

In particular:
- “Ternary needs 2×–5× higher LR” is **not a finding of the study**: 2×, 3× and 5× were **not sampled**, and 10× is beneficial at some sizes but harmful at others.
- “Use 5% linear warmup” is **not a finding of the study**: warmup was not specified.
- “A larger LR prevents cold-start loss plateaus” is **not demonstrated for every model**: Figure 3 shows training instability at high rates, and all tabulated final results come after ten repeated-data epochs.
- A 0.001 FP16 LR and 0.01 ternary LR are *tested values*, **not evidence for a universal quantizer-dependent LR ratio**.

### 2.4 Tensor64 LR pilot: a proposal, not an attributed prescription

**Smallest pilot, before touching 20M–48M expensive runs:**

1. At **8.8M** use the same FP16 baseline architecture and native ternary AbsMean and AbsMedian; screen peak LR **0.001, 0.002, 0.003, 0.005, 0.01**, with WD **0 and 0.05** on a fixed initial token budget. Treat 0.01 as an exploratory high edge because 8.8M falls between paper's 6M and 12M settings, *not because interpolation proved it optimal*.
2. At **20M, 24M, 48M**, prefer pilot LR **0.0005, 0.001, 0.002, 0.003** initially. Add 0.005 only after convergence/saturation diagnostics; do not start with 0.01 at 48M when the direct paper evidence is strongly adverse.
3. For the surviving ~2 LR candidates per size, explicitly compare **0%, 1%, and 3% linear warmup** followed by a **cosine decay** to 10% of peak at the same token budget. **All these warmup ratios and scheduler choices are Tensor64 hypotheses, not Nielsen–Schneider-Kamp recommendations**. They are necessary because the historical schedule is underspecified.
4. Keep fixed batch-size (in tokens), effective context, dataset, tokenizer, initialization seed, loss masking, scale/group policy, activation bitwidth and optimizer; run ≥3 seeds per finalist. Compare early-step loss/gradient plateaus, end-of-budget NLL, zero-bin occupancy, weight-code flip rate, gradient clipping/saturation, invalid runs, and total FLOPs.
5. The **control** should be native W4A8 from initialization, with a matched FP16 training run and native W1.58A8 training run. An optionally staged FP16→QAT arm may help optimization but must be labeled separately and excluded from the *native-only* frontier.
6. During all training, export **actual hard-packed quantizer codes** on sample checkpoints and check forward equivalence against the deployment path. Avoid conflating stochastic shadow-parameter changes with a model that actually changes its ternary inference codes.

To keep the pilot bounded, use one seed in the exploratory LR pass, then allocate three-seed replication only to the smallest viable grid. Do not launch a full LR × warmup × WD × bitwidth × depth grid before measuring signal in the initial pilot.

## 3. Grammar, syntax and tokenizer size: the missing evidence

### 3.1 What was actually observed

The 2024 paper does demonstrate elevated **global language-model PPL** for ternary models at equal parameter size. That is evidence of an objective-level capacity or optimization gap, **not an experimentally isolated grammar collapse**. It provides:
- **No** BLiMP or SyntaxGym measurement, agreement-distance probes, subject/verb errors, morphological confusions, or reasoning evaluations.
- **No** training instability *specific to grammar*; the shown instabilities are optimizer/loss-trajectory related, especially at elevated learning rates.
- **No** 4,096-token or 32,768-token BPE experiments. **Only one 8,000-entry BPE** is stated.
- **No** controlled test of input/output embedding quantization, tying/untying, character/byte fallback, or a tokenizer mismatch between FP16 and ternary.
- **No** causal result about vocabulary size changing the ternary–FP16 gap or its relation to 8.8M capacity.

Therefore, do **not** claim that the 2024 paper found small vocabularies protect ternary syntax, large vocabularies collapse it, or that 4K is optimal. These are open Tensor64 co-design hypotheses.

### 3.2 Why vocab matters particularly at 8.8M and 4 MB

For a tied input/output embedding matrix with vocabulary V and hidden size d, the matrix alone uses **V×d scalar parameters**. For the illustrative case **d=512**:

| Vocabulary | Tied embedding scalars | INT4 payload if quantized | INT8 payload if quantized |
|---:|---:|---:|---:|
| 4,096 | 2,097,152 | 1.049 MB | 2.097 MB |
| 8,000 (paper) | 4,096,000 | 2.048 MB | 4.096 MB |
| 32,768 | 16,777,216 | 8.389 MB | 16.777 MB |

[DERIVED] This is **only a generic architectural calculation**, not the exact vocabulary/head format used in the 2024 experiment or current Tensor64 model. It assumes tied embeddings and uniform matrix quantization, excludes scale metadata, and is **not** automatically valid for BitNet's higher-precision exceptions. At 8.8M *total* parameters, increasing vocab to 32K at d=512 may exceed the **entire parameter budget before any Transformer block**. If embeddings stay at FP16, the 4K/8K/32K matrices would occupy about **4.19/8.19/33.55 MB** respectively. An untied LM head adds another such matrix. This demonstrates a strong accounting interaction, **not a published measured language-quality interaction**.

Do not compare token PPL across different tokenizers as though a token had the same information content. Compare normalized **bits per UTF-8 byte** or loss per original character/word alongside identical-tokenizer perplexity, and report tokenizer overhead and effective context measured in original source bytes.

### 3.3 Proposed grammar/vocab experiment

**Fixed tokenizer arm (primary precision inference):** 8.8M and 24M, same 4,096-byte-fallback BPE trained once on the same corpus; FP16 versus W4A8 versus W1.58A8 (AbsMean/AbsMedian); matched training token sequences, token budget, and either equal model dimensions or exact *serialized* byte caps. Evaluate one independent held-out validation set and a truly untouched final test set. Report held-out NLL, loss per UTF-8 byte, 67-suite BLiMP scores, long-distance agreement tests, and held-out TinyStories-style coherence probes where licensed/appropriate.

**Vocabulary interaction arm (secondary, distinctly causal):** 4,096 versus 8,192 versus 32,768 (or 32,000) BPE trained on the same raw training corpus, with consistent byte fallback rules. For each vocab, **retune or precisely account for** embedding/head budget and context truncation. Keep full parameter budget or resident RAM budget explicit, report tokenized bytes/token, and compare FP16→ternary differential **within each tokenizer** before making cross-vocabulary claims. Bootstrap by document/raw byte span; repeat ≥3 seeds for finalists.

**Pre-registered collapse check:** classify precision-specific *syntactic* failure only if a robust, reproducible grammar gap remains after normalizing for general held-out NLL, sequence lengths, tokenization and training budgets. A higher PPL or visibly bad example by itself is not proof that grammar requires more than 1.58 bits per weight.

## 4. What to carry forward into Tensor64 work orders

| Priority | Increment | Artifact / pass condition |
|---|---|---|
| P0 | Freeze reported source table and distinction between test/validation | This document, including tables and full primary-source links |
| P0 | Exact deployed 8.8M tensor inventory and packing bill of materials | Count quantized versus high-precision weights, head/tokenizer/scales and measured resident high-water; flag >4 MB |
| P1 | 8.8M first-step low-bit feasibility | FP16 / native W4A8 / native W1.58A8, with AbsMean/AbsMedian, same tokens and three final seeds |
| P1 | LR stabilization | 0.001–0.01 for 8.8M and 0.0005–0.003 at ≥20M; test warmups explicitly, rather than retroactively attributing them to 2024 |
| P1 | 20M–48M precision-quality frontier | Exact serialized byte matching, native-from-scratch quantizers, held-out loss + grammar + per-byte metrics |
| P2 | Vocabulary interaction | 4K/8K/32K with independent raw-text/normalized evaluations and budgeted embeddings |
| P2 | Physical N64 acceptance | Compare packed bytes and actual RSP/PI/CPU end-to-end latency; do not infer hardware victory from model PPL |

**Bottom line:** The best direct 2024 evidence supports native ternary pretraining at 6M–48M but still shows a large *same-parameter* test PPL penalty relative to FP16. Its optimizer evidence argues **against** blindly multiplying learning rates for the 20M–48M class, and it says **nothing empirical** about INT4 validation gaps, 4K-versus-32K vocab, or grammar collapse. The next decisive evidence has to come from a Tensor64-controlled **native W1.58/W2/W4 study**, not an extrapolated published table.

## References and direct verification links

[1] Nielsen, Jacob; Schneider-Kamp, Peter (2024). *BitNet b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks*. **DeLTA 2024**, pp. 301–315. DOI: **10.1007/978-3-031-66705-3_20**. [arXiv HTML](https://arxiv.org/html/2407.09527v1), [PDF with Tables 1–2 on pages 14–15](https://arxiv.org/pdf/2407.09527), [authors' BitLinear implementation](https://github.com/schneiderkamplab/bitlinear). Paper sections **2.1, 2.2, 3.1, 4, 5** and Tables **1–2** are the sole sources of empirical training numbers in this addendum.

[2] Wang, Hongyu et al. (2025). *BitNet: 1-bit Pre-training for Large Language Models*. **Journal of Machine Learning Research**, 26(125), 1–29. https://jmlr.org/papers/v26/24-2050.html. **Context only:** scratch low-bit LLM feasibility at large scale, not the 6M–48M table, not a 4K/32K vocab comparison.

[3] Vaidhya, Tejas et al. (2025). *Scaling Laws and Efficient Inference for Ternary Language Models*. **ACL 2025**, long paper 1294. https://aclanthology.org/2025.acl-long.1294/. **Context only:** ternary QAT scaling and inference tradeoffs; no values from this work are interpolated as the Tensor64 8.8M PPL.

**Provenance warning:** the 2024 arXiv HTML and paper section 4 have some typographical ambiguity in the learning-rate prose (0.01 versus 1e-1), so LR data here was grounded in visually checked **PDF Tables 1–2** and **Figure 3**. This addendum intentionally avoids reprinting the whole paper, and no from-scratch QAT evaluation or N64 benchmark was run in producing it.
