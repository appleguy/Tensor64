# Vocabulary Compression, Tied Embeddings, and Low-Rank LM Head Projections for Tiny Language Models on Nintendo 64

**Date:** 2026-10-10  
**Portfolio lane:** M — Models & Quality / H — Hardware & Execution  
**Status:** Literature-backed architecture and hardware-calibrated co-design note; ready for synthetic RSP microcode probe and tokenizer training validation.  
**Target:** Nintendo 64 (VR4300 CPU @ 93.75 MHz, CP0 Count @ 46.875 MHz, RSP VU @ 62.5 MHz, 8 MiB RDRAM Expansion Pak, Cartridge PI Bus @ 11.982 MB/s).  
**Scope:** Parameter accounting, embedding factorizations, tokenizer trade-offs, RSP vector acceleration, and cached top-k sampling for micro-SLMs ($20\text{M}–24\text{M}$ total parameter scale, $d_{\text{model}}=512$).

---

## Executive Summary & Core Decisions

1. **The Micro-SLM Vocabulary Crisis:** In large language models ($7\text{B}–70\text{B}$), the vocabulary table represents $<2\text{–}3\%$ of parameters. In a $20\text{M}–24\text{M}$ parameter micro-SLM with $d_{\text{model}}=512$, an uncompressed $V=8,192$ vocabulary requires **4,194,304 parameters**—consuming **$20.97\%$ of the entire parameter budget if tied**, and **$41.94\%$ (8.39M parameters) if untied**. In an 8 MiB physical RDRAM budget, an untied INT8 head occupies 8.39 MB (exceeding all physical RAM), and in INT4 (`b1_q14`) occupies 4.19 MB ($>50\%$ of RAM).
2. **Untied Head Streaming is Prohibitive:** If an untied INT4 head is streamed per token from cartridge ROM, the 11.982 MB/s PI bus bottleneck imposes **$177.8\text{ ms}$ of pure I/O latency**, hard-capping generation to **$\le 5.62\text{ tokens/second}$** even if all transformer layers took zero time.
3. **Primary Recommendation 1 (Tied Embeddings as Baseline):** Weight-tying ($W_{\text{head}} = E$) is mandatory. It reduces parameter count by $4.19\text{M}$ parameters and eliminates the separate LM head footprint in RDRAM and ROM.
4. **Primary Recommendation 2 (Factorized Embeddings for High Efficiency):** Decompose $V \times d_{\text{model}}$ into $V \times d_{\text{emb}}$ and $d_{\text{emb}} \times d_{\text{model}}$ (ALBERT-style), setting $d_{\text{emb}} = 128$. For $V=8,192$, this cuts embedding/head parameters from $4,194,304$ down to **$1,114,112$ parameters (a $73.4\%$ reduction)**. In `b1_q14`, the resident footprint drops from $2.13\text{ MB}$ to **$0.57\text{ MB}$**, liberating **$1.56\text{ MB}$ of RDRAM** for an additional transformer layer or extended KV cache. LM head compute drops from $4.19\text{M}$ MACs to $1.11\text{M}$ MACs (**$3.76\times$ speedup**).
5. **Primary Recommendation 3 (Subword Optimization):** Adopt a $V=4,096$ Byte-Fallback BPE tokenizer as the sweet spot for English text. Compared to $V=8,192$, $V=4,096$ halves the embedding parameters to $2.10\text{M}$ (1.05 MB in INT4) with only a $\sim 10\%$ increase in sequence token fertility ($1.65$ vs $1.50$ tokens/word). Pure byte tokenizers ($V=256$) are rejected because fertility explodes to $\sim 4.5$ tokens/word, tripling sequence lengths and destroying tokens/second throughput.
6. **Primary Recommendation 4 (In-Flight Vector Argmax & Top-K on RSP):** Never dump full logit arrays ($16\text{ KiB}$) to RDRAM for CPU evaluation. The VR4300 CPU's 8 KiB direct-mapped D-cache thrashing and scalar exponential cost ($>1.2\text{M}$ cycles / $13\text{ ms}$) would dominate decoding. Instead:
   - For greedy decoding: RSP executes an in-flight vector argmax across 8 lanes using `VGE`/`VMRG`, reducing to a single token ID in DMEM (**0 bytes of RDRAM logit traffic**).
   - For top-k sampling ($k=8$): RSP maintains an in-flight 8-element shortlist in DMEM, writing only 32 bytes (2 cache lines) to RDRAM. The CPU computes softmax over 8 items in $<2,000$ cycles ($\sim 0.02\text{ ms}$).

---

## 1. The Micro-SLM Vocabulary Bottleneck

### 1.1 Parameter & Storage Breakdown ($d_{\text{model}} = 512$)

Let $V$ be the vocabulary size and $d = d_{\text{model}} = 512$.

$$\text{Params}_{\text{tied}} = V \cdot d, \quad \text{Params}_{\text{untied}} = 2 \cdot V \cdot d$$

In Tensor64's `b1_q14` format (INT4 weights packed two per byte, plus one 16-bit Q14 scale and one 16-bit offset per $8 \times 64$ tile of 512 weights):

$$\text{Bytes}(V, d) = \frac{V \cdot d}{2} + \left( \frac{V}{8} \times \frac{d}{64} \times 4 \right) = 0.5078 \cdot V \cdot d \text{ bytes}$$

| Metric | $V = 2,048$ | $V = 4,096$ | $V = 8,192$ | $V = 32,000$ (LLaMA) |
| :--- | :---: | :---: | :---: | :---: |
| **Parameters (Tied)** | 1.05M (1,048,576) | 2.10M (2,097,152) | 4.19M (4,194,304) | 16.38M (16,384,000) |
| **Parameters (Untied)** | 2.10M (2,097,152) | 4.19M (4,194,304) | 8.39M (8,388,608) | 32.77M (32,768,000) |
| **% of 20M Model (Tied)** | **5.24%** | **10.49%** | **20.97%** | **81.92%** |
| **% of 20M Model (Untied)** | **10.49%** | **20.97%** | **41.94%** | **163.8% (Overflow)** |
| **Storage (INT16 / FP16)** | 2.10 MB / 4.19 MB | 4.19 MB / 8.39 MB | 8.39 MB / 16.78 MB | 33.55 MB / 67.11 MB |
| **Storage (INT8)** | 1.05 MB / 2.10 MB | 2.10 MB / 4.19 MB | 4.19 MB / 8.39 MB | 16.78 MB / 33.55 MB |
| **Storage (`b1_q14` Tied)** | **0.53 MB** | **1.06 MB** | **2.13 MB** | **8.32 MB** |
| **Storage (`b1_q14` Untied)**| **1.06 MB** | **2.13 MB** | **4.26 MB** | **16.64 MB** |

### 1.2 Physical RDRAM Budget Allocation (8 MiB Reality)

The Nintendo 64 Expansion Pak provides exactly **8,388,608 bytes (8.00 MiB)**.

```
+-------------------------------------------------------------------------------+
|                      8 MiB EXPANSION RDRAM ALLOCATION MAP                     |
+-------------------------------------------------------------------------------+
| 0x80000000 - 0x80250000 (2.31 MiB) : OS Kernel, Libdragon, Heap, Framebuffers  |
| 0x80250000 - 0x803A0000 (1.31 MiB) : KV Cache (ctx=512, 10 layers, INT8)       |
| 0x803A0000 - 0x80440000 (0.62 MiB) : Activation Buffers & DMA Staging Scratch  |
+-------------------------------------------------------------------------------+
| 0x80440000 - 0x80800000 (3.76 MiB) : REMAINING BUDGET FOR ALL WEIGHTS & TABLES |
+-------------------------------------------------------------------------------+
```

If $V=8,192$ untied in `b1_q14` is loaded into RDRAM, it requires **$4.26\text{ MB}$**, exceeding the entire remaining memory capacity ($3.76\text{ MB}$) before even a single attention projection or FFN layer is stored. Even tied $V=8,192$ ($2.13\text{ MB}$) consumes **$56.6\%$ of the available weight budget**, leaving only $1.63\text{ MB}$ for the entire transformer backbone.

### 1.3 Cartridge Bus Latency Floor

If the LM head is untied and streamed per token over the Cartridge PI bus (calibrated at $11.982\text{ MB/s}$ under `LAT=5, PWD=7, PGS=15, RLS=1`):

$$t_{\text{stream}} = \frac{2,129,920 \text{ bytes}}{11,982,000 \text{ bytes/s}} = 0.1778 \text{ s} = 177.8 \text{ ms}$$

$$\text{Max Throughput} = \frac{1}{0.1778} = 5.62 \text{ tokens/s}$$

Cartridge streaming of an untied head hard-caps decode speed to $<5.6$ tok/s, making a 10 tok/s target physically impossible.

---

## 2. Literature Review & Mathematical Formulations

### 2.1 Weight-Tied Embeddings

- **Primary Citations:** Press & Wolf (2017) [1]; Inan, Khosravi, & Socher (2017) [2].
- **Formulation:** Let $E \in \mathbb{R}^{V \times d}$ be the input embedding matrix. Set the LM head matrix $W_{\text{head}} = E$.
  - **Input lookup:** For token ID $t \in [0, V-1]$, the input embedding is $x_t = E[t, :] \in \mathbb{R}^{1 \times d}$.
  - **Output projection:** Given final layer representation $h_L \in \mathbb{R}^{1 \times d}$, logits are computed as:
    $$z = h_L E^T \in \mathbb{R}^{1 \times V}$$
- **Theoretical Properties:**
  - Inan et al. [2] and Press & Wolf [1] demonstrated that when trained independently, $W_{\text{head}}$ and $E$ learn highly aligned singular subspaces. Weight tying acts as an inductive regularizer, preventing overfitting on rare tokens.
  - SVD analysis confirms that untied embeddings in small models suffer from rank deficiency and divergent geometries between input semantic clusters and output predictive cones.
- **Quantization Asymmetry:**
  - Input lookup is $O(1)$: only 512 INT4 nibbles (256 bytes) are gathered and dequantized to FP16/INT16 per token.
  - Output projection is a dense GEMV ($V \times d$ MACs).
  - Tying requires storing $E$ in a format optimized for the RSP GEMV tile structure (8 rows $\times$ 64 columns per block).

### 2.2 Factorized Embeddings (Rank Reduction $V \times d_{\text{emb}} \times d_{\text{model}}$)

- **Primary Citations:** ALBERT (Lan et al., 2020) [3]; MobileBERT (Sun et al., 2020) [4].
- **Formulation:** Decouple vocabulary representation dimension $d_{\text{emb}}$ from transformer hidden dimension $d = d_{\text{model}}$, where $d_{\text{emb}} \ll d$.
  $$E = E_{\text{base}} \cdot E_{\text{proj}}, \quad E_{\text{base}} \in \mathbb{R}^{V \times d_{\text{emb}}}, \quad E_{\text{proj}} \in \mathbb{R}^{d_{\text{emb}} \times d}$$
  - **Input step:** $x_t = E_{\text{base}}[t, :] \cdot E_{\text{proj}}$.
  - **Tied Output step:**
    $$\tilde{h} = h_L E_{\text{proj}}^T \in \mathbb{R}^{1 \times d_{\text{emb}}}, \quad z = \tilde{h} E_{\text{base}}^T \in \mathbb{R}^{1 \times V}$$
- **Scaling Equations:**
  $$\text{Params}_{\text{factorized}} = V \cdot d_{\text{emb}} + d_{\text{emb}} \cdot d$$
  $$\text{MACs}_{\text{factorized}} = d \cdot d_{\text{emb}} + d_{\text{emb}} \cdot V$$

For $V=8,192$, $d=512$, and $d_{\text{emb}}=128$:
- **Parameters:** $8,192 \times 128 + 128 \times 512 = 1,048,576 + 65,536 = 1,114,112$ params ($1.11\text{M}$ vs $4.19\text{M}$ $\rightarrow$ **$73.4\%$ parameter reduction**).
- **`b1_q14` Size:** $532.5\text{ KB} + 33.3\text{ KB} = 565.8\text{ KB}$ ($0.57\text{ MB}$ vs $2.13\text{ MB}$ $\rightarrow$ **$1.56\text{ MB}$ RDRAM freed**).
- **Compute:** $512 \times 128 + 128 \times 8,192 = 65,536 + 1,048,576 = 1,114,112$ MACs ($1.11\text{M}$ vs $4.19\text{M}$ $\rightarrow$ **$3.76\times$ compute reduction**).

### 2.3 Truncated SVD Projections & The Softmax Bottleneck

- **Primary Citations:** Yang et al. (ICLR 2018) [5]; Gao et al. (ICLR 2019) [6].
- **The Softmax Bottleneck:** Yang et al. showed that standard softmax parameterization models next-token log-probabilities via matrix factorization $F = H W^T$, where $\text{rank}(F) \le d_{\text{model}}$. When $V \gg d_{\text{model}}$, the output space is strictly rank-constrained.
- **Truncated SVD vs End-to-End Factorization:**
  - Decomposing an unconstrained trained head $W \approx U_r \Sigma_r V_r^T$ post-hoc via truncated SVD creates severe perplexity penalties unless $r \ge 256$ (Gao et al. [6] showed output singular values exhibit a heavy tail due to representation degeneracy).
  - In contrast, training with factorized embedding $E_{\text{base}} E_{\text{proj}}$ end-to-end forces the backbone to align directly with the bottleneck, preserving perplexity at $d_{\text{emb}}=128$.

### 2.4 Subword Vocabulary Optimization & Scaling Laws

- **Primary Citations:** Tao et al. (NeurIPS 2024, arXiv:2407.13623) [7]; Sennrich et al. (2016) [8]; Kudo (2018) [9].
- **Vocabulary Scaling Law:** Tao et al. demonstrated that optimal vocabulary size follows a power-law with compute budget and total parameter count:
  $$V_{\text{opt}} \propto C^\alpha$$
  In micro-models ($<30\text{M}$ parameters), standard large vocabularies ($V \ge 32\text{k}$) cause severe under-fitting because rare tokens receive too few gradient updates, while the embedding table starves non-embedding transformer parameters.
- **Token Fertility vs Sequence Length Trade-off:**

| Tokenizer Type | Vocab Size ($V$) | English Fertility (tok/word) | Ctx 512 Capacity (words) | Tied INT4 Size |
| :--- | :---: | :---: | :---: | :---: |
| **Pure Byte (UTF-8)** | 256 | $\sim 4.50$ | $\sim 113$ words | $0.065\text{ MB}$ |
| **Compact Byte-Fallback BPE**| 2,048 | $\sim 1.85$ | $\sim 276$ words | $0.53\text{ MB}$ |
| **Standard Micro BPE** | **4,096** | **$\sim 1.65$** | **$\sim 310$ words** | **$1.06\text{ MB}$** |
| **Extended Micro BPE** | 8,192 | $\sim 1.50$ | $\sim 341$ words | $2.13\text{ MB}$ |
| **LLaMA / GPT-Neo BPE** | 32,000 / 50,257 | $\sim 1.25$ | $\sim 409$ words | $8.32\text{ MB}$ / $13.06\text{ MB}$ |

- **Analytical Trade-off:**
  - Moving from $V=8,192$ to $V=4,096$ increases sequence length by only **$10\%$**, while **halving the embedding table** ($1.06\text{ MB}$ saved).
  - Pure byte tokenizers ($V=256$) reduce embedding size to $65\text{ KB}$, but triple sequence length ($4.5\times$). Because self-attention complexity is $O(L^2)$ and decoding requires $3\times$ to $4\times$ more autoregressive steps per sentence, pure byte tokenizers destroy wall-clock performance.
  - **Byte-fallback requirement:** Including all 256 byte primitives in a BPE vocabulary prevents out-of-vocabulary (`<unk>`) failure on unknown symbols, numbers, and formatting while retaining the fertility efficiency of subwords.

---

## 3. RSP Vector Acceleration for LM Head & Sampling

### 3.1 RSP Hardware Profile

- **Vector Unit:** 8 signed 16-bit SIMD lanes, 32 vector registers (`$v00`–`$v31`), 48-bit accumulator (`ACC_LO`, `ACC_MD`, `ACC_HI`).
- **Peak Throughput:** 8 MACs/cycle at 62.5 MHz (12.8 ns/cycle $\rightarrow$ 500 MMAC/s peak).
- **DMEM:** Strictly 4,096 bytes (4 KiB).
- **SP DMA:** Sustained RDRAM $\leftrightarrow$ DMEM rate of $250\text{–}400\text{ MB/s}$.

### 3.2 The LM Head Execution Dilemma

To compute logits $z = h_L W_{\text{head}}^T$ for $V=8,192$ and $d=512$:
- **MAC Count:** $8,192 \times 512 = 4,194,304$ MACs.
- **RSP Compute Time:** $4,194,304 / 8 = 524,288$ cycles = **$8.39\text{ ms}$** ($393,216$ CP0 ticks).
- **RDRAM Logits Array:** Storing 8,192 INT16 logits takes **$16\text{ KiB}$**.

### 3.3 The CPU Softmax & D-Cache Failure Mode

If the RSP writes the 16 KiB logits array to RDRAM for the VR4300 CPU to sample:
1. **D-Cache Thrashing:** The VR4300 D-cache is **8 KiB, direct-mapped (512 lines $\times$ 16 bytes)**. Reading a 16 KiB array evicts the entire D-cache twice ($1,024$ line evictions), displacing active stack and runtime structures.
2. **CPU Compute Stall:** Computing softmax across 8,192 items requires:
   - 8,192 scalar comparisons (max search).
   - 8,192 scalar float conversions and `expf` approximations (at $\sim 150$ cycles each $\approx 1.23\text{M}$ cycles).
   - 8,192 additions and divisions.
   - At 93.75 MHz CPU clock, full CPU softmax takes **$>13.5\text{ ms}$**—longer than the entire RSP forward pass!

### 3.4 In-Flight Vector Argmax on RSP (Greedy Decoding)

Greedy decoding requires finding $\arg\max_{v} z_v$. The RSP computes this **in-flight during GEMV accumulation with zero RDRAM traffic**:

```
Tile Loop (Processes 8 rows per iteration):
  1. Unpack 8-row weight tile and compute dot products in ACC_MD/HI.
  2. Apply Q14 scale to produce vector of 8 logits in $v_z.
  3. Compare candidate logits against running maximum:
       VGE   $v_z,      $v_max_val         ; Sets VCO flag if candidate >= current max
       VMRG  $v_max_val, $v_z, $v_max_val   ; Merge updated max logits
       VMRG  $v_max_id,  $v_curr_id, $v_max_id ; Merge updated token IDs
  4. Increment $v_curr_id by 8.
End Loop (After V/8 iterations):
  5. Horizontal 8-lane reduction in scalar registers.
  6. Store single 16-bit token ID into RDRAM mailbox.
```

- **RDRAM Traffic:** Exactly 2 bytes.
- **CPU Overhead:** $<50$ cycles.
- **D-Cache Misses:** Zero.

### 3.5 In-Flight Vector Top-K Shortlisting on RSP ($k=8$ Sampling)

For stochastic generation with temperature sampling:
1. Maintain a small 8-entry min-heap / sorted array in RSP DMEM (16 bytes for scores, 16 bytes for IDs).
2. Track the minimum score in the top-8 buffer ($T_{\min}$).
3. When an 8-row tile is processed, evaluate `VGE $v_z, T_min`. If any lane exceeds $T_{\min}$, insert the candidate into the DMEM shortlist using scalar RSP instructions.
4. After scanning $V$, write only the **32-byte top-8 shortlist** to RDRAM.
5. **VR4300 CPU Execution:**
   - Reads 32 bytes (occupies exactly two 16-byte D-cache lines).
   - Computes 8 `expf` operations and 8 divisions in $<2,000$ CPU cycles (**$\sim 0.02\text{ ms}$**).
   - Samples next token via uniform random draw.

### 3.6 Latency & Execution Comparison

| Decoding Strategy | RSP GEMV Compute | SP DMA Bandwidth | RDRAM Logit Traffic | CPU Softmax Latency | Total LM Head Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Untied $V=8,192$ (Streamed ROM)** | 8.39 ms | 0.00 ms | 16 KiB (write/read) | 13.5 ms | **199.7 ms** (PI-bound) |
| **Tied $V=8,192$ (Dump Logits to RDRAM)** | 8.39 ms | 7.10 ms | 16 KiB (write/read) | 13.5 ms | **28.99 ms** |
| **Tied $V=8,192$ + In-Flight Top-8** | 8.39 ms | 7.10 ms | **32 bytes** | **0.02 ms** | **15.51 ms** |
| **Tied $V=4,096$ + In-Flight Top-8** | **4.19 ms** | **3.55 ms** | **32 bytes** | **0.02 ms** | **7.76 ms** |
| **Factorized $V=8,192$ ($d_{\text{emb}}=128$) + In-Flight Top-8** | **2.23 ms** | **1.90 ms** | **32 bytes** | **0.02 ms** | **4.15 ms** |

---

## 4. Durable Knowledge Partitioning

### 4.1 Knowledge Belonging in `Tensor64`

- **Repository Path:** `/Volumes/NVM/AI Coding Projects/Tensor64/`
- **Model Topology Specs:** Concrete parameter tables, layer configurations, and RDRAM budgets in `docs/T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md` and candidate definitions.
- **RSP Kernel Implementations:** Vector assembly files in `benchmarks/n64/rsp/`:
  - `rsp_gemv_i4v.S`: Vectorized group-GEMV for INT4 tiled matrices.
  - Planned `rsp_lm_head_topk.S`: In-flight fused GEMV + Top-8 shortlist reduction overlay.
- **Tokenizer Pipeline:** Training scripts (`scripts/train_bpe_tokenizer.py`) configured with SentencePiece byte-fallback and vocabulary sizes $4,096$ / $8,192$.
- **Simulation Harness:** Parameter and bandwidth accounting logic in `codesign/simulate_architectures.py`.

### 4.2 Knowledge Belonging in `/Volumes/NVM/n64-research/skills/`

- **Repository Path:** `/Volumes/NVM/n64-research/skills/`
- **`tensor64-codesign` Skill (`skills/tensor64-codesign/SKILL.md`):**
  - Durable rules for vocabulary budgeting in micro-SLMs under tight physical RAM ($<8\text{ MiB}$).
  - Co-design roofline constraints governing tied vs untied embeddings and factorized rank selection ($d_{\text{emb}} = 128$).
- **`n64-rsp-and-sp-dma` Skill (`skills/n64-rsp-and-sp-dma/SKILL.md`):**
  - General vector idioms for in-flight reduction (`VGE`/`VMRG` running max) to avoid large RDRAM writebacks.
  - Double-buffering schedules for 8-row by 64-column matrix-vector multiplication in 4 KiB DMEM.
- **`n64-vr4300-core-analysis` Skill (`skills/n64-vr4300-core-analysis/SKILL.md`):**
  - D-cache conflict and thrashing boundaries (8 KiB capacity, 16-byte lines) when processing output probability distributions.
  - FPU cycle budgets for transcendental math functions (`expf`, `div.s`) vs fixed-point RSP delegation.

---

## 5. Actionable Implementation Plan & Recommendations for Tensor64

### Recommendation 1: Immediate Baseline Architecture (Q1 Quality Variant)
- **Configuration:** Set $V = 4,096$, Weight-Tied, `b1_q14` precision.
- **Physical Allocation:** $2,097,152$ parameters occupying **$1.06\text{ MB}$ in RDRAM**.
- **Rationale:** Compared to $V=8,192$, this reclaims **$1.07\text{ MB}$ of RDRAM**, providing immediate buffer headroom for KV cache stability while keeping token fertility within $10\%$ of full vocabulary models.

### Recommendation 2: High-Performance Candidate (Factorized $V=8,192$)
- **Configuration:** Adopt ALBERT-style factorized embedding parameterization with $d_{\text{emb}} = 128$.
  - Matrix 1: $E_{\text{base}} \in \mathbb{R}^{8,192 \times 128}$ ($532.5\text{ KB}$ in `b1_q14`).
  - Matrix 2: $E_{\text{proj}} \in \mathbb{R}^{128 \times 512}$ ($33.3\text{ KB}$ in `b1_q14`).
- **Physical Allocation:** **$0.57\text{ MB}$ total RDRAM footprint**.
- **Performance:** Slashes LM head compute latency from $8.39\text{ ms}$ to **$2.23\text{ ms}$**, enabling the model to comfortably hit $>6.5\text{ tokens/second}$ in resident configurations.

### Recommendation 3: Implement In-Flight Top-8 RSP Microcode
- Author `rsp_lm_head_topk.S` utilizing the existing `unpack_4words` pipeline from `rsp_gemv_i4v.S`.
- Fuse candidate comparison (`VGE`) and insertion into a resident 8-entry DMEM buffer.
- Eliminate the 16 KiB RDRAM buffer and completely bypass CPU-side softmax scanning.

### Recommendation 4: Tokenizer Pipeline Execution
- Train a Byte-Fallback BPE tokenizer on a $55\%$ FineWeb-Edu / $35\%$ TinyStories / $10\%$ instruction corpus.
- Ensure strict inclusion of all 256 single-byte primitives (`<0x00>` to `<0xFF>`) before building merges up to $V=4,096$.
- Validate held-out token fertility on TinyStories validation sets to ensure average fertility $\le 1.65$ tokens/word.

---

## 6. References

1. Press, O., & Wolf, L. (2017). "Using the Output Embedding to Improve Language Models." *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2017)*, pp. 157–163.
2. Inan, H., Khosravi, K., & Socher, R. (2017). "Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling." *International Conference on Learning Representations (ICLR 2017)*.
3. Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2020). "ALBERT: A Lite BERT for Self-Supervised Learning of Language Representations." *International Conference on Learning Representations (ICLR 2020)*.
4. Sun, Z., Yu, H., Song, X., Liu, R., Yang, Y., & Zhou, D. (2020). "MobileBERT: a Compact Task-Agnostic BERT for Resource-Constrained Devices." *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020)*, pp. 2158–2170.
5. Yang, Z., Dai, Z., Salakhutdinov, R., & Cohen, W. W. (2018). "Breaking the Softmax Bottleneck: High-Rank Language Modeling." *International Conference on Learning Representations (ICLR 2018)*.
6. Gao, J., Xing, L., Zheng, Y., & He, X. (2019). "Representation Degeneracy Problem in Training Natural Language Generation Models." *International Conference on Learning Representations (ICLR 2019)*.
7. Tao, C., Liu, Q., Long, X., Muennighoff, N., Wan, Z., Luo, P., Lin, M., & Wong, N. (2024). "Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies." *Advances in Neural Information Processing Systems (NeurIPS 2024)*, arXiv:2407.13623.
8. Sennrich, R., Haddow, B., & Birch, A. (2016). "Neural Machine Translation of Rare Words with Subword Units." *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL 2016)*, pp. 1715–1725.
9. Kudo, T. (2018). "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates." *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2018)*, pp. 66–75.
10. Silicon Graphics, Inc. / Nintendo Co., Ltd. (1996). *Nintendo 64 RSP Programmer's Guide*.
11. NEC Electronics. (2000). *VR4300, VR4305, VR4310 64-Bit Microprocessor User’s Manual*, 7th Edition.
