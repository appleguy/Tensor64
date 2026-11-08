# Leading Architectural Theory: Engram Retrieval on MicroSD with 64 MiB Cartridge Neural Core (`T64-Engram-SD`)

**Document Version:** 1.0.0  
**Date:** 2026-10-10  
**Status:** **Leading Theory (Primary P0 Architecture)**  
**Target Hardware:** Nintendo 64 (NEC VR4300 CPU @ 93.75 MHz, SGI RSP @ 62.5 MHz, 8 MiB RDRAM Expansion Pak) + SummerCart64 (64 MiB SDRAM + 4-bit 50 MHz MicroSD Host Controller)  
**Throughput Target:** 1.0 to 2.0 tokens per second (human-readable CRT assistant operating point)  

---

## Current storage contract and trained-export plan

The owner reconfirmed **`T64-Engram-SD`**: the persistent Engram bank belongs
on **MicroSD**, not in the 64 MiB cartridge SDRAM. Cartridge-resident Engrams
are **Variant B (`T64-Engram-ROM`)**, not an implicit replacement for this
leading design. Temporary SD/PI transfer staging is distinct from storing the
whole bank in SDRAM. Earlier latency/fully-hidden-I/O statements below describe
their original proposals or measured workloads, not a guarantee for a trained
16K deployment.

The historical L110 compact-ROM runs prove that particular control's decoder
and replay path. Their prompt-specific tables do not support arbitrary visitor
prompts, but a full table exceeding cartridge SDRAM is **not** a reason to
compact the SD bank to those prompts or abandon Engram in the leading design.
The Oct 15 control is documented in
[`2026-10-15_engram_e2e_integration_v1.md`](research_notes/2026-10-15_engram_e2e_integration_v1.md);
the subsequent SD implementation is in
[`2026-10-16_microsd_engram_architecture_v1.md`](research_notes/2026-10-16_microsd_engram_architecture_v1.md).

For the trained export:

- Export checkpoint/tokenizer-bound Engram rows and their index to an SD bank,
  reusing `codesign/tools/build_sd_engram_bank.py` and
  `benchmarks/n64/sc64_sd_engram.{h,c}` where their actual formats match.
  Preserve all trained lookup coverage; do not select only rows touched by the
  demonstration prompts. Adapt formats explicitly rather than assuming an
  older bank packer accepts the new model.
- Keep the backbone, input/head assets and declared staging regions in the
  cartridge layout. Account for SD bank extents/index/reserved regions
  separately from cartridge capacity, and include live staging/cache bytes in
  the RDRAM budget. The layout v2 schema supports both tiers; it does not choose
  the model's backing tier for us.
- Wire actual SD retrieval/fusion into the trained decoder and its CPU oracle,
  coordinating the input-row PI reader, Engram reads and existing SD/PI jobs.
  A synthetic Ares path that skips SD, or mocked hold/reset tests, does not
  establish this integration or physical latency.
- Run the existing final-student replay, fit, five sustained physical trials
  and visitor panel on that SD-backed export. Measure the resulting token
  throughput; do not transfer compact-ROM control timing to the SD bank.

## 1. Executive Summary & Architectural Motivation

### Why this is the Leading Theory
Small Language Models (SLMs) in the 8M to 25M parameter regime face a fundamental representational constraint: **they have sufficient capacity for grammatical fluency, conversational syntax, and dialogue persona, but severely lack capacity for broad factual recall**. When forced to memorize encyclopedic knowledge in their weights, small models suffer from catastrophic forgetting, hallucinations, and degraded reasoning.

The **T64-Engram-SD** architecture resolves this fundamental tradeoff by establishing a clean **separation of concerns**:
1. **Parametric Reasoning Core (64 MiB Cartridge SDRAM):** Stores the neural backbone (attention heads, feed-forward layers, router networks, embeddings, and LM head), streamed over the 11.68 MB/s Parallel Interface (PI) into RDRAM double-buffers.
2. **Non-Parametric Knowledge Bank (512 MB to 16 GB MicroSD Card):** Stores millions of frozen, pre-computed $n$-gram associative memory vectors ("engrams"), retrieved dynamically via single-sector DMA without consuming cartridge SDRAM.

```
+----------------------------------------------------------------------------------------------------+
|                                    T64-ENGRAM-SD MEMORY HIERARCHY                                  |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  [Tier 2: MicroSD Storage]              [Tier 1: Cartridge SDRAM]           [Tier 0: N64 RDRAM]    |
|   512 MB - 16 GB Non-Parametric          64 MiB Parametric Neural Core       8 MiB Working Memory  |
|                                                                                                    |
|   +--------------------------+           +--------------------------+        +-------------------+ |
|   | 8M+ Engram Slot Vectors  |           | 10-24M Param INT4/QAT    |        | 2.8 MB Ping-Pong  | |
|   | (512B - 1KB sector LBA)  |           | Model Weights & Headers  |        | 4.1 MB Hot Cache  | |
|   +--------------------------+           +--------------------------+        | 0.5 MB Activ/KV   | |
|                 |                                      |                     | 0.6 MB OS/FB/Code | |
|                 | SC64 50 MHz SDIO                     | PI Bus DMA          +-------------------+ |
|                 | (~22 MB/s, 300 µs)                   | (11.68 MB/s)                  ^           |
|                 v                                      v                               |           |
|         [Cartridge SDRAM Staging] -------------> [PI DMA Transfer] --------------------+           |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

---

## 2. Quantitative Timing & Zero-Stall Overlap Pipeline

### 2.1 The Time Budget
At the target generation rate of **1.0 to 2.0 tokens/second**, the time per token step is:
- At $1.0\text{ tok/s}$: **$1,000\text{ ms}$** budget per token.
- At $1.5\text{ tok/s}$: **$667\text{ ms}$** budget per token.
- At $2.0\text{ tok/s}$: **$500\text{ ms}$** budget per token.

### 2.2 MicroSD Engram Retrieval Latency
On SummerCart64, the MicroSD card is driven by the FPGA's hardware SD host controller (`fw/rtl/sd/`) over a 4-bit 50 MHz bus ($25.0\text{ MB/s}$ raw, $\approx 22\text{ MB/s}$ effective):
1. **Command Dispatch:** N64 CPU writes SD LBA and target SDRAM address to SC64 MMIO (`0x1FFF_0000`): **$< 1\ \mu\text{s}$** ($\approx 50$ CPU ticks).
2. **SD Flash Seek Latency ($t_{\text{access}}$):** MicroSD controller random sector access: **$150\ \mu\text{s}\text{ to }400\ \mu\text{s}$**.
3. **SD Wire Transfer (512 B to 1 KiB):** Streamed into Cartridge SDRAM staging buffer: **$20.5\ \mu\text{s}\text{ to }45\ \mu\text{s}$**.
4. **PI DMA into RDRAM:** 512 bytes transferred from Cartridge SDRAM to N64 RDRAM at 11.68 MB/s: **$43.8\ \mu\text{s}$**.
5. **Total End-to-End Retrieval Time:** **$\mathbf{0.25\text{ to }0.65\text{ ms}}$ ($\mathbf{< 1\text{ ms}}$)**.

$$\frac{T_{\text{engram}}}{T_{\text{token}}} = \frac{0.65\text{ ms}}{500\text{ to }1,000\text{ ms}} = \mathbf{0.065\% \text{ to } 0.13\% \text{ of step time}}$$

### 2.3 The Overlap Schedule
Because Engram addressing uses **token $n$-gram hashes** ($g_t = (x_{t-1}, x_t)$):
- The sector address on the SD card is known at **cycle 0 of step $t$**, immediately upon sampling the previous token $x_t$.
- The CPU dispatches the non-blocking SD read command before beginning Layer 0.
- While the SD controller streams the 512-byte sector into the Cartridge SDRAM staging area over the next $\approx 300\ \mu\text{s}$, the CPU and RSP begin computing Layer 0.
- By the time the model reaches the fusion layer (Layer 2 or 3, $\approx 150\text{ ms}$ later), the engram data has been sitting in Cartridge SDRAM, ready for an instant $44\ \mu\text{s}$ PI DMA.
- **The SD card retrieval is 100% hidden behind early layer computation.**

---

## 3. Mathematical Formulation of Engram Retrieval & Fusion

### 3.1 Deterministic Token $n$-Gram Addressing
Let the sequence of generated token IDs be $x_1, x_2, \dots, x_t$.
We construct bi-gram and tri-gram hashes using a canonical fast hash (MurmurHash3 or FNV-1a):

$$h_2(t) = \text{Hash}(x_{t-1}, x_t) \pmod{M_2}$$
$$h_3(t) = \text{Hash}(x_{t-2}, x_{t-1}, x_t) \pmod{M_3}$$

The physical sector on the MicroSD card is calculated via direct $O(1)$ indexing:
$$\text{LBA}(t) = \text{LBA}_{\text{base}} + \lfloor \frac{h(t) \times S_{\text{entry}}}{512} \rfloor$$

Where each engram entry contains:
- A $d_{\text{engram}}$-dimensional vector (e.g., $d=64$ or $128$ in INT8 = 64 to 128 bytes).
- A 16-bit key fingerprint / signature to verify match confidence and reject hash collisions.
- A 16-bit learned scalar scale / prior weight.

### 3.2 Gated Residual Fusion
At the designated fusion layer (typically Layer 2 or Layer 3):
1. The retrieved engram vector $e_t \in \mathbb{R}^{d_{\text{engram}}}$ is projected to model dimension $d_{\text{model}}$ via learned matrix $W_V$:
   $$v_t = W_V e_t$$
2. A context-dependent confidence gate $g_t \in [0, 1]$ is computed from the current hidden state $h_t$ and the engram key $k_t$:
   $$g_t = \sigma\left( \frac{\langle \text{RMSNorm}(h_t), \text{RMSNorm}(W_K e_t) \rangle}{\sqrt{d_{\text{model}}}} + b_g \right)$$
3. The engram is merged into the residual stream:
   $$h'_t = h_t + g_t \odot v_t$$
4. **Safety Fallback:** If the fingerprint check fails, or if an SD timeout occurs, the gate is set to $g_t = 0$, guaranteeing that the parametric backbone continues generating without corruption.

---

## 4. Hardware Safety Rules on SummerCart64

To ensure physical stability on N64 hardware (`SC64A9NQ69`), the following rules are enforced:

1. **Rule 1: Contiguous Single-Sector / Small-Bundle Fetches ($k \le 1\text{ to }4$):**
   - MicroSD random read latency is amortized only when reading contiguous sectors.
   - We strictly disallow multi-probe pointer-chasing, graph navigation (HNSW), or scattered random reads on the SD card.
2. **Rule 2: Bus Preemption Avoidance (`memory_arbiter.sv`):**
   - The N64 PI bus has strict priority over SD DMA. A continuous PI DMA $>327\ \mu\text{s}$ will stall the SD controller and risk overflowing the 8 KiB SD RX FIFO.
   - *Mitigation:* Issue the non-blocking SD read during the inter-token boundary or before large layer weight DMAs begin. Since SD read takes $\approx 300\ \mu\text{s}$, it finishes before large weight streaming bursts.
3. **Rule 3: Separate Staging Arena in Cartridge SDRAM:**
   - Reserve a dedicated 64 KiB buffer at the top of Cartridge SDRAM (`0x13F0_0000` to `0x13F1_0000`) for SD sector staging, keeping it isolated from model weight addresses.

---

## 5. Active Alternatives & Comparative Variants

While **T64-Engram-SD** is the Leading Theory, the project maintains four active benchmark variants for comparative ablation:

| Variant | Architecture | Memory Placement | Advantages | Tradeoffs |
| :--- | :--- | :--- | :--- | :--- |
| **Leading Theory (`T64-Engram-SD`)** | Parametric backbone + Non-parametric engram table | 64 MB Cartridge SDRAM (weights) + 512 MB MicroSD (engrams) | Millions of factual engrams; zero weight-capacity penalty; 100% hidden SD I/O. | Requires SD controller initialization and LBA indexing logic. |
| **Variant A (`T64-MoE-64MB`)** | Sparse Mixture-of-Experts (16-32 experts, Top-2) | Entirely within 64 MB Cartridge SDRAM | Pure flat ROM; no SD card dependency; high parameter capacity (64M params in ROM). | Active parameter budget capped to 64 MB; no external factual knowledge bank. |
| **Variant B (`T64-Engram-ROM`)** | Parametric core + ROM-banked engram table | 48 MB weights + 16 MB engrams in Cartridge SDRAM | Simpler single-bus DMA (all over PI bus); zero SD preemption hazards. | Engram bank is constrained to $\approx 250\text{k}$ entries instead of 8M+ entries. |
| **Variant C (`T64-Loop-Recurrent`)** | Looped recurrent attention core + Streamed FFN | 3.3 MB core pinned in RDRAM + 60 MB FFN/MoE streamed from cart | Maximizes generation speed ($>2.5\text{ tok/s}$); reduces PI streaming traffic. | Severe parameter bottleneck in attention layers; less expressive representations. |
| **Variant D (`T64-BitNet-Ternary`)** | BitNet b1.58 ternary ($\{-1, 0, +1\}$) | 64 MB Cartridge SDRAM | Eliminates multiplication; $2\times$ parameter density (128M params in 64 MB); high speed. | Requires specialized QAT pretraining from scratch; quantization noise. |

---

## 6. Next Implementation Steps for the Leading Theory

1. **Engram Table Generator:** Author `tools/generate_sd_engram_bank.py` to index Wikipedia/Encarta factual n-grams into a binary LBA image.
2. **C Harness Integration:** Add `sc64_sd_engram_prefetch()` to `benchmarks/n64/` using SC64 command `'s'` (`CMD_ID_SD_READ`).
3. **Physical Validation on Hardware:** Measure the exact microsecond duration of `CMD_ID_SD_READ` on `SC64A9NQ69` to verify the predicted $300\ \mu\text{s}$ read latency.
