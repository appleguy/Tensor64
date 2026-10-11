# Tensor64 Senior ML Modeling & Hardware Co-Design Handoff
**Date:** 2026-10-11 08:30 PDT  
**Target Next Agent:** Claude 3.5 Sonnet / Opus 5.5 (Senior ML Modeling & Architecture Principal)  
**Hardware Authority:** Nintendo 64 Console (`SC64A9NQ69`) + SummerCart64 v2.20.2  
**Compute Authority:** Dedicated Dual-GPU Server `ssh wrx80` (Sabrent 2TB `T:\`, NVIDIA RTX 4090, CUDA 12.4)  
**Primary Repository:** `/Volumes/NVM/AI Coding Projects/Tensor64` (`main` branch only)  

---

## 📋 Copyable Resumption Block (Single-Click Restore)

```markdown
You are pair programming as the Senior ML Modeling & Architecture Principal on the Tensor64 project.
The target is a high-intelligence, 1990s-persona LLM running on physical Nintendo 64 (8 MB RDRAM) with SummerCart64 streaming at 1.0–2.0 tokens/second.

AUTHORITATIVE STATE & ACTIVE SKILLS:
- Branch: main only at /Volumes/NVM/AI Coding Projects/Tensor64. Always verify git status before mutating.
- Core Skills to Read First:
  * `z-agent-tensor64-hil`: Hardware-in-the-loop co-design ground truth, 14.0 MB/s PI bus limit, MicroSD engrams, SRAM telemetry lifecycle.
  * `z-agent-wrx80-inference`: Windows WRX80 compute rules, RTX 4090 training stack, and mandatory checkpoint persistence.
  * `z-agent-delegate-efficiently`: Delegate mechanical scans to `flash_lite` / `flash` sub-agents.
- Context & Reference Documents:
  * Master Co-Design Handoff: `docs/HANDOFF_ML_CODESIGN_AND_ARCHITECTURE_2026-10-11.md`
  * Complete Chat Transcript: `docs/transcripts/2026-10-11-hil-codesign/TRANSCRIPT.md`
- Active Training Node: `ssh wrx80` with RTX 4090 and Python virtualenv at `T:\z-scratch\t64q1-venv\Scripts\python.exe`.

OPERATING RULES FOR OPUS 5.5:
1. Strict Context Control: Delegate heavy file grepping, research lookups, and log formatting to cheaper sub-agents (`flash_lite` or `flash`). Never dump multi-megabyte logs into context.
2. Ground Truth Rule: Physical N64 SRAM telemetry captured over SC64 USB is the sole ground truth for execution timing. Ares emulator is strictly for control-flow sanity checks.
3. Compute Priority & Persistence: Keep the WRX80 RTX 4090 busy. All future training runs MUST pass `--save-dir` to `speculative_experiments.py` so periodic/final `.pt` checkpoints and evaluation generations are persistently saved to disk. Never run ephemeral training passes.

CURSOR TASK:
Resume at Phase 1 of the Cursor Plan in `docs/HANDOFF_ML_CODESIGN_AND_ARCHITECTURE_2026-10-11.md`: review the 10,000-step training data, synthesize the unified "T64-CS Hybrid" (Recurrent Core + Sparse MoE + MicroSD Engram) architecture, and launch the next training phase on WRX80.
```

---

## 1. Executive Summary & Problem Framing

The Tensor64 project aims to run the smartest possible language model on real 1996 Nintendo 64 hardware (NEC VR4300 CPU @ 93.75 MHz, SGI Reality Coprocessor/RSP @ 62.5 MHz, 8 MiB RDRAM) using cartridge bus weight streaming from a SummerCart64 flashcart.

Our design target is **$1.0 \text{ to } 2.0\text{ tokens/second}$**, prioritizing **maximum language quality, reasoning coherence, and conversational depth** over raw speed. 

We have just completed a pivotal physical hardware benchmarking sprint and a 10,000-step ML training sweep on WRX80. This handoff provides the exact physical ground truth, empirical data, model outputs, and open questions needed for your ML expertise to define the final unified architecture.

---

## 2. Empirical Physical Hardware Ground Truth

All numbers below were measured directly on real console hardware (**Nintendo 64 NTSC with SummerCart64 `SC64A9NQ69`** running Libdragon and custom low-level telemetry harnesses):

### 2.1 The PI Cartridge Bus Ceiling: Root Cause of the "23.8 MB/s" Myth
For weeks, early design docs assumed a $\approx 23.8\text{ MB/s}$ cartridge streaming budget. Our post-reset hardware sweep isolated the exact physical bottleneck:
- **The Origin of $23.8\text{ MB/s}$:** The advertised $23.8\text{ MiB/s}$ ($25.0\text{ MB/s}$) figure describes the **internal MicroSD/USB transfer to the SummerCart64 onboard FPGA/SDRAM** ($50\text{ MHz} \times 4\text{-bit bus} / 8$). It is NOT the N64 cartridge slot rate.
- **The N64 Peripheral Interface (Domain 1):** The cart edge connector is a 16-bit multiplexed bus driven by the N64 RCP at $62.5\text{ MHz}$. Each 16-bit read takes $(\text{PWD} + 1) + (\text{RLS} + 1)$ cycles.
- **Physical Timing Sweep Results:**
  - **Boot Default (`pwd=18, rls=3`):** Capped at **$5.00\text{ MB/s}$**.
  - **Conservative Fast (`pwd=7, rls=1`):** Reaches **$11.35\text{ MB/s}$**.
  - **Aggressive Peak (`pwd=5, rls=1`):** Hits **$13.99\text{ MB/s}$** ($17.87\text{ ms}$ per $256\text{ KiB}$ transfer).
  - Setting $\text{PWD} < 5$ violates trace setup/hold times on physical cartridges, locking the console.
- **Streaming Budget Per Token:**
  - **At $1.0\text{ tok/s}$ ($1,000\text{ ms}$ budget):** Max **$14.0\text{ MB}$** weights/data streamed per token.
  - **At $1.5\text{ tok/s}$ ($667\text{ ms}$ budget):** Max **$9.3\text{ MB}$** streamed per token.
  - **At $2.0\text{ tok/s}$ ($500\text{ ms}$ budget):** Max **$7.0\text{ MB}$** streamed per token.
- **Granularity Penalty:** Slabs $< 4\text{ KiB}$ incur up to a $21\%$ overhead due to DMA register setup and cache invalidate penalties. Streaming must be batched into contiguous blocks $\ge 16\text{ KiB}$.

### 2.2 MicroSD Card Random Engram Access
We evaluated whether the SummerCart64 MicroSD slot can serve as a massive external non-parametric memory (engrams / fact store) without holding weights:
- **Random 512B Read to RDRAM (`cart_card_rd_dram`):** Median **$793\ \mu\text{s}$**, p99 **$897\ \mu\text{s}$**.
- **Top-2 Dual-Slot Retrieval ($1024\text{ B}$ total):** Median **$1.59\text{ ms}$**, Max **$1.80\text{ ms}$**.
- **Under 100% Saturated PI DMA Contention:** SD read latency increases to **$5.26\text{ ms}$**.
- **Architectural Takeaway:** Even under worst-case bus contention, fetching Top-2 engram slots takes only $\approx 5.26\text{ ms}$ ($\le 1.0\%$ of the per-token budget). MicroSD engram storage is **100% hardware-viable**.

---

## 3. Latest Training Results & Candidate Performance

### 3.1 195,000-Step Baseline Checkpoint (`T64-Q1`, 95M params)
Trained on a mixed corpus (FineWeb + TinyStories + Instruct) with INT4 Quantization-Aware Training (QAT):
- **Tokens Seen:** $6.38\text{ Billion tokens}$.
- **Final Validation NLL:** TinyStories: **$1.224$**, Instruct: **$2.108$**, FineWeb: **$3.127$**.
- **Simulated N64 NLL:** **$1.2244$** (INT4 exact emulation matches FP32 within $0.0001$ NLL).
- **Physical Decoder Verification:** Executed on real N64 at **$0.940\text{ tok/s}$** average with $100\%$ bit-exact token match vs PyTorch reference.
- **Sample Generation:**
  > *"Once upon a time, in a small village, there was a little boy named Tim. Tim was a happy boy who loved to play with his friends. One day, he saw a big wreck in the woods. The wreck was..."*

### 3.2 10,000-Step Comparative Architecture Sweep (`speculative_extended_reads.json`)
We trained 4 distinct model topologies under identical conditions on TinyStories ($87.5\text{M}$ tokens train / $203\text{K}$ tokens val, sequence length 128, batch size 16):

| Rank | Candidate Architecture | Total Params | Active Params / Tok | Final Val NLL | Final Val PPL | Training Speed | Footprint in INT4 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **T64-Dense-Baseline** | $32.4\text{M}$ | $32.4\text{M}$ | **$1.901$** | **$6.69$** | $68,454\text{ tok/s}$ | $16.2\text{ MB}$ |
| **#2** | **T64-Recurrent-4L-Loop3** | **$15.5\text{M}$** | $15.5\text{M}$ | **$1.915$** | **$6.79$** | $53,807\text{ tok/s}$ | **$7.7\text{ MB}$** |
| **#3** | **T64-MoE-16Exp-Top2** | $136.7\text{M}$ | $17.1\text{M}$ | **$1.921$** | **$6.83$** | $13,252\text{ tok/s}$ | $68.3\text{ MB}$ (cart) |
| **#4** | **T64-Engram-Hybrid** | $52.4\text{M}$ | $32.4\text{M}$ | **$1.928$** | **$6.88$** | $56,893\text{ tok/s}$ | $26.2\text{ MB}$ |

### 3.3 Concrete Architectural Discoveries from Training
1. **Recurrent Depth is a Superpower:** The **15.5M Recurrent-4L-Loop3** model achieved virtually the same perplexity as the 32.4M dense model ($6.79$ vs $6.69$), despite having **less than half the weight parameters** ($7.7\text{ MB}$ in INT4). It can be streamed across the PI bus in just **$550\text{ ms}$**!
2. **MoE Top-2 Routing:** Reached $6.83$ perplexity while activating only $17.1\text{M}$ parameters per token. In a cartridge with 64 MB SDRAM, we can house up to 64 or 128 experts and stream only the selected 2 experts per layer on-the-fly.
3. **Engram Retrieval:** Provides instant non-parametric factual retrieval with zero parameter inflation on the compute core.

---

## 4. Architectural Co-Design Synthesis: The "T64-CS Hybrid"

The user's core design requirement is:
> *"Is there an architecture that does keep the PI bus busy nearly 100% of the time, whether with traditional weights, experts, KV cache, engrams, or other? Target is between 1 to 2 tokens per second, maximizing intelligence."*

At $1.5\text{ tok/s}$ ($667\text{ ms}$ per token) and $14.0\text{ MB/s}$ physical PI throughput, we have a **$9.3\text{ MB}$ streaming budget per token**.

### Proposed Pipeline Schedule (Continuous Bus Overlap):
```mermaid
sequenceDiagram
    autonumber
    participant PI as PI Bus DMA (14 MB/s)
    participant SD as MicroSD Card
    participant RSP as RSP / CPU Compute
    participant RDRAM as RDRAM Buffers (8 MB)

    Note over PI,RSP: Layer L Compute Window (250 ms)
    RSP->>RDRAM: Compute Layer L Attention & FFN Ping Buffer
    PI->>RDRAM: Stream Layer L+1 Weights to Pong Buffer (3.5 MB)
    
    Note over PI,RSP: Attention & Softmax Window (150 ms)
    RSP->>RDRAM: Compute Softmax & QK^T
    SD->>RDRAM: Stream Top-2 Engram Slot (512 B, 1.6 ms)
    PI->>RDRAM: Stream Next MoE Selected Expert (2.0 MB)
    
    Note over PI,RSP: Context / History Window (150 ms)
    RSP->>RDRAM: Update Token States
    PI->>RDRAM: Stream Offloaded Historical KV Cache Pages (2.0 MB)
    
    Note over PI,RSP: Vocabulary Head Reduction (117 ms)
    RSP->>RDRAM: Compute Argmax / Sampler
    PI->>RDRAM: Stream Output Projection Head Matrix (1.8 MB)
```
Total streamed per token = **$9.3\text{ MB}$ ($100\%$ bus duty cycle)**.

---

## 5. Domain & Persona Specialization: 1990s Assistant

Per user directive, we have eliminated dense SGI low-level programming manuals from the fine-tuning corpus. Instead, we are pivoting to:
- **Assistant Persona:** A nostalgic, witty, helpful late-1990s to early-2000s desktop assistant (think Encarta, Clippy, early tech support, vintage gaming enthusiast, friendly guide). See [`persona/1990S_EARLY_2000S_ASSISTANT_SPEC.md`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/persona/1990S_EARLY_2000S_ASSISTANT_SPEC.md).
- **Corpus Generation:** [`training_material/synthesize_retro_persona.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/training_material/synthesize_retro_persona.py).
- **Goal:** High conversational charm, retro gaming secrets (Super Mario 64, GoldenEye, Ocarina of Time), 90s PC troubleshooting (Sound Blaster jumpers, Voodoo Glide, ScanDisk/Defrag), and Encarta-style encyclopedia summaries.

### 5.1 Canonical 15-Prompt Evaluation Suite (`persona/retro_persona_eval_set.json`)
To objectively track persona adoption and prevent degeneration, we implemented an automated evaluation harness ([`experiments/t64_quality/eval_persona_quality.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/eval_persona_quality.py)) covering 5 domains:
1. **Persona & Tone:** Greetings, retro troubleshooting, tone authenticity.
2. **Nintendo 64 & Gaming Lore:** Expansion Pak requirements, SM64 120-star Yoshi secret, cartridges vs CD-ROM trade-offs.
3. **90s PC Hardware & Multimedia:** 3dfx Voodoo 2 3D acceleration, Sound Blaster 16 Port 220 IRQ 5 DMA 1 settings, 1.44 MB floppy vs 650 MB CD-ROM.
4. **Dial-Up Internet & Culture:** 56k V.90 modem handshakes, Netscape Navigator HTML surfing, IRC/ICQ nostalgia.
5. **Encarta Encyclopedia QA:** NASA Space Shuttle missions, T-Rex paleontology, Solar System planets.

### 5.2 Baseline Evaluation Results on Current Checkpoint (`checkpoint_latest.pt`):
> **Correction (2026-10-11, protocol v2):** the originally published **1.5 / 100** score is void. The v1 harness looked for `model_state_dict`, but this checkpoint stores weights under `model`; with `strict=False` every weight was skipped and a *randomly initialized* network was scored (hence the `::::` output). The checkpoint *was* trained on 25M tokens of Alpaca data in `User:/Assistant:` format.

Strict-loading re-evaluation (INT4 fake-quant on, 3 seeded samples/prompt, 96 new tokens):
- **Overall 38.2 / 100**; held-out items 39.3; seen-topic items 37.0.
- Observed failure mode: fluent dialog, but generic Alpaca voice ("As an AI, I do not have...") and factual errors (Space Shuttle "launched in 1958", T-Rex "6000 B.C.").
- Metric caveat: ~30 points come from the trigram-diversity term alone; keyword hits do not check factual correctness.
- **Report Location:** [`results/PERSONA_EVAL_REPORT.md`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/results/PERSONA_EVAL_REPORT.md).
- **Target Goal:** persona score **$\ge 75 / 100$**, judged primarily on the *held-out* split (7 of 15 items overlap the 19-pair synthetic persona pool).

---

## 6. Sub-Agent Delegation & Context Budget Guidelines

To preserve Opus 5.5's reasoning budget:
- **Mechanical Code Search / File Inspection:** Delegate to sub-agent `TypeName="research"`, `Model="flash"` or `Model="flash_lite"`.
- **Background Training Polling:** Do not loop in context. Use `manage_task` or check progress files periodically.
- **Direct Execution:** Run short python commands on WRX80 using persistent or background commands.
- **Reporting:** Keep status updates concise; format data as structured markdown tables.

---

## 7. Immediate Next Steps: The Cursor Plan

### Phase 1: Review & Model Synthesis (Immediate)
Status 2026-10-11: Phases 1-2 done; see [`docs/T64CS_HYBRID_DESIGN_AND_50K_STUDY_2026-10-11.md`](T64CS_HYBRID_DESIGN_AND_50K_STUDY_2026-10-11.md) for design, budget and live run cursor.

- [x] Review `experiments/t64_quality/speculative_experiments.py` and `speculative_extended_reads.json`.
- [x] Synthesize the unified **T64-CS Hybrid** architecture topology in PyTorch:
  - Base: 4 physical layers with 3 recurrence loops (12 effective depth).
  - FFN: 16-to-32 experts with Top-2 router.
  - Memory: MicroSD-backed Engram lookup layer.
- [x] Calculate the exact parameter footprint and INT4 memory budget for 64 MB Cart SDRAM.

### Phase 2: Launch Extended WRX80 Training Runs
- [x] Script a 50,000-step training run for the synthesized T64-CS Hybrid model on `ssh wrx80`.
- [x] Add the 1990s assistant persona dataset into the data loader mixture.
- [x] Implement checkpoint saving (`.pt`) and evaluation prompt generation every 5,000 steps.

### Phase 3: Hardware Pipeline Co-Design
- [ ] Update `benchmarks/n64/t64_q1_decoder.c` to support the double-buffered streaming loop.
- [ ] Test the integrated streaming decoder on physical N64 hardware.

---

## 8. Deep Research Copy Blocks for the User

If you need deeper external theoretical research, you can ask the user to run these prompts:

```markdown
### Deep Research Request 1: Recurrent Transformers with Step Adapters
"Please conduct a deep research investigation into modern looped/recurrent transformer architectures (such as Universal Transformers, ALBERT, Thinking Like Transformers, and Looped Transformers with iteration-specific LayerNorm/step embeddings). What is the optimal parameter allocation between shared core weights and step-specific adapter weights to maximize perplexity per parameter under a strict memory budget?"
```

```markdown
### Deep Research Request 2: Ultra-Low Latency Non-Parametric Retrieval (Engrams)
"Please conduct a deep research investigation into Non-Parametric Engrams and external slot-based memory augmentation for small language models (SLMs). Specifically, focus on hashed n-gram lookup, dense retrieval without backprop through the memory store, and how to gracefully integrate a 512-byte slot embedding directly into the residual stream of an attention layer."
```
