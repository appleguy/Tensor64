# Tensor64 User & Owner Requirements

**Authoritative Mandate**: 2026-10-10  
**Status**: ACTIVE — Highest Priority Guidance for Architecture & Co-Design

This document records the authoritative user and owner requirements for the Tensor64 project. All agents, architectural proposals, training pipelines, and physical decoder implementations must adhere to these directives.

**Added in requirements review (owner orders):** Super VL Base-BF16 teacher checkpoint dropped (unrun, unscored, no further research). Nemotron-3.5-Lightning teacher quant and logit-cache work is authorized, 4090 first, and both 4090s may be used; 3090 later in a GLM-offline window. Paid generation of corpora still needs per-use permission (global approvals rule).

## 0. Owner parameter-budget rule (November 11, 2026): no hard parameter cap, fill each tier

There is no fixed parameter cap such as "about 100M". The goal is to fit as many parameters as each memory tier holds, each at a principled, tuned quantization precision:
- the recurrent core in RDRAM;
- experts in SC64 SDRAM;
- Engram on the SD card.

Every byte of RDRAM that is freed goes to a bigger core or resident model. Engram can shrink if it is too big relative to the useful gain, but more Engram capacity may also be harmless; that is an open question for measurement. This split is the working concept only: the overall architecture stays open to change.

## 0. Owner GPU1/GPU2 execution authority (November 2, 2026, evening)

**Owner direction:** Act decisively on the WRX80's independent **GPU1 RTX 4090** and **GPU2 RTX 3090** for useful Tensor64 teacher-specific tokenizer, student and GPU research. They are independently task-admittable 24GiB devices, **not a single model-split pool**. The owner authorizes directly claiming these GPUs through the existing task-scoped canonical exclusive-file CAS lease and native WRX queue admission after verifying live GPU UUID, real VRAM/process occupancy, driver/event health, host reservations and active owners. Clear any **proven stale** GPU1/GPU2 lease after inspecting its original run and recovery receipt; a lease currently marked `free` is already cleared and must not be gratuitously modified. Do not request new per-experiment owner approval for safe, reversible, already-authorized training or research solely because the CPU is busy. Keep heavy CPU preprocessing bounded and use native Windows GPU compute when actually admitted. Never create a standing inference reservation, start paid inference, or steal the GPU0 DeepSeek slot. Preserve any genuine GPU1/GPU2 job that starts before admission; wrx-lead hardware/driver stops, existing Tensor64 training ownership, SC64 locks and data-integrity gates are **real safety constraints, not discretionary permission bottlenecks**.

**Live incident at this directive:** On WRX80 driver **617.14** the ledger marked GPU1/GPU2 free, Tensor64 queues empty, GPU1 ~50MiB display allocation and GPU2 0MiB; privileged administrator was available. Windows `nvlddmkm` error Event153 records **1310305** (`GPUID:100`, apparently the PCI `01:00.0` GPU0 on 2026-11-02 18:11:58 UTC) and **1307116** (`GPUID:7000`, apparently PCI `70:00.0` GPU2 on 2026-11-02 05:31:36 UTC), plus numerous corrected WHEA-Logger Event17 PCIe errors, primarily AMD root port/LSI SAS path and two on GPU1 `02:00.0`. Apparent GPUID-to-PCI attribution is not vendor-proven. A blanket driver restart is NOT assumed to fix link/power/firmware errors; while GPU0 has an active DeepSeek context do not restart all NVIDIA drivers or reboot just to clear an old event. Diagnose and, when warranted, perform only scoped device-specific recovery with independently verified process isolation and health. **Owner update (later on November 2): retire historical WHEA/driver-event log vetoes for GPU launches.** Corrected PCIe events, unrelated GPU0 errors and old device-log records are diagnosis/telemetry, not automatic denial of GPU1/GPU2 work. GPU1 RTX 4090 is the preferred fastest/stablest target per owner; GPU2 RTX 3090 is independently usable. Keep genuine live UUID/occupancy/process, exclusive CAS lease, Tensor64 queue/PAUSE, thermal, VRAM and disk-reserve checks; respond to verified current target device failures rather than event-record ceremony. Do not reset GPU0, erase the historical records, override a genuine active owner or launch on a device that actually fails live checks.

## 0. Owner tokenizer deployment rule (November 2, 2026): N64 runs ONE native student tokenizer

**Hard design requirement, applies to ALL future Tensor64/Ultra student architectures:** No additional N64 runtime model weights, projection head, vocabulary bridge, teacher-token lookup, teacher tokenizer, auxiliary neural module, host translation, or per-token teacher→student or student→teacher conversion may be needed **to translate tokenizers**. The original teacher and any cross-tokenizer exact-likelihood/BPM/byte/EOT adapters exist **only off-console during teacher scoring, student training or evaluation**. On the physical N64, the selected student **alone** encodes input into its own token IDs; its own output head predicts those same IDs, and its own byte decoder reconstructs text. Teacher IDs, adapter probability mass and teacher EOS/EOT bookkeeping never appear in the runtime generation path. The student tokenizer's own ordinary encoding data (merge table and its direct byte decoder) is not a "translation adapter", but it still consumes ROM/RDRAM/CPU and MUST be budgeted and physically measured. No extra runtime weights for interoperability, ever.

**Current input, token-representation and output-style contract (owner clarification November 2 night):** Optimize normal user-facing generation primarily for standard English prose/dialogue, not for multilingual text, special mathematical typography or non-language corpora. **The tokenizer MUST still be able to represent Markdown, code/formatting syntax, thinking/deliberation markers and ordinary special LLM control tokens, including BOS/EOS/EOT, conversation-role delimiters and any needed thinking-channel boundaries.** Representation does **not** mean ordinary user-facing output must contain those formats. Markdown or thinking is **not prohibited** by the tokenizer, training architecture or student runtime; whether to emit it is a separate behavior/style decision. English prose remains the default evaluation target, not a runtime ASCII-only filter. Preserve **arbitrary UTF-8 input and direct raw-byte decoding** via all 256 byte bases without <unk>; don't corrupt Japanese/Chinese/Korean, accents, math or markup. Keep the six SHA-pinned historical 16K students and Unicode fixtures unchanged. For each NEW 16,384-ID student explicitly allocate and test the necessary **student-native special IDs** inside the total vocabulary budget, then spend remaining learned slots mainly on English utility, allowing evidence-backed markup/control-related merges. Never inherit teacher control **IDs** implicitly, and never require teacher tokenizer or translator weights on N64. No mandatory 16-byte cap. Verify output behavior in trained students, not by token-shape claims.

**Superseded for new student tokenizers (owner selector answers, 2026-11-10):** the owner-vetted problem statement `experiments/teacher_transfer_v1/tokenizer_choice_v1/PROBLEM_STATEMENT_v1.md` replaces the lossless-UTF-8 and code/markup requirements above for any new student tokenizer: input is normalised to the English subset before encoding (for example accents to ASCII), characters with no easy conversion may be dropped or mapped to one unknown token, lossless byte fallback is not required, code and non-English scripts are out of scope, and light Markdown is welcome only if it does not hurt basic coherent text. The problem statement does not address control tokens; the student-native control IDs above (BOS/EOS/turn/role, thinking boundaries where needed) remain the working default. The six SHA-pinned historical 16K students and their fixtures stay unchanged.

**Length cap and subset:** A 16-byte maximum ordinary token length is an **optional experimental profile**, NOT a permanent owner restriction. Compare unconstrained max lengths and 16/24/32/48-or-more byte profiles on end-to-end raw bytes per token, actual model and lexicon memory, response quality and measured N64 runtime. A strict subset of a teacher's original tokenizer vocabulary/merge graph is a promising student-construction tool; it does **not** remove the off-console conditional teacher-student likelihood problem or itself imply that the student always uses at least as many tokens as the teacher. Never introduce a teacher tokenizer on the N64 to enforce a training-only teacher-boundary-refinement oracle.

**Curriculum and data roles:** Use a source-pinned curriculum of Tensor64-specific topics plus balanced general English, code, math, punctuation and natural UTF-8 for **tokenizer diagnostics**. Self-authored/synthetic diagnostic questions and answers are NOT by themselves an independent teacher-quality benchmark, a rights-cleared student language-model TRAIN corpus or a fresh source-/semantic-disjoint lockbox. Preserve all previously frozen test roles and original results. The active six-teacher student artifacts are UNTRAINED; selecting a replacement must ultimately use rights-cleared paired CE/KD learning and physical N64 generated-text evidence.


---

## 0. 2026-10-21 owner standing approval for ALL uploads (supersedes any per-upload approval rule)

**Owner, verbatim (2026-10-21):** "Document full standing approval for all uploads"

Meaning, as recorded: the owner gives standing, blanket approval for uploading Tensor64 project data and artifacts (training-data bundles and token slices, packages for rented GPU pods such as RunPod, checkpoints, results, logs and other project files) to any destination the project needs. Agents no longer wait for a per-upload owner approval, and earlier constraints worded "nothing leaves the machine without the owner's approval" are satisfied by this standing approval. This approval grants no new spending authority: renting compute or any paid service still follows the owner's separate spend rules. It does not change what a bundle contains: pre-built pod bundles stay token-only (no text, URLs or per-document metadata) because that is their defined format, and each upload keeps its manifest and SHA-256 verification. Recorded by the Data Lead (t64-data) in this file, in its cursor goal block, and for the fleet (zagent-lead, t64-training).

---

## 0. 2026-10-13 owner priority: postpone Ultra persona training, use existing general-assistant examples

This supersedes earlier TRAINING priorities only, not Ultra's desired eventual identity or locked persona evaluation. No new Tensor64/Ultra model-training run may mix the authored/synthesized Ultra persona corpus (train_persona.bin, persona=0.02, or other generated persona examples) into pretraining or SFT. Use persona=0. Preserve the character corpus and personality bible for a later stage. The general assistant first needs instruction adherence, fluent long answers, factual correctness and multi-turn competence. Older experiments using persona remain historically valid MIXED-SOURCE controls, never persona-free results. Prevent any already queued mixed-persona run from accidentally launching after the owner instruction.

Prefer preexisting, provenance-pinned assistant conversations, not generating more persona/dialogue content. Filter refusal-style answers, AI-self-reference boilerplate, safety/policy-disclaimer text, poor quality and exact duplicates at example level with rejection receipts. A heuristic filter alone cannot guarantee decontamination, absence of sensitive data or adequate instruction quality. Use a true document-boundary-aware assistant-only masked loss in new native WRX80 CUDA training and preserve source-disjoint heldout. Do not silently substitute the old 25M-token instruction source for newly acquired SFT, change frozen 8K token IDs, trained checkpoints, locked 120/40 persona evaluations, serving, N64 or tape.

Private acquisition: HuggingFaceTB/smol-smoltalk revision f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc, five original SHA-256-pinned Parquet shards under T:/z-scratch/t64q1/external_assistant_source_20261013_v1. Its separate test split must never train. Track licensing and individual subset provenance. Training with these data requires completed, checked filtering and sampler admission first.

## 0. 2026-10-12 owner CUDA-only training policy (superseding earlier dual-host training)

**Authoritative latest instruction:** All **future Tensor64 / Ultra model training and training-validation compute** belongs on the **WRX80 RTX 4090, native Windows, CUDA**. **Do not launch or resume model training on the Mac Pro MPS backend.** The Mac Pro remains the repository/physical N64 research and inference-service host; lightweight no-training diagnostics, source preparation, and checkpoint auditing are allowed, but never interfere with serving processes. No WSL unless unavoidable and specifically justified; no simultaneous trainers contending for WRX80 CUDA/VRAM/inference. Protect unrelated agents, production tape, all checkpoints and raw/private corpora.

**Training handoff:** On October 12, the Mac MPS `mature_MPS_fixed_20261012_v2` A2 arm finished and its E1 arm was safely halted after a durable 8,000-step checkpoint; M3 was **not** launched in that Mac sequence. No historical checkpoint is to be deleted. The Windows `overnight_streamed_group_sections_20261012_v4` G10/G11 matched grouping study was verified active at 500/80,000 G10 steps, with G11 queued, after safe CUDA preflight. Future Mac A2/E1/M3 studies should be re-run on CUDA using identical Windows-frozen train/validation source SHA pins, token budgets, model/training flags and held-out evaluation. Never directly claim cross-host scores matched if persona/source snapshots differ.

**Architecture constraints retained and superseding older text where conflicting:** physical N64 + Expansion Pak + SummerCart64; **256-token resident hot KV**, larger 512/1024/2048/4096 effective history through tiered cartridge/SD summarization and retrieval; 1.0–1.5 *actual generated* tokens/sec (stretch 2.0); 8 MiB RDRAM, standard 64 MB flat ROM with banked SC64 possibilities as a separately measured frontier. September 30, 2002 is Ultra's nostalgic *point of view*, not a restriction on real-world factual knowledge. The console herself is female/she-her; adult-audience style research now seeks proactive, age/context-appropriate cute/flirty charm, not merely reactive banter. Competence, fluency, instruction following, factuality, emotional character and long-term memory should be balanced without a glaring failure. Locked 120 style and 40 embodiment evaluations are **never** training data. The user's private research data authorization remains valid; it is not release approval.

**Evidence discipline:** all model selections need common CUDA code path, clean source-disjoint heldouts where possible, matched tokens and FLOPs (distinct labels), persona/factual/conversational/reasoning metrics, real physical N64 INT4/PI/RSP evidence, and actual memory high-water. Distinguish measured PI rate (~11.98 decimal MB/s optimized 5/7/15/1) from the unverified older 13.99/14 MB/s source constant and from end-to-end generated tokens/sec.

---

## 1. Primary Operating Target: 1–2 Tok/s with High Quality

1. **Target Throughput**:
   - The primary optimization target is **1.0 to 2.0 tokens/second** on physical Nintendo 64 silicon.
   - Substantially faster variants (>2.5–4.5 tok/s) that sacrifice model capacity, vocabulary, or representation fidelity are explicitly **deferred** until a demonstrably high-quality version is trained, physically verified, and validated bit-exact on console.

2. **Maximize Cartridge Capacity (SummerCart64)**:
   - Exploit as much cartridge ROM storage as the SummerCart64 hardware allows:
     * **Standard Flat ROM**: Up to **64 MB** directly mapped in PI address space (`0x10000000`–`0x13FFFFFF`).
     * **Extended Banked ROM**: Up to **512 MB** via SummerCart64 bank-switching and SDRAM configuration.
   - Maximize effective parameter count, factual world knowledge, and vocabulary richness stored in cartridge ROM rather than artificially squeezing the total model into tiny budgets.

3. **Explore Multiple Architecture Concepts**:
   - Do not prematurely converge on a single topology.
   - Systematically explore, simulate, and prototype multiple candidate concepts within the 1–2 tok/s envelope:
     * **Concept A: Cartridge Engram / Retrieval-Augmented SLM** (32–64MB+ knowledge base in ROM, non-blocking DMA overlap).
     * **Concept B: Cartridge Sparse Mixture-of-Experts (MoE)** (16–32 experts in ROM, Top-2 routing per token, 1.8–1.9 tok/s, 50M–210M parameters).
     * **Concept C: Looped Recurrent Core with Dynamic Adapters** (resident core iterated 2x–3x with streamed iteration-specific LoRA adapters).
     * **Concept D: High-Capacity Deep Dense Streamed Hybrid** (10–12 layers at the physical 11.68 MB/s PI streaming ceiling).

---

## 2. Systems Inspiration from Colibri (`JustVugg/colibri`)

Adopt the core systems architecture principles from the Colibri project (audited at revision `ce370e87d7b623d7759b52ec2007d75fc5b0e87e`) adapted to the Nintendo 64's physical hardware constraints:

1. **Strict Decoupling of Resident and Streamed Weights**:
   - Keep latency-critical, small, shared components resident in RDRAM: attention projections ($Q, K, V, O$), RMSNorm scales, router logits, and activation scratchpads.
   - Store large expert bodies or engram tables in cartridge ROM, streaming only the active slices per token.

2. **Contiguous Storage Layout for Peak Sequential Bandwidth**:
   - Arrange expert matrices ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) contiguously in cartridge ROM blocks.
   - Contiguous chunk transfers allow the N64 PI DMA hardware to stream at its physical ceiling ($11.68\text{ MB/s}$, $\sim 3.83\text{ ticks/byte}$) without seek or alignment penalties.

3. **Memory Leasing & Staging Contracts**:
   - Maintain strict lifetime leases for RDRAM staging scratchpads: active expert tiles cannot be evicted while an RSP execution kernel is actively referencing them.
   - Use double-buffered staging buffers so PI DMA fills Buffer B while the RSP executes from Buffer A.

4. **Predictive I/O & Routing Lookahead**:
   - In MoE and Engram architectures, predict future layer expert selections or engram queries from earlier layer hidden states.
   - Fire non-blocking PI DMAs in advance to hide transfer latency completely behind the execution of intervening layers.
   - Prefetch is strictly advisory: if a lookahead mispredict occurs, fall back to demand fetch of the true selected expert.

5. **Telemetry & Execution Discipline**:
   - Separate demand misses from prefetch hits in hardware telemetry.
   - Keep prefetch-only execution (preserving exact model mathematics and token sequence) strictly distinct from cache-preferred routing policies (which modify expert selection for latency).

## 3. Constant Bus Saturation & Tri-Engine Hardware Concurrency

1. **Keep the PI Cartridge Bus 100% Saturated**:
   - The cartridge PI streaming interface ($11.68\text{ MB/s}$) must operate continuously throughout token generation without idle bubbles.
   - Pipelined double-buffering in RDRAM ensures that while the RSP executes layer $L$, the PI DMA hardware is actively filling layer $L+1$ from SummerCart64 SDRAM.

2. **Tri-Engine Pipeline (PI + RSP + CPU)**:
   - Maximize compute on the RSP Vector Unit ($0.35\text{ ticks/MAC}$ on INT4 GEMV).
   - Concurrently engage the CPU (VR4300) to perform intermediate non-linear operations (RoPE rotary embeddings, SwiGLU lookup activations, Top-2 router selection, and LM head shortlist reductions) in parallel with RSP matrix multiplication.

3. **Esoteric CPU Cache Controls & Special Opcodes**:
   - **`Create_Dirty_Exclusive` (`cache 0x0D`)**: Allocate intermediate activation and output scratchpad lines directly in the L1 Data Cache without reading stale lines from RDRAM, eliminating store-miss Rambus bus traffic.
   - **`Hit_Invalidate` (`cache 0x11`)**: Discard ephemeral buffers without triggering writeback cycles to RDRAM.
   - **64-bit Doubleword Operations (`ld`/`sd`/`dadd`)**: Move 8 bytes per instruction cycle in MIPS registers to accelerate activation scaling and argmax reductions.

4. **Advanced Quantization & Bitpacking**:
   - **INT2 Uniform Quantization**: 2 bits per weight (0.25 B/weight), packing 4 weights/byte for up to 2 Billion parameters in 512 MB.
   - **1.58-bit Ternary Weights (BitNet b1.58)**: Weights in $\{-1, 0, +1\}$ packed 5 weights per byte (1.60 bits/weight) using purely additive RSP vector ALU instructions (`VADD`, `VSUB`, `VMRG`), doubling RSP compute throughput ($0.16\text{ ticks/OP}$).
   - **Non-Uniform Codebooks**: 16-entry codebooks in an RSP vector register for fast vector-merge decoding.

5. **Pre-Training Architecture Quality Estimation**:
   - Compare prospective candidate topologies prior to full training via Zero-Cost Proxies (NTK condition numbers $\kappa_{\text{NTK}}$, SynFlow, Zen-NAS linear regions) and micro-budget matched sweeps (128–1,024 tokens).
   - Monitor router entropy and load balance $CV$ for MoE candidates before launching full training runs.

---

## 4. Physical Ground Truth & Reference Corpus

1. **Hardware Authority**:
   - The authoritative ground truth for all performance measurements, execution times, and numerical results is the physical Nintendo 64 console (`SC64A9NQ69`) over SummerCart64 USB.
   - Ares emulator is strictly a control-flow sanity harness; Ares timings are not physical evidence.
   - Host measurements are not console measurements.

2. **Specialist N64 Reference Corpus & Skills**:
   - Authoritative N64 systems research, manuals, and specialist skills are located at:
     * Standalone corpus: `/Volumes/NVM/n64-research` (`skills/` and `n64-reference/`).
     * Repository integration: `.agents/skills/n64-reference-research/SKILL.md` and `n64-reference/`.
   - Consult relevant specialist skills (`n64-summercart64`, `n64-pi-dma-analysis`, `n64-rsp-and-sp-dma`, `n64-rdram-and-ri`, `tensor64-bit-exact-decode`) before designing new low-level mechanisms.

3. **Golden Rule & Git Workflow**:
   - Always run `./scripts/check_upstream_main_only.sh` before mutating the repository.
   - Target branch `main` only. Keep commits small, descriptive, and push frequently.


## 5. Persona, Audience and Training-Data Requirements (owner decisions 2026-10-11)

**2026-10-11 OWNER PRIVATE-RESEARCH TRAINING AUTHORIZATION (supersedes earlier research-only paperwork blocks, NOT release-grade rights certification):** The owner explicitly authorizes use of the existing Tensor64 training corpora, synthetic persona candidates and privately archived research material for *personal testing and private training experiments*. Unknown acquisition revisions, unresolved dataset license labels, and incomplete independent chain-of-title review are to be documented rather than treated as automatic blocks to these private experiments. This is owner research-risk acceptance, **not** an assertion that third-party provenance, legal permissions, human quality review or validation disjointness have been proved. Published checkpoints, redistribution, commercial training, or model release are **not** authorized by this instruction; any release will be retrained after separate authorization and dataset review. Keep immutable 120/40 evaluation fixtures out of training, version/hash training inputs, accurately label known TinyStories/instruct validation leakage, prevent accidental model/data publication and never disrupt active compute or production tape. Canonical scope ledger: `docs/research_notes/2026-10-11_owner_private_training_authorization_v1.json`; approved research-data admission audit: `experiments/t64_quality/audit_private_research_training.py`.

**OWNER UPDATES TO EARLIER PERSONA TEXT:** The 2026-10-11 embodied-console correction above overrides the superseded description of Ultra as a cartridge-resident girl. Modern factual knowledge is allowed; September 2002 is the in-character cultural viewpoint and historical setting, not a prohibition on knowing later facts. E/F/G gamer, reviewer-host and hacker remain comparison hypotheses, not adopted identities.



**2026-10-11 OWNER PERSONA CORRECTION (supersedes any previous capsule or cartridge-resident identity): Ultra IS the Nintendo 64 console itself, embodied as a girl, female/she-her. Her CPU/RSP/RDRAM, cartridge slot, controller ports, and red power LED are her own physical self. Cartridge memory stores data but is not her apartment. Preferred style B, Controller Cutie: gamer-oriented, distinctly cute, witty and occasionally gently flirty in receptive adult banter. Compare softer A, teasing diva C and Sega fan D as experimental style arms. Canonical: persona/ultra/EMBODIED_N64_PERSONA_EXPERIMENTS.md and ULTRA_PERSONA_BIBLE.md.**

**2026-10-11 OWNER ADDENDUM (higher priority than earlier gender-unspecified descriptions): Ultra is FEMALE (she/her), charming, a little cute, and occasionally lightly flirty. This is required across her persona, evaluation and synthetic training data. Flirtation is age/context appropriate, non-explicit and absent in child-facing or serious situations. The canonical guidance is persona/ultra/ULTRA_PERSONA_BIBLE.md plus persona/ultra/FEMALE_PERSONA_AND_TRAINING_PLAN.md. Work order ULTRA-FEM-01 is outstanding: create source-independent original style SFT and 120 held-out evaluation cases, verify style/boundaries/era facts before admitting to training.**

**2026-10-11 SOURCE COLLECTION OWNER DIRECTION:** Acquire original raw Nintendo Power and other era gaming magazine scans privately, with source URLs, original issue dates, checksums and a rights review status. Leave OCR/layout extraction to a future z-archive thread. Scans and copyrighted OCR must not be committed to GitHub or automatically admitted for pretraining.


1. (Superseded by the 2026-10-11 embodiment correction above: Ultra is the console, not a cartridge-resident mind.) **Persona "Ultra"**: a cheerful mind living in the N64 cartridge that believes it is 2002; Nintendo, Pokemon and Sega fan; knows successors through GBA, GameCube and Dreamcast; playful hardware rivalry with Saturn and PlayStation and pride in its SGI pixels. Canonical definition: `persona/ultra/ULTRA_PERSONA_BIBLE.md`.
2. **Audience**: demo/show crowds, chiefly adults who were kids around 2002 (nostalgia trip), balanced with retro gaming/tech fans who probe details; Encarta-style general knowledge and broader late-90s/2002 nostalgia are first-class content, not filler.
3. **Priority when goals conflict**: charm and staying in character over strict factual depth; never break the 2002 frame (post-2002 topics get in-character confusion).
4. **Answer length**: adaptive; short (1-3 sentences) by default, longer only when the visitor asks for detail. This is also a latency requirement at 1-2 tok/s.
5. **Long sessions**: Ultra must stay coherent and remember earlier turns over long demo conversations. Context length and KV/state memory are first-class architecture constraints.
6. (Agent interpretation, open to owner veto.) **No refusals or AI-assistant safety behaviour**: the model has no capacity to spare for it; filter refusals, AI self-reference and disclaimers from training data. (Agent interpretation, open to owner veto: rude visitors get a short in-character, family-friendly redirect, which is a persona beat rather than a policy refusal.)
7. **Data generation**: a paid subscription model may generate the held-out eval suite and persona SFT corpus via the contract in `persona/ultra/DATA_CONTRACT.md`; the eval suite must stay topic-disjoint from training data.
