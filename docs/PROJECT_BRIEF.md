You are taking ownership of a new research/engineering project called **Tensor64**.

## Mission

Build a genuinely useful, extremely small, modern language model that performs inference on Nintendo 64 hardware.

Development begins under accurate emulation on the user's M2 Ultra Mac Pro, reachable through Desktop Commander. The eventual target is a real Nintendo 64 using a flash cartridge such as SummerCart64, with model weights stored on cartridge-attached storage and streamed as necessary.

The N64 itself must perform inference. A host computer or cartridge-side accelerator must not secretly generate the text.

Create a **new private GitHub repository named `Tensor64`** in the user's authenticated GitHub account. Do not make it a fork.

Keep the repository as the durable record of research, experiments, decisions, measurements, and code. Commit useful checkpoints frequently.

## Current active goal — pretrained-checkpoint performance benchmarks

**This is the active project phase as of 2026-10-01.** Benchmark real, officially released, instruction-tuned small language models with modern architectures. The immediate target is to run one existing pretrained checkpoint through the Tensor64 decoder in Ares; use measured feasibility and performance to decide what to optimize next. Do not spend this phase training a substitute model.

Benchmark these two publicly released, instruction-tuned checkpoints in this order:

1. **HuggingFaceTB/SmolLM2-135M-Instruct**, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` — first path. At 135M parameters it is the smaller candidate, uses a dense GQA/Llama-style decoder, and already has a pinned checkpoint, chat template, and native-Mac baseline. That makes it the most direct end-to-end integration target; it is not expected to fit in RDRAM, so the benchmark must include the streamed-weight path.
2. **LiquidAI/LFM2.5-230M**, revision `40cb2ad3b3044d5a41eee083a6103c8b523afa45` — second path and architecture comparator. This exact repository is the instruction-tuned release (do not substitute `LiquidAI/LFM2.5-230M-Base`). Its short-convolution plus GQA layers test a materially different modern architecture and were a leading hybrid family in Stage 0's miniature cost/quality work. Evaluate its tokenizer, operators, and `lfm1.0` license after the first benchmark path and harness are stable.

These are the best two *benchmark prospects* in the existing Stage 0 shortlist, not a declaration that either architecture or checkpoint is the final N64 model. SmolLM2 gives the smallest, most tractable pretrained integration; LFM2.5 gives the most useful architecture contrast. The N64-specific hybrid evidence came from matched miniatures, not this released LFM2.5 checkpoint, so keep that distinction explicit.

Use short prompts of about 3–16 words and generate about 100 tokens for representative output examples. Separate native-Mac reference throughput from emulator results. The central benchmark deliverable is an end-to-end N64 decoder path using the real checkpoint weights (with documented conversion or quantization where needed), running in Ares and reporting generated-token latency, peak RDRAM/working set, weight-loading or streaming costs, and output examples. A component-only kernel benchmark is supporting evidence, not the end-to-end result. Do not describe emulator counters as physical-console performance. After the emulator path is stable, physical-console validation can be planned separately with the user's N64 and EverDrive X7.

Advance one model path first; add the second as a measured architecture comparison when the first path and benchmark harness are stable. Preserve checkpoints, conversions, ROMs, and benchmark data on NVM. Keep the user's machine-wide sustained CPU limit (70% for no more than 30 seconds) in force; GPU use is allowed. For consequential or ambiguous architecture decisions, consult GPT-6.1 Sol at Low reasoning and bring back the evidence and recommendation. Ask before escalating to higher reasoning or Astra.

Student/teacher training, distillation, and additional from-scratch model training are out of scope for this phase. Existing training and TinyStories results remain historical evidence; they are not the active workstream.

## Architecture principle and current-phase boundary

Long term, N64 hardware constraints should shape model architecture choices. The Stage 0 candidates above are the current starting point, not a final architectural verdict. In this phase, benchmark the real SmolLM2 checkpoint first and use the results to decide what to optimize; build only the decoder and measurement support needed for that end-to-end result.

Previous work considered Llama-derived runtimes, dense Transformers, INT8, RSP matmul, cartridge weight streaming, and various parameter-size targets. Treat those implementation ideas as hypotheses until the pretrained-checkpoint benchmarks measure them.

The user explicitly wants a **modern model, not Llama 2**.

The enduring architecture question is:

> If a language model were designed specifically around the Nintendo 64's compute, memory hierarchy, and cartridge storage rather than ported to it afterward, what should that model look like?

Use benchmark evidence to refine the candidate architecture before committing to a broader inference engine or optimization plan.

---

# Phase 0 — Select the Tensor64 model architecture

This is the first substantive phase of the project.

## 0A. Study current tiny models

Start with at least these models and architecture families:

**Primary modern candidates**
- MobileLLM-R1.5-140M
- MobileLLM-R1.5-360M
- LFM2.5-230M
- LFM2.5-350M
- Granite 4.0 H 350M
- Granite 4.0 350M
- Qwen3.5-0.8B

**Important controls / slightly older references**
- MobileLLM-125M
- SmolLM2-135M
- Gemma 3 270M
- OpenELM-270M
- Qwen3-0.6B

Search current literature/model releases for additional sub-billion models that materially broaden the architectural comparison. Do not assume this list is exhaustive.

Study actual configs, source implementations, model cards, technical reports, training recipes where available, and released checkpoints. Do not rely on summaries alone.

The goal is **not to pick one of these checkpoints and somehow squeeze it onto an N64**.

They are architectural evidence from which we may design and train a much smaller Tensor64 descendant.

## 0B. Compare language quality carefully

Build a concise, reproducible comparison of what these models can actually do.

Collect their published evaluations, but treat cross-paper scores cautiously because training data, token budgets, post-training, prompts, and evaluation harnesses differ.

Where practical, run released checkpoints through the **same local evaluation harness** so comparisons become meaningful.

Keep base-model and instruction-tuned comparisons distinct.

Include measures of useful language behavior rather than optimizing for a single benchmark.

For every model, record training scale alongside quality. A model trained on vastly more data should not automatically be interpreted as evidence that its architecture is superior.

The output should make clear:

- what quality has actually been demonstrated;
- which comparisons are apples-to-apples;
- what is attributable to architecture versus training/post-training only with uncertainty;
- which architectures appear to retain unusually good quality at small scale.

## 0C. Decompose each architecture from an N64 perspective

For every serious candidate, derive rather than merely quote:

- parameter count by major component;
- embedding / LM-head cost;
- attention, recurrent mixer, convolution, and FFN cost;
- active parameters per generated token;
- persistent KV or recurrent-state footprint;
- arithmetic required per token;
- memory traffic per token;
- expected behavior under 8/4/3/2-bit weight representations;
- access locality and whether weights can be streamed sequentially;
- opportunities for weight reuse or caching;
- amount of synchronization/sequential dependency;
- suitability of its primitive operations for the VR4300 and RSP;
- expected implementation complexity.

Pay special attention to **vocabulary size**.

Several modern tiny models spend an enormous fraction of their parameters on token embeddings / tied output heads. On Tensor64 this can be bad twice: the weights consume storage and the output projection must still be evaluated during generation.

Treat tokenizer/vocabulary design as part of the architecture, not a preprocessing choice.

For promising architectures, estimate what happens if they are retrained with a much smaller N64-oriented vocabulary.

Measure eventual performance in **generated text per second as well as tokens per second**, because tokenizer choices can otherwise make tok/s comparisons misleading.

## 0D. Compare the architecture families, not just model names

At minimum, explicitly contrast:

### Deep/thin conventional Transformer
MobileLLM and SmolLM2 are useful references.

Questions include whether deep/thin scaling, strong GQA, shared embeddings, and possibly block sharing remain effective once scaled far below their released checkpoints.

### Convolution + attention hybrid
LFM2.5 is especially important.

Determine whether replacing most attention layers with tiny fixed-state convolutional mixers is unusually attractive on the N64, and whether its operations map efficiently to the RSP.

### Mamba/state-space + attention hybrid
Granite 4.0 H provides a particularly useful comparison against Granite's similarly sized conventional Transformer.

Determine whether eliminating most KV-cache growth is worth the additional state-space kernel complexity on this hardware.

### DeltaNet / linear-attention hybrid
Use Qwen3.5 as architectural evidence even if the released 0.8B model is far too large.

Study whether a drastically scaled-down descendant preserves the useful properties of its recurrent/linear layers and whether those updates map well to N64 arithmetic.

### Sparse / MoE architectures
Do not assume MoE is appropriate, but investigate it seriously.

A machine with tiny working memory but relatively abundant cartridge storage may benefit disproportionately from a model whose **total knowledge capacity is much larger than its active parameter count per token**.

The key question is not "can we implement MoE?" It is whether a tiny trained MoE can produce a better quality/bytes-per-token tradeoff after routing overhead, expert I/O, and random-access behavior are included.

Also investigate weight sharing/recurrent depth as another way of separating logical model depth from physical weight bytes.

## 0E. Build an N64 cost model before selecting a winner

Use existing N64 documentation plus small emulator benchmarks to establish enough real numbers to estimate candidate performance.

Do not build an entire inference engine yet.

Measure only what is needed to distinguish architectures, such as:

- representative quantized GEMV;
- short convolution/state updates;
- any essential Mamba/DeltaNet-style operations;
- cartridge-to-RDRAM transfer behavior;
- RDRAM-to-RSP transfer behavior;
- useful CPU/RSP overlap.

Use measured results whenever possible rather than peak theoretical throughput.

From this, derive for each candidate architecture:

- compute-limited generation rate;
- bandwidth-limited generation rate;
- working-memory requirement;
- likely bottleneck;
- achievable active-model size.

This analysis should establish the **feasible Tensor64 parameter/active-byte budget** rather than starting with an arbitrary 5M, 15M, or 50M target.

## 0F. Later phase — test miniature descendants, not just published checkpoints

Published model scores are confounded by different training recipes.

For the most promising architecture families, create **matched small experimental models** at a scale derived from the N64 cost model.

Hold as much as practical constant:

- parameter/active-byte budget;
- tokenizer;
- training data;
- training token budget;
- evaluation harness;
- quantization assumptions.

Then compare architecture itself.

This may be the most important model experiment in the project.

If helpful, use knowledge distillation or other modern small-model training techniques, but separate the effect of architecture from the effect of training recipe.

The Tensor64 target may ultimately be a novel tiny descendant inspired by one or more current models rather than a direct scale-down of any single checkpoint.

## Phase-0 decision gate

Before committing to the production runtime, write:

`docs/MODEL_ARCHITECTURE_DECISION.md`

It should identify:

1. the selected first Tensor64 architecture;
2. the strongest alternative/control;
3. the measured or modeled reasons for the choice;
4. the tokenizer/vocabulary strategy;
5. target active weight traffic per token;
6. state/KV requirements;
7. initial quantization target;
8. the primitive N64 kernels the architecture requires;
9. major unresolved risks;
10. what experimental result would cause the decision to be revisited.

Do not choose based on ease of porting existing code.

Choose based on the best expected **language quality achievable on the N64**.

---

# Systems prior art

Two existing projects are especially important, but neither is the Tensor64 architecture by default.

## Legend of Elya

Audit the current `Scottcjn/legend-of-elya-n64` repository.

It is valuable prior art for running real transformer inference on an N64 and has accumulated useful work in areas such as RSP acceleration, quantization, emulator automation, correctness testing, storage experiments, and honest timing.

Evaluate its components individually.

Reuse proven pieces when they genuinely fit Tensor64, preserving provenance and licensing, but prefer a clean Tensor64 implementation where the old code would force old model assumptions.

Do **not** fork Legend of Elya and then gradually mutate it into Tensor64.

Also absorb its measurement lessons: performance must be based on genuine console clocks/counters and reproducible workloads, not game-loop assumptions or emulator host wall time.

## Colibri

Study the current `JustVugg/colibri` project closely.

Colibri is aimed at models many orders of magnitude larger than Tensor64, particularly sparse MoEs, but its fundamental systems idea is highly relevant:

> **model weights are data moving through a hierarchy, not necessarily permanently resident program state.**

Pay particular attention to its:

- separation of resident and streamed weights;
- expert/weight caching;
- measured hotness and placement;
- prefetch;
- asynchronous I/O;
- overlapping weight arrival with computation;
- layout choices that reduce fragmented/random reads;
- accounting of actual I/O stall time versus I/O hidden under compute;
- architecture-aware scheduling.

Do not attempt to port Colibri's OS or GPU mechanisms literally.

Translate the ideas to the N64's hierarchy, roughly:

**cartridge storage → cartridge-accessible memory/path → RDRAM → RSP DMEM → arithmetic**

Investigate whether Tensor64's model architecture can be designed so that upcoming weights are predictable early enough to prefetch.

For a dense model this may mean layer/tensor streaming in exact consumption order.

For an MoE it may mean router-directed expert prefetch and a small hot-expert cache.

For shared/recurrent blocks it may mean retaining frequently reused weights rather than retransferring them.

Design the eventual Tensor64 model file format around efficient execution and streaming rather than around compatibility with a desktop checkpoint format.

---

# After the architecture decision

Only after Phase 0 selects a target should the project turn into a full runtime effort.

Proceed roughly through these capabilities:

1. **Host reference implementation**  
   A small understandable implementation that provides correctness oracles for the selected Tensor64 model and quantization.

2. **CPU-only N64 baseline**  
   Run the real model end-to-end under the emulator before introducing complex acceleration.

3. **RSP acceleration**  
   Move operations based on measurement. Reuse or adapt proven Legend techniques where appropriate, but design kernels around Tensor64's actual architecture.

4. **First-class weight streaming**  
   Make model staging part of the runtime architecture from the beginning. Overlap cartridge I/O, RDRAM staging, SP DMA, RSP work, and VR4300 work wherever safely possible.

5. **Automated emulator tests**  
   Host reference and N64 output should be automatically comparable. Keep raw performance measurements and detect regressions.

6. **Real SummerCart64 path**  
   The same model/runtime should ultimately operate on physical N64 hardware with its weights available through the flash cartridge without requiring a Mac.

Do not call an emulator-only result hardware-validated.

---

# Optimization objective

Do not optimize Tensor64 for the smallest parameter count or highest token counter.

Track a Pareto frontier involving:

- language quality;
- physical model size;
- active weight bytes per generated text;
- compute per generated text;
- memory/state footprint;
- prompt-processing latency;
- generation latency;
- cartridge bandwidth;
- CPU/RSP utilization.

A slightly larger model with sparse activation or reusable weights may beat a much smaller dense model.

A model with fewer parameters but an enormous vocabulary may be worse.

A recurrent model with tiny state may still lose if its arithmetic maps poorly to the RSP.

Let measurements decide.

---

# Working style

This is a long-running research task. Keep working rather than stopping after every uncertainty.

Use Desktop Commander to perform the work on the Mac Pro. Use current primary sources for model and hardware research. Inspect existing local work before duplicating it.

Record important hypotheses and negative results in the repository.

When uncertain, prefer a small decisive experiment over a long architectural argument.

Ask the user only when physical intervention, permissions, or a genuine product preference is required.

## First report back

Do not stop after creating the repository.

The first substantial update should come after enough Phase-0 work exists to be interesting and should include:

- Tensor64 repository status;
- architecture comparison matrix;
- comparable model-quality evidence gathered so far;
- N64 cost decomposition of the leading candidates;
- findings from Legend of Elya and Colibri that materially affect the design;
- initial N64 microbenchmark results;
- current leading architecture(s), with uncertainty clearly stated;
- next experiments needed to make the architecture decision.

The core question throughout Phase 0 is:

> **What tiny modern model would we design if the Nintendo 64 were the accelerator it had to run well on?**

Answer that first. Then build Tensor64 around the answer.
