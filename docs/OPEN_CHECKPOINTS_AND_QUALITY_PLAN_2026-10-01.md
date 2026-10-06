# Tensor64 pretrained-checkpoint performance workstream

**Date:** 2026-10-02  
**Status:** superseded on 2026-10-06; preserved as historical pretrained-checkpoint evidence.
**Current authority:** [CURRENT_PROGRAM_STATUS.md](CURRENT_PROGRAM_STATUS.md). Training/evaluation is now active in parallel with physical telemetry, co-design simulation, and prospective N64-native architecture work.
**Cloud transition:** Manual, at the user's direction; see the [takeover packet](CLOUD_HANDOFF_2026-10-02.md).

The directives below describe the 2026-10-02 pretrained-checkpoint phase. They no longer defer training or define the current project priority.

## Historical goal and scope

Benchmark two real, publicly released instruction-tuned checkpoints with modern architectures, then use measured results to choose the next Tensor64 implementation target. First integrate `HuggingFaceTB/SmolLM2-135M-Instruct` at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` (dense GQA): it is the smaller candidate and the most direct first path, and it already has a pinned native-Mac baseline. After its end-to-end path and harness are stable, use `LiquidAI/LFM2.5-230M` at revision `40cb2ad3b3044d5a41eee083a6103c8b523afa45` (short convolution plus GQA) as the architecture comparator. This is the instruction-tuned checkpoint; do not substitute the separately released `LiquidAI/LFM2.5-230M-Base`. Its license is `lfm1.0` and requires separate review. These are the best two prospects from the Stage 0 shortlist for this benchmark sequence: SmolLM2 minimizes first-path integration scope, while LFM2.5 adds the most relevant hybrid-architecture comparison. The hybrid's Stage 0 advantage was measured on miniatures and is not evidence that the released LFM2.5 checkpoint will be faster or better on N64. This phase uses existing pretrained checkpoint weights; do not substitute scratch training, student/teacher training, or distillation.

The central result is inference from the real checkpoint weights in the N64 decoder under Ares, with conversion/quantization documented. Use short prompts of about 3–16 words and generate about 100 tokens for representative output examples. Report generated-token latency, peak RDRAM/working set, weight-load or streaming cost, and output examples. Native-Mac throughput is a separate reference. Component-only microbenchmarks support this result but do not replace it. Emulator counters do not establish physical-console performance; plan separate console validation after the emulator path is stable.

Student/teacher training, distillation, and further from-scratch training are deferred until the pretrained-model performance baseline is established. Historical training and TinyStories results remain in this document for context but are not current next steps. Keep project data on NVM, respect the sustained machine-wide 70% CPU ceiling, and use GPT-6.1 Sol at Low reasoning for targeted review; ask before escalating to higher reasoning or Astra.

## Current benchmark snapshot

The pinned SmolLM2-135M-Instruct host baseline is captured in [the pretrained-model benchmark report](PRETRAINED_MODEL_BENCHMARKS_2026-10-01.md): 362.87 tokens/s mean over nine short prompts on MLX Metal, with a maximum reported 0.321 GB peak. The official checkpoint is pinned and stored on NVM. A symmetric rowwise INT4 export produced garbled samples and matched BF16's next-token top-1 on 0/9 prompts, so it is rejected for the first quality-preserving N64 path. MLX-LM affine groupwise INT4 is a better quality reference (5/9 top-1 matches; mean KL 0.321). Ares now computes full causal 37-position passes for layers 0–12, using actual captured N64 output as the next layer's input. Same-input host max errors range from 0.000392 to 0.006226, with no values over 0.01; each pass's instrumented stages take about 20.9 Ares guest-counter seconds. Layer 11's host input-path comparison has max/RMSE 0.701172/0.00507320 and 16 values over 0.01; layer 12 retains the same maximum and has 22 exceedances, while same-input N64 error remains 0.000580 max. At p0/c507, the two host outputs rise from about 14.18 after layer 10 to about 26,141 after layer 11, then both fall by about 9.754 at layer 12 while keeping their 0.70117 difference. The pinned MLX-LM layer-11 path also reproduces the large p0/c507 value (about 26,139) for both inputs, so an N64 pack/export defect is less likely; the stage and cause remain open. Layers 0–12 are isolated block measurements, not full prefill or end-to-end inference; see the per-layer and MLX diagnostic reports linked in the benchmark report.

No end-to-end Smol token generation has run in Ares yet. A stream-only probe read a 60 MiB prefix of the groupwise INT4 file from the ROM filesystem at 5.186 MB/s (12.130 guest-counter seconds); a full pass is estimated at 14.6 seconds. The real-tensor Q-projection component took 121.38 ms. The selected-token block run took 2.613 seconds, while each corrected all-position layer 0–12 prefix pass takes about 20.9 seconds in Ares. The probes use diagnostic validation packs and an 8 MiB Expansion Pak; layers 1–12 explicitly track 5,625,828 bytes but omit allocator overhead, RSPQ command storage, stack, code, and runtime allocations. The current decoder remains bound to miniature dimensions and full-pack residency. The pinned MLX path comparison confirms the layer-11 output magnitude on both saved inputs. Next capture layer-11 intermediates around attention and MLP, then run layer 13 from the genuine N64 layer-12 output. Then advance across the remaining layers to all 30, final norm, tied vocabulary projection, official tokenizer/template, bounded weight movement, and token selection. The seven groupwise matrices total 2,211,840 bytes including FP32 affine metadata. Emulator results remain separate from physical-console performance.

The product behavior remains open. Current prompts are short continuations from 3 to 16 words and outputs are 100 tokens. Do not claim dialogue or instruction-following quality from a base continuation model.

## Current N64 model

The provisional ROM uses `shortconv_periodic_gqa`, seed 42:

- 2,002,048 trainable parameters; vocabulary 8,192; width 128; six layers; FFN width 256; context 128.
- Layer order: four gated causal depthwise-convolution blocks (kernel 3) and two grouped-query attention blocks (4 query heads / 2 KV heads).
- Trained from scratch in FP32 with Apple MLX GPU on the pinned raw WikiText-103 corpus.
- INT8 N64 pack: 2,073,808 bytes. Current interactive ROM reserves about 2.29 MB requested live model/state memory and completed an Ares 100-token smoke run. Ares timing is an emulator counter estimate, not calibrated console throughput.
- At 50.0M tokens, validation/test NLL were 3.948806 / 3.945825. Sampled outputs were not coherent.

## New same-shape training-budget result

A fresh seed-42 hybrid run used the same architecture, tokenizer, data, batch, context, optimizer and cosine recipe for 99,999,744 tokens. It ran on native macOS with MLX GPU and did not evaluate the test split.

- Final validation NLL: **3.815574**, versus 3.948807 at the matched 50M-token validation checkpoint (improvement 0.133233 nats/token).
- On the frozen 9-prompt set, top-k 40 / temperature 0.8, 18 outputs of 100 tokens each had mean unique-token fraction 0.5828, repeated-bigram fraction 0.1543 and repeated-trigram fraction 0.0618. At 50M these were 0.6033, 0.1308 and 0.0465. Thus the extra training improved held-out token prediction but did **not** improve these repetition measures; samples still wander, repeat, and inherit raw-WikiText markup.
- This weakens the case for simply extending raw-WikiText training as the next quality move. It does not prove more training is useless; it indicates that data/objective and generation behavior need attention.
- Checkpoint: `eval_outputs/miniature/quality-iterations-longer-training/shortconv_periodic_gqa/seed-0042/tokens-99999744/model.safetensors`; SHA-256 `83492cd7577a201b21f2fa3ba0bf414326989a78948afd2c1c99313fa0594b3c`.
- Frozen-set output: `eval_outputs/miniature/quality-iterations/continuation-eval-v1-hybrid42-100m-topk40-t08-2seeds.jsonl`; summary: `eval_outputs/miniature/quality-iterations/continuation-eval-v1-hybrid42-100m-topk-summary.json`.

## Official open-weight candidates

| Candidate | Useful role | N64 fit / adaptation |
| --- | --- | --- |
| HuggingFaceTB/SmolLM2-135M (base) | General-purpose pretrained Mac quality reference and possible teacher; Apache-2.0; Llama/GQA family; 135M params, 30 layers, width 576, FFN 1536, 9 Q / 3 KV heads, 49,152 vocabulary. | Not a drop-in. Ideal INT4 weights alone are about 67.5 MB, plus about 2.81 MiB FP16 KV at context 128. Needs shape/tokenizer support and likely off-cart streaming, pruning, or distillation for N64. |
| roneneldan/TinyStories-1M / -3M / -8M | Small officially released checkpoints aimed at simple story generation; useful quality controls for very small models. TinyStories research reports coherent stories below 10M parameters when trained on its simplified story corpus. | Possible small direct-port investigation, but HF config uses GPT-Neo and GPT-2 BPE (50,257 vocab), not the current hybrid ops or 8K tokenizer. The “1M” checkpoint's token embeddings alone are about 3.22M weights; initial review estimated about 3.75M total unique weights, pending tensor-level verification. Published `.bin` size is not the same as runtime weights because attention masks may be serialized. Check exact model/data license before redistribution. |
| LiquidAI/LFM2.5-350M | Official hybrid-model comparison, closely related to the short-conv + GQA family; useful as a teacher or architecture reference. | 350M params, 16 layers, 65,536 vocabulary, 32,768 context. Far beyond resident N64 memory; custom LFM license needs separate review. Not the first direct port. |

SmolLM2 model card: https://huggingface.co/HuggingFaceTB/SmolLM2-135M  
SmolLM2 config: https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json  
TinyStories-1M checkpoint/config: https://huggingface.co/roneneldan/TinyStories-1M/tree/main and https://huggingface.co/roneneldan/TinyStories-1M/blob/main/config.json  
TinyStories paper: https://arxiv.org/abs/2305.07759  
TinyStories dataset card: https://huggingface.co/datasets/roneneldan/TinyStories  
SummerCart64 SD read/write protocol: https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/03_usb_interface.md

GPT-6.1 Sol Medium reviewed the distilled comparison and recommends: (1) use official TinyStories outputs and data to make a small-model coherence reference; (2) test data adaptation on the existing N64-compatible architecture before any larger architecture; (3) use a TinyStories 1M checkpoint only as a scoped direct-port experiment after exact tensor counting, tokenizer/runtime work, license review and memory accounting; and (4) use SmolLM2/LFM2.5 as larger Mac references or teachers. Distillation through teacher-generated text is simpler than direct logit matching because their tokenizers differ. Do not lock architecture from this recommendation alone. Astra is not indicated before those measurements.

## Initial pretrained checkpoint benchmark scope

Use two exact official model families to make the open-checkpoint work concrete, while keeping Mac evaluation, N64 code support, and feasible N64 inference as separate gates:

1. **Primary benchmark candidate:** `HuggingFaceTB/SmolLM2-135M-Instruct`. It is the smallest candidate in this shortlist, uses the familiar dense GQA/Llama-style block, and is Apache-2.0. The saved research config and previous model-cost analysis are for the **base** checkpoint, so qualify the Instruct revision separately, preserve its chat template, and do not transfer base-model quality claims to it. Its estimated ideal INT4 weights are about 67.3 MB, with a 2.81 MiB FP16 KV cache at context 128; this is far above resident N64 memory and slightly larger than a 64 MiB cartridge SDRAM before scratch. Treat streamed N64 execution as an experiment, not an established capability.
2. **Secondary architecture comparator:** `LiquidAI/LFM2.5-230M`. Its causal-convolution plus GQA mix most closely resembles Tensor64's provisional short-convolution/GQA model, and the prior same-card evidence gives it a useful small-model instruction-following reference. Its estimated ideal INT4 weights are about 114.8 MB. It has a custom LFM license and requires additional conversion/operator validation, so start with Mac-side benchmarking and license review before committing to its N64 path.

These are provisional benchmark targets, not a final N64 architecture choice. Pin official revisions, verify each checkpoint's exact metadata, run both on the same prompt suite, and preserve representative outputs. Then consider conversion and operator work for the first model. Any streamed N64 inference target must pass measured cartridge/SD-to-RDRAM bandwidth, peak working-set, and per-token latency gates on the actual intended path. The user owns an N64 and EverDrive X7, but the current runtime evidence remains emulator-only. The user's approximate 10 seconds/token target remains a budget, not a demonstrated result.

GPT-6.1 Sol Medium reviewed this scope and agrees with the provisional pair: SmolLM2-135M-Instruct first, LFM2.5-230M second. It recommends naming them now for Mac-side support while deferring any N64 streamed-port commitment until the quality, bandwidth, working-set, and latency gates are measured. It did not find a reason to prefer Qwen3-0.6B or Gemma-3-270M-IT for the first N64 exploration. Astra is not warranted at this stage.

## Historical student/teacher review artifact — deferred

The following prepared comparison is preserved as historical evidence. It is not an active gate or a request for ratings during the current pretrained-checkpoint benchmark phase.

The pinned `HuggingFaceTB/SmolLM2-135M-Instruct` revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` and the frozen 2.00M-parameter seed-44 TinyStories student were sampled on the same 30 held-out validation openings. Selection used `random.Random(53030)` over the 50-opening set; each opening was shortened to eight words so the student could fit the continuation request and 100-token budget in its 128-token context. Both received “Continue this text for about 100 tokens,” top-k 40, temperature 0.8, one fixed-seed sample per prompt, and a 100-token maximum. SmolLM2 used its chat template and a 256-token context cap; the student was prompted as a raw continuation.

- Student checkpoint SHA-256: `3a44a7707b522723dcea38cad46f203bed876af2c589786013f5d6640f5c5209`.
- Prompt-set SHA-256: `bedc922de8ebf1dd0164ef3833e4368892a166b759c80e4adb9f5056439c6136`.
- All 30 student samples reached the 100-token cap. SmolLM2 reached 100 tokens on 21/30; the other nine stopped at an end-of-sequence token (mean 85.07, median 100, minimum 15). The student tokenizer has no EOS token, so output-length comparisons are not equivalent; the blind review explicitly says not to reward a short answer simply for avoiding later errors.
- The models use different tokenizers and PRNG implementations. Matching top-k and temperature does not make their sampling distributions identical. This is a practical human pairwise gate, not a statistical quality claim.
- The review sheet is `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/blind-teacher-gate-v1/BLIND_QUALITY_REVIEW.md`. The A/B key and machine-readable summary remain separately in the ignored NVM `eval_outputs/` directory. No ratings have been entered yet.

Use the human pairwise ratings before deciding whether SmolLM2 is a useful teacher. Sol's provisional pilot gate is a clear semantic win (for example, at least 20/30 pairs) with fewer serious contradictions overall; if that does not happen, improve the student objective/data mix instead of scaling synthetic distillation.

## TinyStories continuation result

The same 2.00M-parameter hybrid was adapted from its 100M-token WikiText checkpoint on 100,478,976 additional TinyStories tokens. TinyStories validation NLL fell from 6.296935 to 2.045959, and outputs shifted toward simple-story prose, but samples still drift, contradict themselves, and mix characters. In the final stage's last 20.48M tokens, NLL improved by only 0.00696; further generic continuation on this recipe is paused. The exact data, checkpoint lineage, quantization, sample limitations, and hashes are in [the TinyStories adaptation report](TINYSTORIES_ADAPTATION_2026-10-01.md).

For the TinyStories validation split, rowwise INT8 changed NLL by only +0.000510 (2.046469 vs. FP32 2.045959); INT4 changed it by +0.199439 (2.245398). The final INT8 pack completed a sampled 100-token decode in Ares with 8 MiB RDRAM and Expansion Pak. This confirms software integration only. See the [Ares run report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-tinystories-seed0044-3word-8m-2026-10-01.md).

GPT-6.1 Sol Medium reviewed these results and recommends a controlled decoding/coherence evaluation before further training: 50 previously uninspected validation-story openings plus the existing nine general prompts; greedy, top-k 40 / temperature 0.6, and top-k 40 / temperature 0.8; 100 generated tokens; two fixed seeds for stochastic modes; blind ratings for prompt adherence, character consistency, contradictions, repetition, and episode coherence. If coherence remains weak, pilot matched-compute teacher distillation after checking teacher samples on the same prompts. Astra is not needed for this empirical next step.

## Controlled decoding result

The frozen seed-44 checkpoint was evaluated on the prescribed 59 prompts: 50 held-out 16-word TinyStories validation openings and nine general prompts. Each completion is 100 generated tokens. Greedy has one sample per prompt; each stochastic setting has two fixed-seed samples per prompt. The checkpoint SHA-256 is `3a44a7707b522723dcea38cad46f203bed876af2c589786013f5d6640f5c5209`; the prompt-set SHA-256 is `67eca6a68baa75573e0266ce131940a4ad6848b7944be93cfcd9538a450829e8`.

| Decode | Story samples | Unique-token fraction | Repeated-bigram fraction | Repeated-trigram fraction |
|---|---:|---:|---:|---:|
| Greedy | 50 | 0.4182 | 0.3812 | 0.2990 |
| Top-k 40, temperature 0.6 | 100 | 0.5348 | 0.2066 | 0.1091 |
| Top-k 40, temperature 0.8 | 100 | 0.5913 | 0.1466 | 0.0659 |

Temperature 0.8 substantially lowers token repetition on this set. It does **not** establish semantic coherence: inspected examples still change character identities, contradict events, or drift away from the opening. The general prompts also often turn into children's-story boilerplate; the nine prompts are useful diagnostics but too few to estimate general-domain reliability. The complete generations and category-stratified statistics are in `eval_outputs/miniature/tinystories-finetune-stage3-lr2e-5/coherence-v2/`.

GPT-6.1 Sol Medium recommends pausing further plain TinyStories continuation and next evaluating `HuggingFaceTB/SmolLM2-135M-Instruct` in BF16 on the same 59 prompts, with a consistent continuation instruction and 100-token outputs. Blindly compare the teacher and current student for adherence, identity/object consistency, contradictions, repetition, and episode coherence. Use the nine general prompts as diagnostics, not a broad-domain score. If the teacher shows a clear semantic advantage, run a small matched-token distillation pilot against an equal-budget raw-data control; if it also fails, improve the objective/data mixture before generating a large synthetic corpus. The independent ~4M Ares runtime-sizing experiment can proceed before a larger training commitment; it would establish execution feasibility, not prove that more parameters fix quality. Astra is not warranted for this empirical gate.

## Initial runtime-to-size estimate

The TinyStories-adapted seed-44 ROM completed a 100-token Ares decode. Its measured forward-plus-selection work averaged 0.3025 guest-counter seconds/output token at a 46.875 MHz guest-counter rate. A naive linear compute extrapolation would allow roughly 66M parameters at the 10-second/token budget, but resident memory is the binding constraint: Ares left about 0.75 MiB heap free in the 4 MiB map and about 4.94 MiB in the 8 MiB map for the existing ~2M model. This points to 4M parameters as a plausible first larger candidate for an 8 MiB target, with 5–6M a stretch requiring exact memory accounting. These figures are emulator-based and provisional; details and caveats are in [the runtime/size estimate](EMULATOR_RUNTIME_SIZE_ESTIMATE_2026-10-01.md). Sol Medium review is required before choosing the next model scale.

## Current numerical finding and next experiments

Layer 2's higher-precision host replay is complete. It preserves the input
buffers, packed weights, and quantization locations, but recomputes INT16
codes/scales and changes reduction order; interpret it as a higher-precision
diagnostic, not isolated FP32-rounding attribution. The host-chain difference
persists (FP32 max 0.065125; replay max 0.069625). GPT-6.1 Sol Low found no
substitution bug and no basis for channel-wise amplification claims. See the
[precision replay report](../benchmarks/n64/results/host-fp64-smol-layer2-input-sensitivity-2026-10-02.md).

1. Capture layer-11 intermediate outputs around attention and MLP for the two saved layer-10 input paths to locate where the large p0/c507 activation appears. The pinned MLX block already reproduces its magnitude on both paths. Then continue with layer 13 from the exact captured N64 layer-12 output and a separate host-chain input, preserving both comparisons, hashes, memory accounting, and ROM-backed weight movement.
2. Continue comparing pinned BF16 Smol, affine groupwise INT4, and a higher-fidelity streamed export. Compare deterministic outputs, next-token logits, instruction adherence, repetition, and termination; keep Mac throughput separate from quality conclusions.
3. Implement the exact Smol config and tokenizer/template path, then validate N64-side prompt IDs and projection/logit outputs against the pinned MLX reference.
4. Add a bounded streamed weight reader and choose an 8 MiB working-set design. Account for context-192 FP16 KV (4.219 MiB), one projection/staging buffer, full 49,152-way output computation, tokenizer data, stack, and runtime code. Current FP32 KV and full-pack loading cannot support this checkpoint at that context.
5. Extend or add kernels for Smol's 576- and 1,536-wide reductions, preserving quantization scale boundaries. Start with a correctness reference; measure the vocabulary projection and streamed matrix path before optimizing.
6. Run a short autoregressive Smol decode in Ares from the real packed checkpoint. Report prefill, time to first token, decode guest-counter latency, peak RDRAM, bytes read per token, ROM identity, and generated IDs/text. Extend to 100 output tokens if practical. Keep Ares results separate from physical-console calibration.
7. After one Smol path is stable, run LFM2.5-230M through the same benchmark harness or record its concrete blocker. Consult GPT-6.1 Sol at Low reasoning for consequential choices; ask before escalating to higher reasoning or Astra.

## Important distinction

Current Tensor64 C runtime supports the current 8K-tokenizer hybrid and a dense GQA control. Neither selected official checkpoint loads unchanged. A native-Mac reference and an emulator end-to-end run are distinct results; preserve conversion, tokenizer, license, memory, and numerical-parity caveats for each. Student/teacher and distillation experiments are deferred.
