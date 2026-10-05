# Tensor64 physical N64 benchmark ladder

This document defines the staged research process for deciding which model
architectures, data layouts, kernels, and runtime schedules are actually good
fits for a Nintendo 64 with Expansion Pak and SummerCart64.

The key rule is that each stage answers a different class of question. A later
stage may combine earlier measurements, but it must not substitute for them.

## Stage 0 — Measurement integrity

**Question:** Can a physical result be trusted?

Establish timing units, telemetry durability, crash/hard-lock recovery,
deterministic fixtures, checksums, provenance, and host-side extraction. Verify
that measurement itself does not materially perturb the workload.

**Required evidence**
- CP0 Count frequency and timing boundaries are explicit.
- Every run has build/ROM provenance and a complete/partial marker.
- Data paths have checksums or independent oracles.
- Hard-locks leave enough persistent state to identify the operation/profile.
- Host scraping is excluded from timed windows.

**Exit criterion:** repeated conservative runs are bit-stable and timing spread
is characterized.

## Stage 1 — Hardware envelope

**Question:** What can the machine and cartridge sustain independent of a model?

Characterize PI, RDRAM/RI, CPU, RSP, cache, DMA, contention, alignment, transfer
size, address locality, timing-register margins, thermals, and failure modes.

This includes the PI frontier work and isolated RI/RDRAM probe.

**Exit criterion:** safe operating envelopes are known for the major buses and
processors, with a conservative production setting and an experimentally
characterized frontier.

## Stage 2 — Primitive kernel characterization

**Question:** What does each irreducible operation cost on the target?

Measure vector dot/GEMV, quantize/dequantize, norms, activation functions,
softmax, recurrence updates, short convolution, reductions, table lookup, and
packing/unpacking. Report cycles, bytes, scratch, numerical error, and overlap
eligibility.

**Exit criterion:** the important primitive operations have physical target
measurements and numerical contracts.

## Stage 3 — Data-layout and execution-form characterization

**Question:** Which representation and scheduling choices make the primitives
cheap enough?

Compare low-bit formats, metadata layouts, tilings, slab sizes, resident versus
streamed state, sequential versus random cartridge access, batching, double
buffering, CPU/RSP placement, and PI/RSP overlap.

**Exit criterion:** each important primitive has one or more viable physical
implementations with known bandwidth/compute/footprint tradeoffs.

## Stage 4 — Architecture motif probing

**Question:** Which *structural model choices* map well to the measured machine?

Benchmark shape-faithful synthetic motifs without requiring a trained model.
These probes compare architecture families and expose costs that parameter
count alone hides.

Required motif families:
- dense FFN: two-matrix MLP versus three-matrix gated/SwiGLU;
- vocabulary head: full sequential scan, smaller vocabulary, shortlist/random
  rows, hierarchical/clustered variants;
- recurrent/SSM/linear-state mixers: state bytes, update traffic, scan cost;
- attention/GQA: KV footprint and context scaling;
- short/depthwise convolution and local mixers;
- MoE: router cost, top-k expert bytes, access locality, resident shared expert;
- weight sharing / looped depth: one-time load plus repeated resident execution
  versus re-streaming each layer;
- multi-token prediction / speculative verification: extra compute/state versus
  amortized weight streaming;
- sparsity / conditional FFN access: useful bytes versus skipped/random bytes.

Each motif must report physical ticks, PI bytes, RDRAM footprint, scratch,
checksums, and a model-independent cost metric (for example ticks per hidden
element, per active parameter, or per token-equivalent).

**Exit criterion:** candidate architecture families can be ranked from measured
target costs before investing in complete model implementations.

## Stage 5 — Composed layer archetypes

**Question:** Do the individually-good motifs remain good when composed into a
realistic layer with shared memory, DMA, and scheduling pressure?

Construct one-layer synthetic archetypes such as Transformer+SwiGLU,
Mamba/attention hybrid, local-conv+attention, MoE block, or looped recurrent
block. Use model-like dimensions and execute the real runtime schedule.

**Exit criterion:** layer-level wall time, overlap, peak RDRAM, and numerical
contracts are measured for shortlisted architecture families.

## Stage 6 — Trace-faithful model simulation

**Question:** What will a full candidate cost before its decoder is complete?

Replay exported tensor geometry and access traces from candidate checkpoints or
candidate configs. Weight contents may be synthetic, but sizes, ordering,
routing, KV/state growth, head shape, and scheduling must match the candidate.

**Exit criterion:** per-token bytes, expected physical critical path, and memory
lifetime are measured for each shortlist candidate with bounded uncertainty.

## Stage 7 — Partial-model and block validation

**Question:** Does the real numerical model behave as the synthetic probes
predicted?

Run real embeddings, one or several real layers, representative tokens, and
real quantized weights. Compare to a host reference at every boundary.

**Exit criterion:** target numerical drift is understood and measured physical
cost agrees sufficiently with Stage 5/6 predictions.

## Stage 8 — End-to-end decoder benchmark

**Question:** What is actual user-visible model performance?

Measure prefill, token generation, full output correctness/quality fixtures,
component overlap, bytes/token, memory high-water mark, and long-context
behavior on physical hardware.

**Exit criterion:** reproducible end-to-end physical results for the selected
checkpoint and runtime.

## Stage 9 — Robustness and production margin

**Question:** Will the chosen configuration remain correct outside a short lab
run?

Repeat across cold/warm boots, long streaming totals, temperature range,
different prompts/context lengths, randomized addresses, and hours of runtime.
Keep the production operating point measurably inside the failure frontier.

**Exit criterion:** the selected hardware timings and software schedule have a
documented reliability margin.

## Stage 10 — Architecture decision and feedback loop

**Question:** What should change in the model itself?

Combine physical measurements with model quality/eval evidence. Attribute cost
to vocabulary, FFN, sequence mixer, active parameters, state/KV, routing, and
quantization. Feed the result back into checkpoint selection, distillation,
training architecture, tokenizer/vocabulary size, quantization-aware training,
and runtime design.

A decision is only justified when both sides are present:
1. **quality evidence** from host/model evaluation; and
2. **physical efficiency evidence** from this ladder.

## Current Tensor64 coverage

- Stage 0: strong; SRAM telemetry, partial checkpoints, crash capsules, capture
  tooling and golden checks exist.
- Stage 1: active; PI frontier is advanced and RI/RDRAM work is underway.
- Stage 2: substantial; CPU/RSP/GEMV/recurrent/attention primitives exist.
- Stage 3: substantial; packed INT2/ternary/INT4, MoE access and PI patterns are
  measured or implemented.
- Stage 4: **next active stage**. Existing schema-5 co-design probes already
  cover recurrent state, packed formats, MoE access and GQA attention. Missing
  high-leverage motifs are FFN topology, vocabulary-head topology, looped
  weight reuse, short convolution/local mixers, and MTP verification.
- Stages 5–10: partial Falcon-specific evidence exists, but there is no general
  cross-architecture pipeline yet.

## Immediate Stage-4 plan

1. Add a streamed-topology probe for two-matrix MLP vs three-matrix gated FFN.
2. Add a vocabulary-head access probe comparing full sequential scans with
   shortlist/random row fetches and smaller vocabularies.
3. Add a looped-depth probe comparing repeated streamed blocks with one-time
   resident load plus repeated execution.
4. Add short-convolution/local-mixer and linear-state/DeltaNet-shaped probes.
5. Add MTP/speculation verification-cost probes.
6. Run the schema-5 co-design ROM on physical hardware at a conservative,
   validated PI profile, then rerun selected cases at the production PI timing
   once the PI frontier study selects it.
7. Use those physical results to build Stage-5 composed layer archetypes for
   the most promising architecture families.
