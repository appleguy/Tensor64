# Tensor64 cloud-agent handoff packet

> Historical transition notes. The cloud workflow and branch state below are retired; current repository operations use the single local checkout /Volumes/NVM/AI Coding Projects/Tensor64 on main. See docs/REPOSITORY_WORKFLOW.md.


**Updated:** 2026-10-02 8:58 AM PDT  
**Transition:** Manual, at the user's direction.  
**Workspace:** `/Volumes/NVM/AI Coding Projects/Tensor64`  
**Branch:** `main`, currently based on `b6df320`

The `tensor64-cloud-handoff` heartbeat has been canceled. The user will
initiate the cloud transition manually. At that time, verify Desktop Commander
and workspace access before continuing. Cloud task creation has no model
override; use the strongest model available to the Tensor64 Work project, and
do not schedule or create a duplicate handoff.

## Active objective

Benchmark real, officially released instruction-tuned checkpoints with modern
architectures. Work first on `HuggingFaceTB/SmolLM2-135M-Instruct`, revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`, then use
`LiquidAI/LFM2.5-230M`, revision `40cb2ad3b3044d5a41eee083a6103c8b523afa45`,
as the convolution-plus-GQA comparator after the Smol path and harness are
stable. Do not substitute `LiquidAI/LFM2.5-230M-Base`. Use the released
checkpoint weights; student/teacher training, distillation, and further
from-scratch training are deferred.

The first path should produce a short-prompt, roughly 100-token Ares decode
with latency, RDRAM/working-set accounting, weight movement or streaming costs,
and text examples. The user's approximate target is 10 seconds per output
token. Keep native-Mac baselines, Ares counters, and future physical-console
measurements distinct. Ares does not establish EverDrive X7 or SummerCart64
transfer speed. The user owns an N64 and EverDrive X7; this milestone remains
emulator-only.

**Execution priority for the next agent:** get a complete end-to-end inference
path running first, then establish a baseline and optimize performance. Existing
per-layer numeric comparisons are historical feasibility/debug artifacts; they
are not a gate for extending the model or producing an initial generated
sample. Limit numerical work to basic runtime sanity checks (for example,
finite outputs, valid token IDs, and no crash or memory corruption). Do not
continue layer-by-layer error analysis, precision tracing, or cross-runtime
numeric diagnosis unless the user later asks for it. If a basic sanity check
reveals a blocker, report it and do only the minimum investigation needed to
unblock the end-to-end run.

## Goal update (2026-10-02, cloud session)

Supersedes the model order in "Active objective"; the safeguards there still apply (no
training/distillation, guest vs host vs console numbers kept separate, no per-layer numeric
diagnosis unless asked). Work runs in the cloud VM (Ares + libdragon built there), not on the Mac.

**Current goal:** run `tiiuae/Falcon-H1-Tiny-90M-Instruct` (rev
`e6389502a0b12cd8da894b395ba5bf7436873b16`; hybrid parallel Mamba2 + GQA attention, 24 layers x 512,
vocab 32768, ~90M params, ~50 MB streamed/token) end to end in Ares, record a baseline (generated
text, guest time per token, prefill, RDRAM, weight movement), then profile and optimize the largest
bottleneck. SmolLM2-135M-Instruct is finished and archived (below); LFM2.5-230M is dropped. Co-design
observations are kept in `docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md`.

**Archived: SmolLM2-135M-Instruct** (branch `smol-e2e-decoder`, results in
`benchmarks/n64/results/cloud-ares-smollm2-g64-100tok-gravity.md`): complete end-to-end 100-token
Ares run; decode 33.4 -> 14.6 guest s/token (vectorized rows-in-lanes RSP GEMV, double-buffered
slab streaming, group-major epilogue), PI-bound at the default timing; prefill ~109 s for 34 tokens.

**Open optimization ideas (apply to Falcon after the baseline):** batch prompt positions per weight
DMA, cheaper CPU epilogue, vocabulary-head reduction (needs user approval; changes behavior),
PI-timing experiments (unvalidated on hardware).

## Completed state and current evidence

Ares v148 has run the pinned SmolLM2-135M-Instruct causal block implementation
for layers 0–12 over the 37-token chat-template prompt `In 1945 Japan`. The
current implementation is still a layer probe, not an end-to-end model: full
30-layer inference, final RMSNorm, vocabulary projection, token selection,
KV-cache updates, and autoregressive generation remain to be integrated.

A representative layer's complete 37-position pass takes about 20.9 Ares
guest-counter seconds. This is not host elapsed time, a full-model prefill
time, or generated-token latency. The probes report about 5.6 MB tracked peak
working memory in an 8 MiB RDRAM map, but omit several runtime allocations, so
this is not a full-model memory proof. Use these only as feasibility context;
measure the complete path directly before estimating its performance.

Basic same-input arithmetic checks were recorded for the individual probes.
There are also unresolved path-sensitivity observations from deeper comparisons.
The user has explicitly deferred further layer-wise accuracy analysis and
precision diagnosis until they ask for it; neither finding blocks the initial
end-to-end implementation. Full per-layer measurements, ROM/input/output
hashes, and logs remain in `benchmarks/n64/results/` and the evaluation data on
`/Volumes/NVM`.

## Cloud lead's next technical gate

The immediate deliverable is a runnable end-to-end SmolLM2-135M-Instruct
inference path in Ares. Extend the existing implementation through all 30
decoder blocks, final RMSNorm, tied vocabulary projection, token selection,
official tokenizer/chat-template handling, and an autoregressive loop with KV
state. Reach a small usable emulator demo first; then run a short prompt (up to
the user's 16-word range) and work toward the roughly 100-token sample. Preserve
the trivial UI if it is already usable, or add the smallest UI needed to enter a
prompt and view generated text.

Follow this order:

1. Review the current working tree and reusable probes, then complete and smoke
   test the end-to-end path. Use basic sanity checks only; don't hold the first
   generated sample to layer-wise numeric tolerances.
2. Record a baseline for generated output, time per generated token, prompt
   processing, peak working set/RDRAM, and weight loading or streaming. Label
   Ares guest counters separately from host elapsed time and physical-console
   estimates.
3. Profile the end-to-end baseline at a coarse level and optimize the largest
   measured bottleneck. Re-measure after each material change and retain the
   baseline for comparison.
4. Defer deeper numeric accuracy work—including the open layer-2 path
   sensitivity and layer-11 intermediate investigation—until the user asks to
   resume it. If a basic runtime sanity failure blocks generation, report the
   symptom and perform only the minimum diagnosis/fix needed to make progress.

Do not launch training or distillation. Continue using the pinned released
checkpoint and honor the NVM and CPU safeguards below. GPT-6.1 Sol Low review is
available for bounded technical decisions; notify the user before proposing a
higher reasoning level or Astra.

## Machine and repository safeguards

- Desktop Commander currently lists `Scotts-Mac-Pro.local` online (device ID `3ba7417a-46df-423e-b34d-8bf3a5f308ca`). Recheck at takeover; this does not guarantee the cloud task inherits the connection.
- At 08:39 PDT, a single machine-wide CPU snapshot was 43.6% busy (not a 30-second average); no Tensor64 inference process or Ares process was running. The user's prompt-demo Ares PID `28055` was last seen at 03:23 PDT and was absent at 08:39 PDT. Allow headroom before starting another inference run, recheck sustained CPU, and preserve any process the user starts manually.
- `/Volumes/NVM` had 1.8 TiB available at 08:21 PDT. Recheck space before starting.
- The user's limit is machine-wide CPU below 70% sustained for 30 seconds. Recheck global CPU before long work and pause or reduce work if needed.
- Keep all checkpoint, evaluation, and generated data on `/Volumes/NVM`; use native macOS/arm64, not an x86 container. Recheck space at takeover.
- The worktree is not clean. Untracked directories may contain multiple files, and no changes were committed or pushed. Preserve every existing file and change. Do not reset, clean, discard, or check out over the work. Recheck status and review relevant diffs at takeover.
- The currently active stored goal benchmarks SmolLM2-135M-Instruct first and LFM2.5-230M second, records native-Mac/Ares performance and examples, keeps NVM/CPU safeguards, and defers training/distillation. Keep it active.

## Primary references

- [Pretrained-model benchmark report](PRETRAINED_MODEL_BENCHMARKS_2026-10-01.md)
- [Open-checkpoint workstream plan](OPEN_CHECKPOINTS_AND_QUALITY_PLAN_2026-10-01.md)
- [N64 benchmark instructions and build notes](../benchmarks/n64/README.md)
- N64 model-decoder implementation: `benchmarks/n64/model_decoder.c`
- [Latest full-prefix Ares probe report](../benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-layer0-causal-prefill-g64-8m-2026-10-02.md)
- [Layer-0 probe implementation](../benchmarks/n64/smol_block_probe.c) and host reference (`benchmarks/n64/reference_smol_layer0_block.py`)
- Historical layer diagnostics and their detailed provenance are available in `benchmarks/n64/results/`; consult only if later needed for user-requested numerical debugging.
- Workstream history: [research log](RESEARCH_LOG.md)

## Ready-to-use cloud-agent kickoff

> Lead the Tensor64 pretrained-checkpoint N64 benchmark using
> `docs/CLOUD_HANDOFF_2026-10-02.md` as the source of truth. The user requested
> a more capable cloud agent for this transition; use the strongest model
> available in the Tensor64 ChatGPT Work project. First confirm
> Desktop Commander access, machine-wide CPU/load, NVM availability, running
> Ares processes, model revision, Git branch, and all existing working-tree
> changes. Preserve every local change and any process the user started. Do not
> train or distill. Your first priority is a complete end-to-end
> SmolLM2-135M-Instruct inference run in Ares: all 30 decoder blocks, final
> RMSNorm, tied vocabulary projection, token choice, tokenizer/chat template,
> KV state, and autoregressive generation. Build the smallest usable emulator
> UI and produce an initial short-prompt sample; then work toward roughly 100
> output tokens. Basic runtime sanity checks are enough for this first pass.
> Do not continue per-layer accuracy analysis, precision tracing, or
> MLX/N64 cross-runtime diagnosis unless the user asks for it. Once end-to-end
> generation works, measure a baseline (generation latency, prompt processing,
> memory/RDRAM, and weight movement), then profile and optimize the largest
> measured bottleneck. Keep Ares guest counters separate from host elapsed time
> and physical-console performance. Keep machine-wide CPU below the user's 70%
> sustained ceiling and all data on NVM. Preserve existing work and record
> reproducible results. Use GPT-6.1 Sol Low reviews when useful; notify the user
> before escalating to higher reasoning or Astra.
