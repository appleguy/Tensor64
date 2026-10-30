---
intent: Make a convention demo that impresses visitors with coherent, accurate, entertaining, borderline-intelligent text genuinely generated on a physical Nintendo 64 at 1.0 tokens per second or better, using its hardware productively and a deliberately bounded knowledge domain if helpful.
---

# Tensor64

## Objective

Owner, ledger item 69 (verbatim): "We are trying to create a coherent language model at 1 token per second or better that uses all of the machine resources available. There may be other goals in the future, such as Neural Composer, etc., but this is okay for now."

**Current owner focus, 2026-10-29 late evening:** a convention demonstration that makes people impressed by real N64-generated coherent, accurate, entertaining text with a fun, public-safe Ultra persona. A practical assistant use case is not required; a narrower knowledge span is acceptable. Personal-memory features and variable-thinking controls are deferred. This reopens persona as part of a balanced education, superseding older persona deferral, but does not make style more important than coherence or truth. Engram remains learned n-gram lookup, not user-session memory. Already-qualified pretrained checkpoints and current physical/GPU work are preserved.

**Current training execution:** Tensor64 Training owns SCO-278 topic-focused teacher-logit recording under existing SCO-139, using otherwise-spare admitted 4090 capacity and the qualified published exact-Base 8B teacher. SCO-279 compares staged versus blended language/factual/dialogue/persona education on matched data and budgets. The initial sampling ratios are experiments, not owner-imposed optimality claims. The design is `/Volumes/NVM/Paperclip/ops/convention-curriculum/education_design_v1.md`; source-linked issue document is `/SCO/issues/SCO-278#document-convention-education-v1`. Reuse native queue/lease mechanisms and existing owners, do not create extra scheduling or review ceremony. No new cloud or paid inference is authorized.

Reading of the standing hardware objective, from the repository's own statements:

- The Nintendo 64 (Expansion Pak, SummerCart64) itself generates the text. No host or cartridge-side accelerator may do so secretly (docs/PROJECT_BRIEF.md "Mission").
- "All of the machine resources" means CPU (VR4300), RSP vector unit, PI cartridge bus, cartridge SDRAM and SD storage, RDRAM and caches, run as one pipelined schedule with the PI bus kept saturated (docs/USER_REQUIREMENTS.md section 1, the 2026-10-10 mandate).
- Target: 1.0 to 1.5 actually generated tokens per second, stretch 2.0, 256-token resident hot KV, with physical INT4/PI/RSP evidence (docs/USER_REQUIREMENTS.md, 2026-10-12 entry).
- Capacity first (owner priority, 2026-10-19): the largest, most capable model that still holds 1.0 tokens per second, before more detailed training (docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md).
- Architecture policy (owner direction): exclude fully resident dense models from Tensor64's candidate portfolio. Use the PI bus, cartridge storage, RDRAM and caches as productive parts of the inference schedule; compare sparse conditional, Mamba2 and diffusion candidates by measured or calibrated end-to-end throughput, quality, capacity and overlap. Residency of selected buffers or components remains a scheduling choice, but it does not make a fully resident dense model an eligible candidate.
- Newest direction (owner O43 to O46): match the Nemotron-3.5-Lightning-30B-A3B Base teacher with the rebuilt Lightning-matched 16K tokenizer, quantise the teacher on the 4090s, collect trainer logits, retrain and heal for our tokenizer, build new T64 iterations. The plan of record is docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md.
- Owner direction 2026-10-29 (Paperclip SCO-127, 08:30Z): generate distillation training data from LFM2.5 (the 24B-A2B and 8B-A1B Bases share one tokenizer) and start new student training that uses distillation as effectively as possible rather than plain cross-entropy training; research how best to train the MoE, Engram and recurrent-core parts; keep the Mamba2 and text-diffusion research lanes active and decide whether to take them forward; keep deepening the Tick simulator toward VR4300 pipeline-level and RSP dual-issue-level hazard modelling. The Lightning CE control (seed 1996) stays as the matched baseline.

## Missions

1. `lightning-teacher-match`: slices `teacher-quant-cache`, `tokenizer-match`, `student-iterations`, `eval-integrity`.
2. `n64-runtime`: slices `sc64-fault`, `hardware-loop` (console runs, SC64 lock, raw evidence and scoped verification), `bit-exact-deployment` (at least 1.0 tokens per second on the physical console, all resources used).
3. `diffusion-text-lm`: slices `landscape`, `cost-model`, `small-scale-screen`, `n64-fit`.

## Current cross-mission priority: evidence for the Pro architecture thread

Keep the existing approved GPT-6 Pro Web thread engaged with decision-changing Tensor64 evidence. Produce focused packets from Tick predictions, physical RSP/PI/RDRAM measurements, tokenizer and teacher/student quality work, and concrete sparse, Mamba2 and block-diffusion execution schedules. Bring new measurements and unresolved trade-offs back to that thread with a detailed question when they can change a candidate, schedule or experiment; preserve the reply and thread URL, then turn useful advice into bounded local tests. Fully resident dense models remain excluded. Web discussion is an input to the co-design loop, not a prerequisite for physical runs or training, and analytic Web estimates never become physical measurements. The saved Pro follow-up is `qitem-20261028043326-2c4f30c216924053` turn 002; the next packet should include the RDRAM timing ladder result and, when available, the production-shaped multi-position Q6 and integrated PI–RDRAM–SP measurements.

Parked, not now: Neural Composer and the N64brew mirror (docs/PARKED.md, each with its revive trigger).

## Standing gates

The two WRX RTX 4090s are operated directly and autonomously by t64-training (owner O59). The new wrx-lead@wrx owns general host work, GPU admission, reboots, driver and hardware stops, GPU 2/3090 and GLM; wrx-oc@wrx owns overclock, BMC, voltage and timing topics. Their stops in their host scope win. No cloud or paid spend without the owner's words. Physical console operations use the SC64 lock, bounded recovery and private raw capture. Tick prediction is optional and never blocks physical acquisition; when used, commit it before the run it predicts and score it afterward. A strict verifier failure limits the evidence claim rather than forbidding a capture. Failed runs are preserved. Training, teacher scoring and distillation are authorized (owner, 2026-10-29: proceed under owner-accepted residual risk; Stage A / Stage B are the roles); the only gate before a GPU job is fresh current resource admission, and artifacts carry the UNCLEAN label with the residual list. Held-out and locked evaluations never train. Timing predictions come from the simulator or a measurement, never from an LLM estimate. AGENTS.md stays authoritative for repository rules.

## Current owner-directed RDRAM priority (2026-10-29)

Use available SC64 console time systematically to pursue the highest correct RDRAM performance for the Tensor64 workload. A null result from one benchmark or timing rung does not close the search; compare distinct CPU, cache, PI, SP-DMA, placement, VI, and row/bank workloads, and test explanations for no-gain timing changes. Do not impose a console-time scarcity, arbitrary experiment-count, or extra approval gate on runs already authorized by the owner. Keep each measurement bound to the actual ROM, board/Pak, configuration and raw capture; preserve the shared SC64 lock, restore boot/stock state, and stop an affected arm on corruption, timeout, unexplained register changes, failed restoration, or missing integrity evidence. Do not change firmware/voltage or spend. RDRAM throughput and timing remain measured separately from model quality or physical token rate. The held-out/locked training exclusion is unchanged. Diffusion and Mamba2 research lanes are open (owner, 2026-10-29); diffusion training stays a research-scale question until evidence supports more.
