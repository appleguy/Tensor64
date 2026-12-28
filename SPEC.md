---
intent: By November 30, 2026, Ultra gives short, coherent, knowledgeable, charming answers to convention visitors at at least 1 committed token per second on a physical Nintendo 64.
---

# Tensor64

## Current product contract

**Console context, 2026-12-27.** Every on-console model test and deployment uses a capacity of 128 tokens total. Budget the entire formatted prompt, any previous turns still in context, generated reasoning, reply and terminal tokens together. Use the same capacity for the compiled cache, its memory plan and the replay. Test other sizes on PC only. The earlier 256- and 384-position layouts are historical.

**Target: November 30, 2026.** Ultra gives short, coherent, knowledgeable, charming answers to unfamiliar convention visitors' questions at **≥1 committed token/s on a physical N64**. This is the owner-restated target in [SCO-864 (Tensor64 major thread), decision card](https://mac.local/SCO/issues/SCO-864#document-decision-card) and [Path to Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30). The date is a soft target to drive toward, not evidence of readiness. Bounded topic competence is sufficient; generated answers, coherence and truth matter. See [current user requirements](USER_REQUIREMENTS.md) for the persona and education contract.

Booth input combines **controller-selected suggested questions and a host USB keyboard relay over SC64**. The host relays free text; **all inference runs on the N64**. Output is text, with no TTS in the current plan. Source: owner decisions, [SCO-864, Path to Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30).

## Acceptance gates

These are the contracts in the [SCO-864 decision card](https://mac.local/SCO/issues/SCO-864#document-decision-card), not new measurements or declarations of success. That card and the linked issues hold live results.

| Gate | Required proof | Source |
| --- | --- | --- |
| **G1(a): throughput and replay** | Five runs of at least 128 committed output tokens each, at ≥1.0 committed token/s on the physical N64, with host-replay identity and memory within the declared tier. Accumulate each run across independent prompts that fit the 128-token total limit. Include resets and prompt processing in elapsed time. Count displayed reasoning as committed output and exclude prompt tokens. | [SCO-292 (physical convention demo)](https://mac.local/SCO/issues/SCO-292), decision-card G1, with the Dec 27 console limit |
| **G1(b): convention quality** | A frozen convention panel with short answers of about 24–64 tokens that stop at EOS; score persona and factuality separately. G1(a)'s long throughput runs do not set the visitor-answer length. | [SCO-292 (physical convention demo)](https://mac.local/SCO/issues/SCO-292), decision-card G1 |
| **G2: student quality** | KD improvement ≥0.005 BPB; 16K within +2% of 8K; coherence ≥10/20. Retain the measured FAIL and its original evidence in the source issue. | [SCO-339 (matched student quality)](https://mac.local/SCO/issues/SCO-339), decision-card G2 |
| **G3: trained export and fit** | Export the trained student with the tokenizer of record, name its SHA per run, and include tokenizer cost in the budget. Judge at the stretch tier: ≤8,357,228 B and ≤1,000 ms/token; report strict-tier fit separately. Above 1,150 ms/token or 8,388,608 B means the dense pivot described in the card. | [SCO-303 (deployment fit)](https://mac.local/SCO/issues/SCO-303), decision-card G3 |

[SCO-340 (packed runtime ABI)](https://mac.local/SCO/issues/SCO-340) is a prerequisite of G1/G3, not a separately numbered gate. Preserve PHYS, HOST, SIM and ANALYTIC evidence labels. Forecasts, synthetic runs and replay correctness alone do not prove convention-answer quality. Source: decision-card gate-numbering note and G1/G3.

## Tokenizer of record

**English-only generation; byte fallback for input; Markdown, thinking and control tokens allowed; 16,384 IDs derived per teacher.** Use one native student tokenizer on the console and name the exact tokenizer SHA in each run/export. Include its CPU, ROM, RDRAM and DMA costs. Teacher/student mappings and translation machinery stay off the console. Out-of-vocabulary training examples are filtered under the tokenizer contract. Source: [SCO-864 decision-card, Tokenizer scope](https://mac.local/SCO/issues/SCO-864#document-decision-card) and [owner curriculum input relay](https://mac.local/SCO/issues/SCO-864#comment-e9c610b4-5242-4f49-983b-d32d9d15a311) (local evidence: `/Volumes/NVM/Vision/chatgpt-paperclip/OWNER-CURRICULUM-INPUT.md`, §2.3).

**Frozen Ultra16K is rejected as the deliverable.** Its `b6f63c50` record is a research control only ([SCO-638 (tokenizer/head-rank study)](https://mac.local/SCO/issues/SCO-638)); preserve historical checkpoints and tokenizer fixtures. The current choice is 16K. The plan retains 8K only as a G3 memory fallback, not as the tokenizer of record. Sources: decision-card Tokenizer scope and plan-nov30 owner decisions.

## Missions, readiness and current work

- [Convention education and teacher data](missions/lightning-teacher-match/SPEC.md): early Ultra education, source-grounded corpus and student-consumable supervision; the legacy mission path remains for continuity.
- [N64 runtime](missions/n64-runtime/SPEC.md): physical execution, calibrated evidence and the G1/G3 deployment path.
- [Diffusion text LM](missions/diffusion-text-lm/SPEC.md): retained in scope, **deferred until after November 30**.

In mission manifests, **`active` means in scope, not runnable**. A slice runs only when its actual dependencies and current resource admission permit it; an old status field is not admission. Current priorities and assignments live in [SCO-864 (Tensor64 major thread)](https://mac.local/SCO/issues/SCO-864) and its issue documents. Source: [mission-hierarchy synthesis, Source-of-truth gaps](/Volumes/NVM/Vision/linked/tensor64-project_mission_hierarchy_synthesis.md) and [plan-nov30, Workstreams / Waits until after Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30).

For the November target, plan-nov30 prioritizes coherent short EOS-terminated answers, sequence-level supervision, a frozen quality panel, runtime fit and the booth shell. Older teacher-only selections, logit-KD priorities, dense-candidate exclusions and immediate diffusion work below are historical where they conflict with that plan. Hardware, GPU and spend permissions remain with their existing owners; this document repair authorizes no resource use. Training artifacts retain their UNCLEAN residual lists and evaluation roles never train. Sources: plan-nov30; the standing project instructions supplied with [T-44 (source-of-truth repair)](https://mac.local/T/issues/T-44).

## Source-of-truth map

Root `SPEC.md` is the current product/gate/mission contract; [USER_REQUIREMENTS.md](USER_REQUIREMENTS.md) carries current persona and curriculum requirements. [SCO-864](https://mac.local/SCO/issues/SCO-864) holds the changing plan, decisions and execution state. Mission/slice SPECs describe outcomes and proof; their historical progress records remain evidence. [CURRENT_PROGRAM_STATUS.md](docs/CURRENT_PROGRAM_STATUS.md) and `docs/USER_REQUIREMENTS.md` are historical background where they conflict with these current requirements. Standing repository constraints remain in `AGENTS.md`; proposed wording corrections belong only in `docs/SOT_REPAIR_NOTES.md`. Sources: T-44 scope; mission-hierarchy synthesis, Source-of-truth gaps.

## Superseded — 2026-11-05

The complete former root contract is retained below as historical evidence. Its uses of “current,” “active,” teacher selections and priority order describe the earlier snapshot. The current sections above and the linked SCO-864 documents supersede conflicting wording; no historical measurement has been changed.

<details>
<summary>Previous root SPEC (retained)</summary>

Previous frontmatter intent: Make a convention demo that impresses visitors with coherent, accurate, entertaining, borderline-intelligent text genuinely generated on a physical Nintendo 64 at 1.0 tokens per second or better, using its hardware productively and a deliberately bounded knowledge domain if helpful.

## Objective

Owner, ledger item 69 (verbatim): "We are trying to create a coherent language model at 1 token per second or better that uses all of the machine resources available. There may be other goals in the future, such as Neural Composer, etc., but this is okay for now."

**Current owner focus, 2026-10-29 late evening:** a convention demonstration that makes people impressed by real N64-generated coherent, accurate, entertaining text with a fun, public-safe Ultra persona. A practical assistant use case is not required; a narrower knowledge span is acceptable. Personal-memory features and variable-thinking controls are deferred. This reopens persona as part of a balanced education, superseding older persona deferral, but does not make style more important than coherence or truth. Engram remains learned n-gram lookup, not user-session memory. Already-qualified pretrained checkpoints and current physical/GPU work are preserved.

**Current Project / Mission / Slice structure (2026-10-30):** Tensor64 is the long-lived investment in N64-native language capability and its hardware/data/evidence. Missions define outcomes: the physical convention demo, convention education and teacher data, matched student quality/memory fit, and execution/simulation. Bounded native Slices SCO-309 (successor of SCO-278) and SCO-302 (successor of SCO-279) retain Tensor64 Training ownership; the accepted common dataset/cache from SCO-309 is a genuine prerequisite for SCO-302 training, not its CPU design. Current local-model prompts and lineage tools are `experiments/convention_curriculum_v1/QUICKSTART.md`; the exact map and acceptance are in `PROJECT_MISSION_SLICES.md`. The legacy repository mission slug is retained, not a second queue. Earlier issue IDs remain evidence only. Persona, factual/source boundaries, native GPU admission and original checkpoints are preserved. The staged/blended schedule and distillation/Engram-focused phases are hypotheses to compare, not new universal gates or paid-service authority.

Reading of the standing hardware objective, from the repository's own statements:

- The Nintendo 64 (Expansion Pak, SummerCart64) itself generates the text. No host or cartridge-side accelerator may do so secretly (docs/PROJECT_BRIEF.md "Mission").
- "All of the machine resources" means CPU (VR4300), RSP vector unit, PI cartridge bus, cartridge SDRAM and SD storage, RDRAM and caches, run as one pipelined schedule with the PI bus kept saturated (docs/USER_REQUIREMENTS.md section 1, the 2026-10-10 mandate).
- The October target was 1.0 to 1.5 generated tokens per second, stretch 2.0, with physical INT4/PI/RSP evidence (docs/USER_REQUIREMENTS.md, 2026-10-12 entry). Its 256-token KV target is superseded by the 128-token console limit above.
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

</details>
