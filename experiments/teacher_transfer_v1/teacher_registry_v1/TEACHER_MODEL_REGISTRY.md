# Tensor64 — Authoritative Teacher Model and Tokenizer Registry

**Decision date:** November 2, 2026 (Pacific)
**Owner:** Scott's Agents / Tensor64 Lead (Paperclip SCO-396)
**Canonical editable source:** This document plus `TEACHER_MODELS.json` in the same Tensor64 directory, mirrored into Paperclip issue document key `tensor64-teacher-model-registry` on [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396).
**Scope:** English-language, text-only teacher and native-tokenizer qualification for the **existing frozen Ultra16K student**.
**Authority:** Current owner changes below supersede *prior candidate lists and offload plans*. Old experiments remain evidence, not instructions to reactivate a model. **An active candidate is not an admitted running model.**

## Executive decision (owner instruction, November 2)

1. **Qwen3.8-27B: RETIRED.** Previous research and measured performance remain in the history. Owner judged it too slow. No new loading, lease, runner restoration, inference or scoring. Qwen3.8-Flash-Next is also not active under a single-24GiB-GPU rule.
2. **LFM2.5-8B-A1B and LFM2.5-24B-A2B: BOTH PARKED.** Neither original post-trained checkpoint has an officially supported, true reasoning-off mode. Liquid AI calls the 8B *reasoning-only* and the 24B *always thinking*. Modified third-party prompt templates or forcibly closing `</think>` are **not** accepted as native nonthinking mode. The 24B Base is an untrained chat-behavior control, not the post-trained direct-answer teacher. Therefore **there is no active LFM2.5 size** matching the owner's criterion.
3. **ACTIVE RESEARCH SHORTLIST:** NVIDIA Nemotron 3.5 Lightning 30B-A3B (post-trained), Groot-19B-A3B-261023, Qwen3.6-35B-A3B, and Ling-3.0-tiny. These are the specifically requested candidates. The models have official no-thinking/hybrid mode support, but no current zero-offload WRX80 teacher run has yet passed *all* the new acceptance gates.
4. **OLDER LFM2-24B-A2B: investigated, parked alternate.** Unlike LFM2.5, the older model is natively non-reasoning. Its exact official Q4_K_M GGUF (14,415,473,952 bytes), original HF↔GGUF tokenizer ID/merge parity and 65,536→Ultra16K static adapter are verified. It is retained as a potential direct-answer substitute but **not automatically activated** by a request to keep one of the two LFM2.5 sizes.
5. **ONE FULLY RESIDENT GPU, NO OFFLOADING.** The entire selected quantized model, including every expert/layer and output head needed by the test, must load on **one** of the WRX80's RTX 4090 (24GiB) or RTX 3090 (24GiB). **No CPU expert/layer offload, WSL placement trick, multi-GPU tensor/model split, or partially resident substitute.** A positive, *measured* stability headroom after model, KV cache, compute buffers and selected context is mandatory; its amount is flexible, not a fixed 6GiB requirement from the old experiment planning. Existing installed supervisor locks, WHEA/driver and lease safety still apply. If a supervisor has a hard 6GiB threshold, any change must be made explicitly via its supported authority/validation mechanism, not bypassed in a child launcher.
6. **No standing teacher inference reservations.** Paperclip's standing local inference authorization currently names only GLM 5.3 and DeepSeek V4.1. Active research status **does not itself** change that host allocation rule. Any teacher model load must be separately admitted task-scoped with the Tensor64 Lead/Training owner, original model source pins, canonical GPU UUID/CAS, real occupancy and no impact on GLM/DeepSeek. No paid inference.
7. **Student source boundaries unchanged.** The Ultra student tokenizer and trained checkpoint are frozen. C1 is scoring-only; private-research-only 27K sources and lockbox data are not automatically student-training-authorized. Do not infer improved KD from token overlap or static adapter correctness alone.

### Definitive LFM2.5 reasoning finding

| Original checkpoint | Native reasoning-off? | Status | Source |
| --- | --- | --- | --- |
| `LiquidAI/LFM2.5-8B-A1B` | **No**; publisher explicitly describes it as reasoning-only with an explicit chain of thought | **Investigated, parked**; retain high-quality historical BF16/Q8 soft-label controls | [Publisher release blog](https://www.liquid.ai/blog/lfm2-5-8b-a1b), [official model card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) |
| `LiquidAI/LFM2.5-24B-A2B` | **No**; publisher says it always thinks; forced end-of-thought insertion is discouraged | **Investigated, parked** | [Official model card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B), [Liquid AI's direct response](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/discussions/2) |
| `LiquidAI/LFM2-24B-A2B` (older, **not** LFM2.5) | **Yes**, native direct-answer/non-reasoning instruct | **Investigated, parked alternate**, separately eligible for promotion | [Original model](https://huggingface.co/LiquidAI/LFM2-24B-A2B); official GGUF identity locally verified |

A third-party LFM2.5-8B no-think-template fork exists but acknowledges that it **does not change reasoning-trained weights**. It cannot satisfy the original-checkpoint reasoning-off qualification.

## Active research roster (four named models; none automatically loaded)

<small>“VRAM candidate” is a file-size/architecture plausibility assessment, **not** a measured all-layers-resident pass. Prior tests that used CPU experts are explicitly disqualified by the new policy.</small>

| Model and source | Nonthinking mode / focus | WRX80 size and fit status | Tokenizer evidence | Next meaningful qualification |
| --- | --- | --- | --- | --- |
| **NVIDIA Nemotron 3.5 Lightning 30B-A3B**, post-trained [original](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | Official `enable_thinking=false`; general English and instruction/agentic | Original staged Q8_0 **35.00GB**, **fails** 24GiB residency. Historical IQ4_NL 18.92GB exists but the owner's earlier **Q8-quality minimum** was not waived. No accepted, fully resident run. | **Best current Ultra16K boundary match**, 91.78% / 91.13% / 88.96% (legacy/web/wiki). | Identify a **qualified quality-acceptable** quant that loads entirely on 1×4090, compare with a higher-precision scoring/behavior reference and prove no CPU experts. Do not silently promote IQ4. |
| **Groot-19B-A3B-261023**, [GrootTeam](https://huggingface.co/GrootTeam/Groot-19B-A3B-261023) | Official nonthinking `enable_thinking=false`; agentic and reasoning-weighted, so test English direct answers | Q8_0 staged **20.22GB** file, tight buffers; historical “single-GPU + CPU experts” experiment is **not** a pass now. Official Q4_K_M ~11.7GB or FP8 ~20.9GB options; *not staged* in this run. | Shared ordinary BPE with Qwen3.6 family; 90.17% / 89.31% / 87.49%. | Prefer official Q4 (or an accepted higher precision that really fits); preflight full tensor offload count, KV, full resident VRAM, no-thinking EOS and source-qualified English-answer quality. |
| **Qwen3.6-35B-A3B**, [Qwen original](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Official `enable_thinking=false`; multimodal capable but **text-only scope**, omit vision projector | A qualified Q4-class GGUF is roughly **20–22GB**, depending on converter. No current staged model or full VRAM-resident run. Q8 ~38GB is outside one card. | Same ordinary BPE geometry as Groot, with model/special-token differences. 90.17% / 89.31% / 87.49%. | Pin **one** original quant and chat template; test no offload and practical context, then matched text-only answer quality and teacher full-head economics; no redundant tokenizer sweep. |
| **Ling-3.0-tiny**, [inclusionAI](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | Official hybrid reasoning with per-request `enable_thinking=false`; lightweight general/agentic | Official FP8 ~11GB, INT4 ~8GB, BF16 ~16–18GB. WRX has its **original tokenizer** only; no staged weights or accepted runtime. | Distinct tokenizer, 89.71% / 89.00% / 87.40%. | **Best low-cost first full-residency experiment**: source-pin official FP8 (or BF16 if truly fits), verify supported hybrid runtime and no-thinking mode, evaluate English quality and accepted labels/sec. |

**VRAM and computation:** WRX80 has two 24GiB RTX 4090s and one 24GiB RTX 3090. Snapshot at document creation: GPU0 physically occupied by DeepSeek (despite historical `free` lease entry), GPU1 and GPU2 physically idle; this **is not a future reservation**. Recheck both the real physical GPU process list and canonical `/Volumes/NVM/AI_Agent_Runtime/state/wrx80/gpu-lease.tsv` immediately before a launch, not from this snapshot. All candidates may be parked temporarily if no safe single-card load exists. Keep realistic context and sufficient safety margin; reducing context for memory is allowed if disclosed and matched across comparisons.

## Investigated but parked (retain research, never relaunch automatically)

| Candidate/variant | Reason or historical finding |
| --- | --- |
| **Qwen3.8-27B**, post-trained Q4 | **Retired by owner: too slow** for this program. Prior 4090 generation (~38–47 tok/s) and attempted 248,320-class full-logit scoring (11 partial rows before connection reset; exit1) remain archive-only. Qwen relaunch and standing reservations had already been withdrawn. Do not reopen just because a transport-mock test passed. |
| **Qwen3.8-Flash-Next** | Previously requested as an Engram-like strong teacher; too large for one 24GiB GPU at acceptable precision. Reference/benchmark only, not active. |
| **LFM2.5-8B-A1B**, post-trained BF16/Q8/Q8_K_XL | Extensive 128,000-output BF16/Q8/ByteLevel/BPM and student-window experiments, but no official native reasoning-off; parked by current owner decision. All historical results remain valuable as numeric controls. |
| **LFM2.5-24B-A2B**, post-trained | Always thinking; tokenizer file **byte-identical** to the 8B post-trained checkpoint, but no need for separate operational comparison. Parked. |
| **LFM2.5-24B-A2B-Base** | Different pretokenizer regex, same ordinary vocab/merges/special IDs; 4,879 real ASCII cohort and 4,096 synthetic ASCII strings showed matching tokenization. A base LM is **not** the direct-answer post-trained teacher. Reference-only. |
| **Older LFM2-24B-A2B Q4** | **Potential non-reasoning substitute, not a fifth active model.** Exact official 14,415,473,952-byte GGUF staged on WRX and verified against 63,893 ordinary token IDs, 509 added-token IDs, all 63,683 BPE merges, and EOS7/BOS1/PAD0. Static 65,536→Ultra first-hop map validated with 13 synthetic full-softmax tests. **No actual model logits, quality or all-VRAM residency measured yet.** Promote only with a new explicit owner decision. |
| **Nemotron IQ4_NL and other quality-below-target historical quants** | Keep receipt but do not count as an accepted Nemotron candidate without documented reference-fidelity and quant-quality decision. |
| **Qwen3.5-35B-A3B-Base**, **Qwen3.5-9B Base** | Earlier base-model language-model/control studies, separate from post-trained instruction behavior. |
| **Gemma 4 26B-A4B**, **OLMo-Hybrid-7B**, **Granite 4.1 8B**, **Dory1.0-4B** | Explicitly appeared in previous teacher surveys/benchmarks. Historical comparison pool, not active under the owner's narrower current shortlist; no implication they are bad teachers. |
| **Gemma 4, Ling-3.0-flash, Step-3.5 Flash, DeepSeek V4/large models** | Prior surveys and/or memory-fit alternatives. Excluded here when larger than one card, domain-misaligned or lacking a source-pinned qualified local inference route. |

**No silent substitutions:** `Qwen3.6-35B-A3B` is not the retired `Qwen3.8-27B`. `LFM2-24B-A2B` is not `LFM2.5-24B-A2B`. Post-trained teachers must not be compared as if they were their Base models.

## Frozen scientific evidence ledger (which measurements actually mean something)

| Experiment / receipt | Status and conclusion | What it does **not** prove |
| --- | --- | --- |
| **713 train-role strict-ASCII teacher-tokenizer panel**; 2026-11-01 `TOKENIZER_DISTILLATION_HANDOFF_20261101.md` | Nemotron ~91.78% Ultra boundary coverage, LFM2.5 ~90.37%, Qwen/Groot ~90.17%, Ling ~89.71%. Exact source SHA `d2276d79...`. | Independent lockbox, teacher answer quality or full probability mapping |
| **4,879 matched rows, source-group blocked**; `lfm24_tokenizer_family_v1/ALL_TEACHER_DIAGNOSTIC_GEOMETRY_V1.json` SHA `648ff86c...` | Independent held-aside web (1,667 rows) + Wikipedia (2,499) and 713 legacy on common denominator. Nemotron leads all three. Older LFM2-24B exceeds LFM2.5 by 0.50–0.59 percentage points with paired confidence intervals excluding zero. | Global semantic disjointness or usable logits; these datasets remain research-only |
| **27K design and diagnostics + alternative 16K tokenizers** | Frozen Ultra better for *multi-teacher* structural overlap than generic ASCII-pruned / aggressive repair candidates; LFM-specific BPE improved LFM alignment by +1.22/+0.90 pp on web/wiki but hurt Nemotron and Qwen. | Training success of a newly initialized head or a proof of exact KD |
| **LFM2.5-8B original full-head logits** (SCO-301 / SCO-414) | Accepted 660×128K source BF16/Q8/Q8_K_XL scoring and partial first-hop projection, 582/606 direct gold-token matches. Full- vs prefix-dependent numerical behavior exists in selected native/HF backends; investigate masking and BF16 shape effects. | Authoritative future KD labels or better student coherence, especially now parked |
| **C1 byte-prefix bounds**; Tensor64 commits `1ae1ae1b`, `1c8d934a`, `36ddd647` | On 24 mismatches, many teacher token byte sequences extend the student's gold-token bytes; byte-prefix probability and first-hop Ultra **ID** mass are different events. | Exact canonical multi-token student likelihood |
| **J4 CE vs KD, two seeds** | Primary preregistered improvement gate FAILED. Later matched windows show gains concentrated at reset positions; one unblinded quality study had 0/160 coherent continuations. | Any teacher proved to improve end-user answer quality |
| **Qwen3.8 Q4 historical full-head failure**; SCO-396 `tensor64-qwen38-partial-recovery-20261102` | 11 complete 248,320-way rows before reset, parent exit1. Four bounded Qwen answers historically generated. A 15-case **synthetic-only** bounded-transport test passed on Mac and WRX, never actual model acceptance. | Reason to reactivate Qwen3.8; owner explicitly retired it |
| **Older LFM2-24B 65K source/GGUF parity**; `lfm24_tokenizer_family_v1`, commits `5e34efdb`, `d60339fc`, `2be3e95c` | Exact tokenizer identity, full output-class accounting and synthetic 13-case FP64 mass test pass; model Q4 staged. | Zero-offload runtime fit or model superiority |

Core evidence lives in the **same Tensor64 repository**, and source-scoped original receipts remain under private WRX/Mac volumes. Do not copy raw C1 rows, text, logits, weights or secret-backed auth into this registry. Original `SCO-396` supporting documents remain linked historical evidence, not competing active lists.

## How a teacher becomes admitted (mandatory; no offload)

**Stage R0: catalog/metadata.** Public exact model/revision/quant SHA, license/rights review, tokenizer ID/merge identity and official native reasoning-off support, source-role policy and selected test context.

**Stage R1: physical admission.** Fresh exact GPU UUID, canonical CAS lease, actual physical process and VRAM audit, temperature/driver/WHEA/PAUSE/SC64 checks, installed supervisor authorization. Load **every** model layer/expert on one physical GPU (`--split-mode none`, full `n_gpu_layers` where relevant; verify the log and effective offloaded tensor count). No automatic fallback or CPU MoE, no second GPU. Capture peak VRAM at target context, output-head and KV allocation, positive headroom; reserve is adjustable but the health gate cannot be silently disabled. On failure, retain evidence and park the attempted quant without retry loops.

**Stage R2: model correctness and economics.** Official chat template, *native* `enable_thinking=false` / direct-answer output verified, no reasoning leakage, EOS/answer termination and repetition. Test identical source-qualified **English** factual, instructional, long-form and N64-related prompts. Record correct-answer count, hallucinations, exact-match domains, source-aligned and accepted tokens/sec, peak VRAM, prompt prefill and complete scoring head availability. Compare teacher outputs at equal prompt budget and no paid judge. Record a teacher-quality confidence interval on paired documents; do not use vendor benchmark standings as an unqualified winner.

**Stage R3: distillation relevance.** Sequence-level SFT/CE into frozen Ultra is the universal baseline; byte-prefix/complete-vocab KD is optional after source-normalized logits, residual, tokenizer special controls and canonical multi-hop correctness. Compare teacher cross-entropy/KL only on source-qualified positions, full source distribution (not top32 renormalization), then equal-budget student CE-versus-KD on permitted train/validation/held-out families. The best teacher is the one with reliable **student-quality improvement per GPU-hour**, not necessarily the highest tokenizer overlap.

**Admission statuses recorded separately:** `candidate active` / `original weights pinned` / `all layers fully VRAM resident verified` / `no-thinking behavior verified` / `full-head scoring qualified` / `student benefit accepted`. Every status has exact timestamp, model revision, quant SHA, CUDA/native runtime version, source SHA, exit code, owner, and quantitative receipt. No promotion on a simulation or a CPU-offloaded smoke.

## Live operations and update contract

- **Paperclip integration owner:** [SCO-396 Tensor64 Lead](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396). SCO-413 owns historical tokenizer-adapter research; SCO-414 Training/scoring is **currently blocked on provider quota** and source/runner policies. Do not repeatedly wake exhausted Codex. Report a new source-independent GPU finding only after a real accepted run.
- **Teacher source history:** [SCO-301](https://Scotts-Mac-Pro.local/SCO/issues/SCO-301). Existing training-question interaction `48b85ce9-64cc-4227-8031-e8d17f931cd1` remains pending; do not interpret it as clearance for new student training.
- **Source of truth:** Change `TEACHER_MODELS.json` and this `TEACHER_MODEL_REGISTRY.md` *together* in one small Git commit, run `validate_registry.py`, then update the native SCO-396 document using `pc issue document:put ... --base-revision-id <currentRevisionId>`. Verify its body SHA equals the committed file. A new contradictory model/status in an old plan must defer to this registry, not overwrite it.
- **Freshness:** Candidate status is an *owner decision* and remains until changed; device occupancy, GPU fit, source links, quant size, quota and issue-run status are time-varying. Re-read live state before each actual experiment and attach a dated measurement receipt. Do not claim this document itself continuously monitors GPUs.
- **History:** Do not delete abandoned model files, source logs or training artifacts. Preserve research data and public staged models at least through November 30, 2026; any subsequent cleanup follows the authorized existing archival/rollback mechanism.

## Decision log

| Date | Decision | Rationale |
| --- | --- | --- |
| 2026-10-23–25 | Survey broad teacher pool | Benchmarks and 48-window source NLL did not identify a decisive quality winner; freeze source-family and student-effect comparisons. |
| 2026-10-30–Nov 1 | Investigate Nemotron, LFM2.5, Qwen3.8, Groot, Ling, Qwen3.6 | Pinned native tokenizer and several full-head/hardware tests; preserve differences between Base/post-trained models. |
| 2026-11-01 | Qwen3.8-27B retired by owner | Too slow; previous Qwen standing inference allocation withdrawn. |
| 2026-11-02 | Owner redefines active teacher shortlist | Nemotron 3.5, Groot-19B, Qwen3.6-35B-A3B, Ling-3.0-tiny. No LFM2.5 size qualifies native no-thinking mode. Older LFM2-24B remains investigated alternate. |
| 2026-11-02 | Single-GPU full VRAM residency made mandatory | No CPU/multi-GPU offload. Reserve can be flexible subject to actual positive stability and existing supervisor safeguards. |
| 2026-11-02 | Authoritative registry established | Preserve all historical experiments as referenced evidence, distinguish active research from GPU clearance and keep statuses/version in Paperclip and Git. |

**Live snapshot, 2026-11-02 10:29 AM PST (18:29:11 UTC):** GPU0 RTX4090 DeepSeek **22,550 MiB / 99% utilization**, despite its stale canonical lease row showing `free`; protect the actual process. GPU1 RTX4090 **50 MiB / 0%**, GPU2 RTX3090 **0 MiB / 0%**. Canonical lease rows for GPU1/GPU2 showed `free`. These are read-only facts about one instant, **not a future reservation or valid admission**. Reread the real GPU process/lease state immediately before any model run.
