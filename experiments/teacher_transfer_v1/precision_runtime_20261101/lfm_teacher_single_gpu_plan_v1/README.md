# Tensor64 instruction teacher: independent single-GPU VRAM plan

**Owner decision 2026-11-01 ~14:40 PST. This plan supersedes the earlier proposal to split Nemotron/24B across GPU1+GPU2.**

## Non-negotiable GPU topology

- **Never tensor-parallelize, layer-split, or span a single model across GPU1 and GPU2.** GPU1 RTX4090 (UUID `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9`) and GPU2 RTX3090 (UUID `GPU-67dee5f9-d668-a5de-60c4-44fc348051f3`) must remain available for **independent, parallel operations**.
- Preserve GPU0 DeepSeek (physical occupancy is authoritative even if the old canonical row says free), Mac Pro GLM, other live agents, existing leases, SC64 and driver/safety policies.
- No new model inference without a **single physical GPU exclusive lease**, exact native GPU UUID, live VRAM/process/thermal/power check, 24-hour relevant WHEA/nvlddmkm/Display admission, PAUSE and training queues, RAM/disk floor, supervisor-issued receipt and verified in-process binding. Never infer permission from idle VRAM or a row reading free.
- **Nemotron 3.5 Lightning Q8_0 35,004,643,392-byte staged checkpoint is NOT launchable on either 24 GB GPU.** It is retained as an immutable reference asset on WRX, not an active candidate for dual-GPU inference. The older two-GPU preflight proposal is historical and revoked. Do not automatically select a below-Q8 Nemotron substitute.

## Primary model: keep LFM2.5-8B-A1B

The official post-trained 8B remains our working **native-tokenizer prediction teacher**. It has ~8.3B total/~1.5B active parameters and fits one free GPU:

- **BF16:** original reference scored 660 real C1 native logit rows. ~16.2 GiB observed peak on GPU2; a separate Unsloth BF16 GGUF file is staged at 16,947,260,768 bytes but its native GGUF scoring path has not been independently qualified. Use the actually tested HF BF16 path as reference.
- **Q8_0:** 9,099 MiB observed GPU1 peak; 2,149.5 forward input tokens/s in the pinned single-pair trial, exact 660x128K logprobs verified byte-for-byte on repeat.
- **Unsloth Q8_K_XL:** 9,413 MiB observed peak; mean KL to BF16 0.013666 versus Q8_0 0.013970 (~2.17% reduction), but ~14% lower forward token throughput in one matched same-GPU pair. Keep as fidelity challenger, not automatic bulk default.
- Real C1 source is **teacher scoring only**, not production student training. Global source-family/semantic/all-turn disjointness, 24 native alignment mismatches, 49 unreachable Ultra IDs, terminal semantics, full lineage and genuine nonzero KD dose still matter more than extra teacher size.
- **Reasoning caveat:** Liquid AI calls LFM2.5-8B-A1B *reasoning-only*. Its official checkpoint does not advertise a supported true no-thinking mode. A third-party chat-template prefix that closes thinking is an *unvalidated behavioral intervention*, not an official mode; don't change canonical teacher scoring serialization without new source-pinned matched tests. Prior BF16 native generation reached EOT in only 2/8 prompts at 256-token cap. Good prediction teacher does not automatically imply concise answer writer.

## Optional 24B work: single GPU only, not active training or a new nominated teacher

Source: official LiquidAI/LFM2.5-24B-A2B-GGUF revision `0912d33141f77e10705345a6732bfd83f0252fdc`, verified live file metadata in `official_liquidai_quant_metadata.json` SHA256 `4617b019cdc9691f51afe7e52f99dc79617ba2bc26aaf03f0505951ad01747d3`. File size is **not** measured GPU allocation. Physical GPU1 free baseline was 24,078 MiB; GPU2 free was 24,326 MiB. Sizes below are from the official source, not guessed quant footprints.

| LFM2.5-24B-A2B published precision | File, decimal GB | Optimistic GPU1 VRAM after file, GiB | Plan |
| --- | ---: | ---: | --- |
| Q8_0 | 25.494 | -0.23 | **Reject** single-GPU fit |
| Q6_K | 19.689 | 5.18 | **Reject** under 6 GiB reserve |
| **Q5_K_M** | **17.030** | **7.65** | First quality-oriented *candidate*, runtime fit unproven |
| Q4_K_M | 14.526 | 9.99 | More headroom, measure quant fidelity if needed |
| QAD-Q4_0 | 13.578 | 10.87 | Interesting *quantization-aware-distilled* alternative; fidelity unproven |

**Runtime admission target:** after *all* weights, KV/convolution state, graph/workspaces, output projection, batch/fragmentation and any teacher-adaptation buffers are allocated, keep **at least 6 GiB actually free per GPU, 8 GiB preferred**. If the model cannot retain that reserve, fail closed. A Q5 weight-only estimated remainder of 7.65 GiB leaves only ~1.65 GiB for all runtime allocations before violating the 6 GiB reserve. It may fail actual loading; QAD/Q4 offers more room. This headroom is *not* enough to promise trainable 24B LoRA/QLoRA adaptation. Adaptation memory must be qualified separately and may be moved to other training lanes without making GPUs interdependent.

Short-context native teacher tests first, no 128K-memory promise. Start with audited 26-context prompt geometry and bounded batch; measure **actual loaded peak**, native final-answer EOT, reasoning token overhead, full-logit fidelity, accepted targets/second, and answer quality before expanding scope. No private student training or paid cloud inference. The optional **below-Q8 quant** for the 24B size experiment is not a general repeal of the Q8+ policy for the existing 8B and Nemotron teachers.

## Which candidate can avoid reasoning?

- **LFM2.5-8B-A1B**: reasoning-only per Liquid AI; third-party no-think prefix is not an official or proven off mode.
- **LFM2.5-24B-A2B**: reasoning-only; Liquid AI says forcing a close-thinking token is possible, but **not recommended for performance/quality**. The base model could be fine-tuned for direct response, which is not our current task.
- **LFM2-24B-A2B** (older, distinct checkpoint): explicitly post-trained as ordinary non-reasoning instruct. Official Q5_K_M GGUF ~16.919 GB, optimistic ~7.76 GiB available on GPU1 before runtime buffers. It may be less knowledgeable than 2.5; compare as a separate style/control if needed, not as a drop-in 2.5 tokenizer.
- **NVIDIA Nemotron 3.5 Lightning**: official `enable_thinking=False` supports direct answers. But its published 35GB Q8_0 does not fit one GPU; do not load or split it under current owner policy.
- **LFM2-8B-A1B** (older) is ordinary instruct/non-reasoning, but explicitly deprecated and lower quality. Do not replace the current 2.5 teacher without a quality reason.

## Decision gates and order

1. **Now:** finish 8B BF16/Q8 native teacher data correctness, source disjointness, full lineage and matched CE-versus-KD with actual nonzero qualified dose; obtain student benefit and concise visible behavior rather than bulk speculative teacher shards.
2. **Only if 8B falls short:** source-qualified, single-GPU **24B Q5_K_M** fit probe; if actual free headroom is insufficient, consider **QAD-Q4_0** as a separate experimental quant with measured fidelity. Do not claim equal quality based on weights or size.
3. **If reasoning-free behavior is essential:** compare older true-instruct 24B Q5 against forced-prefix 2.5 in a small matched *final-answer* panel and verify stop/EOT, factuality, cost per accepted target. Prefer official direct-answer semantics rather than a synthetic no-think assumption.
4. **Only after proven gain:** expand to approved source-disjoint student training and preserve per-GPU parallelism. Maintain the 2026-11-30 deadline and physical N64 >=1 committed tok/s priority.

## Evidence and retention

Official Liquid AI sources:
- https://www.liquid.ai/blog/lfm2-5-8b-a1b
- https://www.liquid.ai/blog/lfm2-5-24b-a2b
- https://www.liquid.ai/blog/lfm2-24b-a2b
- https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/tree/main
- https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/tree/main
- https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/discussions/2
- https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16

Current training issue: https://Scotts-Mac-Pro.local/SCO/issues/SCO-301

The small metadata receipt is reproducible from the publisher; **no 24B weights were downloaded or run**, no GPU lease was acquired by this planning work, and all original candidate/benchmark evidence is retained. Preserve this metadata and the model-comparison receipts through at least November 30, 2026.
