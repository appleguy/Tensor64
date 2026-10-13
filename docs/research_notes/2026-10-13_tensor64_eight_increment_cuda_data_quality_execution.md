# Tensor64 / Ultra: eight increments executed, factual-quality-first

**Date:** October 13, 2026. **Canonical:** main, `/Volumes/NVM/AI Coding Projects/Tensor64` (Mac Pro). **Training:** native WRX80 CUDA only. **Owner policy:** zero *new* authored Ultra persona; exclude programming-language training; retain persona bible and locked evaluations for later; preserve inference, checkpoints, N64 and tape.

The owner requested eight increments and execution of all eight, not just a plan. Each increment below records actual work and outcome; the GPU-dependent increment has an explicit blocked outcome, not a claim of completed training.

## I1. Reconcile devices, jobs and production safety: completed

Both Mac Pro and WRX80 reachable. No Tensor64 training process on either. Mac Colibri inference present (6 `coli serve` processes observed). Windows `llama-swap.exe` and monitoring processes preserved. RTX 4090 WDDM allocation **20,644 MiB used, 3,499 MiB free, 0% utilization**. WDDM does not identify the actual allocator; lack of a visible compute PID does not imply permission to kill serving. Disk E: **41.43 GiB free**, T: **16.38 GiB free**. Never weaken the preflight thresholds or stop inference.

## I2. Independently verify both English/factual pretraining datasets: completed

Ran native WRX80 strict SHA preflight for both source manifests, tokenizer and every compiled binary. Both data families passed integrity and source-group guards; both safely **not admitted** solely because CUDA free memory was 3,499 MiB versus the **16,384 MiB** threshold.

| Arm | Pinned training-token positions | Verified source binary bytes | Frozen manifest SHA prefix |
|---|---:|---:|---|
| conservative | 1,107,445,087 | 3,583,464,551 | `3eba0e040a7d...` |
| refined | 1,220,229,201 | 3,935,635,677 | `8057f157bff7...` |

Pretraining is not proof of 1.22B *distinct* content tokens; source-group split is verified, semantic near duplicates are not. Both are English/facts with programming documents quarantined by heuristic rules, no authored persona.

## I3. Independently audit SFT v4 tokens, labels and splits: completed

Read-only, SHA-verified all six dialogue token/mask/doc-span files, frozen 8K tokenizer, source manifest, every document span, EOS, label-mask counts and exact document-hash disjointness. Private executable `T:\z-scratch\t64q1\runs\audit_v4_english_sft_labels_20261013_v1.py`, output `audit_v4_english_sft_labels_20261013_v1.json`. Committed **numeric-only** receipt `docs/research_notes/2026-10-13_clean_sft_v4_document_mask_independent_audit_v1.json`.

- Train **252,888 documents, 270,420,253 tokens, 236,750,963 assistant-supervised targets** (87.5493% positions)
- Val **7,797 documents, 8,398,370 tokens, 7,368,681 assistant-supervised targets** (87.7394% positions)
- Zero SHA-exact train/val document overlap; ranges contiguous; EOS and target masks valid.
- Known exact frozen question `EF128-045` was explicitly decontaminated in v4 (2 whole documents removed by preceding data lane); 48-question fixture is locked.
- Does NOT certify semantic/paraphrase duplicates, content licensing for release, or all sensitive data absent.

## I4. Strengthen document-masked sampler tests: completed

Added `test_clean_english_sampler_boundaries_v1.py` with synthetic bilingual-document-style source layouts (token-ID-only, no training source) and tests for: no cross-document continuation, user-side label exclusion, assistant/EOS supervision, reproducible seeded batches, corrupted document/mask fail closed, and exact zero gradient on `-100` labels. Ran alongside original corpus-builder tests: **7 tests passed**, no model training or source modification.

## I5. Quantify broad expert/recurrent/dense N64-aware Pareto: completed

Added `audit_english_facts_capacity_PI_pareto_v1.py` and `test_english_facts_capacity_PI_pareto_v1.py`. Instantiated **13 untrained CPU model architectures** to get exact PyTorch parameter counts; computed PI traffic and partial RDRAM/KV/cartridge budgets from `footprint_report`. Output `docs/research_notes/2026-10-13_english_facts_capacity_PI_pareto_v1.json`.

| Candidate | Trained params | Predicted PI MB / token | PI-only max tok/s at measured 11.98089 MB/s | Shortlist |
|---|---:|---:|---:|---|
| G8 dense, 12 effective | 17.84M | 8.98 | 1.334 | historical reference |
| G11 dense, 12 effective | 24.65M | 12.42 | 0.965 | training-quality reference, too much traffic for target |
| Asymmetric 18 steps, FFN1408 | 15.48M | 7.79 | 1.537 | quality versus compute cost |
| MoE16 Top2 E256 | 34.38M | 6.21 | 1.930 | sparse-capacity lead |
| **MoE32 Top2 E256** | **59.58M** | **6.21** | **1.930** | aggressive high-capacity lead |
| MoE32 Top2 E128 | 34.42M | 5.42 | 2.212 | fine-expert latency/quality challenger |
| Width640 dense FFN2304 | 26.88M | 13.54 | 0.885 | nondeployable teacher candidate |
| Width768 dense FFN2304 | 33.05M | 16.64 | 0.720 | exceeds modeled minimal 8MiB RDRAM |

**None** is physically benchmarked as a complete N64 decoder. PI figures are bandwidth-only upper bounds; random expert fetches, RSP/CPU contention, attention, full runtime memory high-water and physical generated-token throughput need measurement. Maintain 256-token resident hot KV. Larger cartridge-backed expertise is promising, not a settled win.

## I6. Independent same-weights FP32-vs-INT4 QAT on v4 clean heldout: completed

Read-only native Windows **CPU**, exact same 16×128-token assistant-only validation contexts (**2,036 supervised targets**) across G11 historical base and old persona-free v8 assistant SFT. Frozen checkpoints independently SHA-verified. Private script `T:\z-scratch\t64q1\runs\audit_G11_SFT_v4_QAT_gap_cpu_20261013_v1.py`; numeric receipt `docs/research_notes/2026-10-13_G11_vs_SFT_v8_fp_INT4_clean_v4_audit_v1.json`.

| Checkpoint | FP32 master NLL | INT4 QAT NLL | Penalty |
|---|---:|---:|---:|
| G11 historical 80k | 2.995849 | 3.109866 | +0.114017 |
| 2k assistant-only v8 SFT | 2.432654 | 2.505044 | +0.072390 |

Sampling is small and **not proof of statistically robust generalization**. INT4 remains material and QAT recovery should be a paired experiment on the bigger code-free curriculum, e.g. same budget 75/25 versus 50/50 QAT, exact same FP/QAT heldout batch eval and physical RSP numeric checks. Do not attribute differences to real N64 inference until kernels are measured.

## I7. Actual 128-token user-visible model samples: completed

Ran a **fresh, deterministic, create-only, read-only WRX80 CPU** pairwise generation: G11 historical 80k vs persona-free SFT v8 2k on 4 English/facts and 2 instruction/multi-turn prompts, same 1996 seed, temperature 0.7, top-k 40, **up to 128 tokens**. Private raw transcripts `T:\z-scratch\t64q1\runs\G11_base_vs_persona_free_SFT128_english_facts_20261013_v1.json`. Both produce confidently invented answers: Expansion Pak described as a nineteenth-century American security war or social revolution; leap years question drifts into tablet purchasing/town tours; planetary rings question produces nonsensical Sun/mathematical rings; humidity two-step instruction yields nonsensical dishes or invented Python `try-except` snippet. No training on these probes. SFT improved loss without actual reliability and must **not** be promoted. We are still waiting for first trained **clean v4** generation, which cannot exist until GPU admission passes.

## I8. Create-only clean-v4 CUDA launch and integrate rigorously: completed with GPU-blocked execution

Added versioned `experiments/t64_quality/run_clean_english_sft_cuda_v11.py` with immutable source/manifests, full binary SHA, original 8K tokenizer, G11 baseline, locked English eval, source counts, RAM/VRAM/disk and competing-trainer admission, and no persona/code training. Can stage 48 steps then 2,000 steps **only after** all checks pass. Original failed v10 was archived. Detected Git Windows `core.autocrlf=true` CRLF conversion of frozen 48-question JSONL; pinned content normalized exactly to LF digest and verified 48 questions; source content never modified. Launched **v11**; source admission passed, GPU memory correctly denied with 3,499 MiB free (<16,384). **No model training or new checkpoints.** Versioned --run-name supports create-only safe retries in an unoccupied root, but does not bypass safety or schedule work.

Ran full native-Windows strict preflights for both matched English/facts pretraining arms. Owner-authorized generation and inference programs remain untouched. Original v8 and older v5 checkpoints immutable. No new GPU model-training run completed in this 8-increment work.

## Next decisions

1. Prioritize a safe opening of WRX80 CUDA headroom that does **not** stop inference or unrelated workloads; check allocation ownership only, do not assume idle utilization makes memory reclaimable. If no opening, keep training blocked.
2. After native Windows **>=16GiB free** and fresh source+disk+trainer admission, first run matched English/facts conservative/refined 48-step canaries using the other data lane's pinned same-init recipe. Review 48×128 full generations before 2k/20k promotion.
3. Evaluate clean v4 assistant-only SFT from the same frozen G11 base, or preferentially from a stronger English/facts base when proven. Keep data v4, old v8 controls and evals distinct.
4. Train 16/32-expert variants on the high-diversity, code-free English/facts source after dense control and canary admission. Compare Top-2 router expert load, overflow, cache-hit locality, factual QA, 256 KV, PI/RSP overlap and INT4 sensitivity.
5. Do not auto-promote larger parameter counts, Engram size, or 18 effective layers from NLL alone. More useful answers and factual recall are the governing criterion.
