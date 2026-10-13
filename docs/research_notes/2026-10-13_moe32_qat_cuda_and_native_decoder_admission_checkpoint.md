# Ultra: executable MoE32/QAT canaries and grouped native decoder boundary

**2026-10-13.** Native WRX80 CUDA only for training. All new examples must exclude authored Ultra persona and programming-oriented data. Preserve inference, existing checkpoints, N64 and tape. 256 resident hot KV; target 1.0–1.5 **physical** tok/s, stretch 2.0.

## Real execution status

Checked both hosts. WRX80 RTX 4090: **20,644 MiB used / 3,499 MiB free / 0% utilization**, no active Tensor64 model trainer, llama-swap PID9716 still running. CUDA admission requires at least **16,384 MiB free**, E: >=40GiB, T: >=13GiB and no competing trainer. The conservative (1.107B positions) and refined (1.220B positions) English/facts corpora again passed full binary and manifest SHA verification. **No new CUDA training ran.** Independent data agent has identified nine compiled documents containing locked English/facts prompt substrings and built a pinned virtual whole-document exclusion in dense curriculum v3, and separately prepared SFT v5. The MoE runner now adopts the same pinned nine-document filtered sampler, not an invalid zero-hit assumption. That independent work remains untouched.

## Actual sparse MoE training telemetry implemented

`experiments/t64_quality/moe_router_observer_v1.py` records **actual route IDs from T64CSHybrid training forwards** without changing frozen model source, optimizer or checkpoint. Temporary `_route` observer automatically restores the original implementation. Per-router numerical logs: expert selection counts, capacity, overflow/drops, selected entropy, load CV, balance and z-loss, and an adjacent-context expert-reuse **proxy, not physical PI cache hit**. It independently reconciles calculated drops with the model's `last_stats["expert_drop_frac"]` and correct recurrent-route multiplicity, including asymmetric 18-step [4,5] depth. Tests demonstrate identical logits and auxiliary loss values with observation on/off (no gradient-parity claim), drop parity, and fail-closed geometry/cleanup.

The earlier **synthetic** E32 Top2 capacity1.5 probe, never a trained-router result, had 0%, ~8.7% and ~42.8% dropped assignments for balanced/moderately skewed/severely skewed logits. A real MoE pilot must log the corresponding quantities, not assume loads balance.

## Four controlled native CUDA MoE32 canary arms prepared, not launched

Implementation:
- `experiments/t64_quality/matched_english_facts_moe32_qat_cuda_v1.json`
- `experiments/t64_quality/train_moe32_english_facts_qat_cuda_v1.py`
- `experiments/t64_quality/test_train_moe32_english_facts_qat_cuda_v1.py`

All arms have **same SHA-pinned refined source with the same nine excluded whole documents**, frozen 8K BPE, general/reasoning mixture 92%/8%, seed1996, batch4 ×seq256 ×accum8 =8192 context tokens per optimizer step; 2 groups ×2 physical ×3 passes, 12 effective steps, 2 KV heads shared across passes, per-physical-layer Top2 expert routing, no Engram or persona.

| Arm | Exact trainable parameters | Start of INT4 QAT in 48-step canary | In future 2k-step study |
|---|---:|---:|---:|
| `moe32_e128_q25` | 34,417,152 | step 36 | step 1500 |
| `moe32_e128_q50` | 34,417,152 | step 24 | step 1000 |
| `moe32_e256_q25` | 59,582,976 | step 36 | step 1500 |
| `moe32_e256_q50` | 59,582,976 | step 24 | step 1000 |

Same expert-size pair differs **only in QAT onset**. Every 8 steps the runner captures **actual training-mode router decisions** into the run journal. Optimizer and document-excluding sampler are matched; source receipt, source code, tokenizer, output/optimizer/architecture contract and create-only checkpoint SHA guard are retained from the original dense matched runner. No stage beyond `canary48` is enabled automatically.

Additional **fail-closed launch blockers**: (1) successful review of both dense conservative/refined canaries on *all 48 frozen 128-token outputs*, not merely loss, and (2) a SHA-pinned independent four-family train+val exact BPE-subsequence audit of the **refined** corpus against all 48 frozen prompts, proving that **exactly nine entire affected documents are excluded from both training and validation sampler views**. This shares the new dense v3 *virtual complete-document exclusion* mechanism without copying or changing the original binaries. Unrecognized/incomplete audit, changed source SHA, missing excluded document, or any unfiltered sampler fails closed. Semantic near-duplicate clearance remains a separate uncertainty. Tests verify missing, wrong-count or mis-scoped exclusions are rejected and no Mac training is possible. The dense training code/recipe are untouched.

### Native Windows filtered source admission: verified

After the independent data lane introduced the SHA-pinned nine-document virtual exclusion, the MoE source was exercised on native WRX80 **CPU** without training: 5 train/general, 3 train/reasoning, 1 validation/reasoning entire documents banned before any sample could be drawn. The immutable source remained untouched. This removed 11,036+6,604=**17,640** eligible train starts and 1,455 heldout starts. Actual deterministic 8×128 masked batches succeeded with 1,008 supervised training and 876 validation targets. Source, external 48-question compiled audit, tokenizer and exact document indices were pinned. Numeric receipt: `docs/research_notes/2026-10-13_moe32_refined_filtered_source_real_Windows_smoke_v1.json`. This is not proof of semantic near-duplicate freedom or an actual CUDA canary.

## Real N64 evidence and missing full Ultra integration

Added read-only source/arch gate `experiments/t64_quality/audit_grouped_full_decoder_integration_gate_v1.py`, numerical report `docs/research_notes/2026-10-13_grouped_256KV_actual_decoder_admission_v1.json`, and its tests.

- Old `benchmarks/n64/t64_q1_decoder.c` is a **genuine** decoder but runs **10 layers, context 80, max generation 64**, with a separate `T64Q1PAK` layout. It cannot establish Ultra grouped 256KV generated tok/s.
- New `grouped_stream_probe.c` streams 2 distinct **synthetic** 4.23MB groups under 3 resident recurrence passes, with real production RSP INT4 GEMV and explicit `rspq_flush()`, but **does not run complete attention/FFN/output-head model decoding**.
- Reverified original N64 ROM/SRAM/CRC: **~11.98 MB/s** PI. 14MB/s remains unproven. Production INT4 + full-group PI median time / serial: **0.999973 unflushed, 0.893885 flushed**. Validates dispatch overlap but **not** real generated tok/s.
- Archived partial 256-KV+prefetch+INT4 heap peak 7,780,752 bytes with **326,088 bytes minimum remaining**. Complete model live stack/activation/KV/attention/output-head high-water remains unverified. This is tight and needs exact physical measurement.

Gate is **NOT_ADMITTED_FOR_NATIVE_GROUPED_TOKEN_RATE_CLAIMS**. To clear: trained SHA-bound G3/cart INT4 packed weights, genuinely integrated grouped attention/SwiGLU/256KV/vocabulary projection, 128/256KiB tiled prefetch with `rspq_flush`, a physical full model warmup and generated token trace, all-live 8MiB peak, exact SRAM DONE/CRC/ROM identity, CP0 per-token timings and exclusive SC64 lock. No new ROM was deployed in this lane while unrelated N64 architecture agents were active.

## Next execution order

Finish external token-level leakage scans, regenerate source if hits are found. When CUDA meets admission **without stopping inference**, run paired dense 48-step canaries first, SHA-check latest/final, independently evaluate 48×128-token answers before deciding training extensions. Only after explicit source/quality promotion run the four MoE32 × QAT canaries. Compare 25% versus 50% QAT by fixed heldout batches, actual generated answers, router overflow and quantized model numerical parity, not stored parameters alone. Integrate the full physical N64 grouped decoder separately under exclusive hardware ownership before claiming actual 1.0–1.5 tok/s.
