# Executed four-model native merge-closure optimization, version 1

**Executed November 2, 2026.** Original preregistration/code commit `b2abcc51`; source-rank dependency correctness fix **before diagnostics** `a2c8ade1`; original full aggregate SHA256 **`86e7d7dc2bc06514eaec3ec31ed0628ac5acaa69d3ccf9cc5f581eb42feb1a5c`**. Independent original-output verifier returned **`FOUR_DISTINCT_TEACHER_STUDENTS_INDEPENDENT_OK`**. **All four candidates are untrained student tokenizers, not model checkpoints.** Private source research only, no GPU, teacher logits, student weights, rights promotion or paid services.

## Four truly distinct student tokenizers produced

Same original 16,384-ID target budget, EOS0/PAD1, exactly 256 ByteLevel single-byte bases and 16,126 **learned raw-ASCII-only** dependency-closed, *source-order-reachable* merges. Original teacher models/normalizers, weights and output-head IDs were untouched. The **optimized students** have no lossy NFC normalizer, source-name-specific optimization and are byte-lossless on synthetic Unicode/ASCII probes. The Qwen3.6 and Groot **teacher** BPE inputs are byte-identical; their per-model optimization priors are different and the resulting **student vocabularies have different SHA values**.

| Active teacher target | Private new untrained 16K tokenizer file | SHA256 | Source design objective |
| --- | --- | --- | --- |
| Nemotron 3.5 Lightning | `Nemotron35_ASCII16K_TEACHER_OPTIMIZED_UNTRAINED.tokenizer.json` | `b2a2ee2f3fabfdd2c829d0e081f2b4a7e8d8fa7f570fbe443dbd7ae8f23168bd` | Balanced native emitted-token demand |
| Groot-19B | `Groot19_ASCII16K_TEACHER_OPTIMIZED_UNTRAINED.tokenizer.json` | `8c24ad57ada7266a791820ce331179fc3d0a878c3099e053bd8f7de3bb454562` | Higher FineMath/Cosmopedia prior (not model-quality proven) |
| Qwen3.6-35B | `Qwen36_ASCII16K_TEACHER_OPTIMIZED_UNTRAINED.tokenizer.json` | `52f9e8fdf685489f45361764e0852de03b42f384f8e189e0b0274a62fa4abb86` | Broader FineWeb/DCLM prior (not model-quality proven) |
| Ling Tiny | `LingTiny_ASCII16K_TEACHER_OPTIMIZED_UNTRAINED.tokenizer.json` | `00ae7fd36781616d4b4bfb5da7aebbc49bba8d2293ab7a62` | Compact general-domain prior |

**Method and leak guard:** Original design-only 22,830 excerpts split into **20,499 merge-demand estimation** and **2,331 group-blocked internal tuning** examples via deterministic source-group hash. Three frozen original source-merge strategies `rank_asc`, `frequency_closure`, `length_closure` were evaluated **only on design-tuning**. All four picked `frequency_closure` by the preregistered `C_s + 0.25 × (compression_ratio - 1)` objective. The separate web-domain (1,670), Wikipedia-family (2,500) and 713 legacy excerpts were inspected **only after all four selections were frozen**. The original Nemotron teacher tokenized one design excerpt as a source special; that excerpt was excluded from native-piece frequency estimation with an explicit count. The source panel's rights remain `private_research_only_release_unreviewed`, and semantic disjointness is not a sealed lockbox.

## Genuine independent diagnostic results

Unlike the owner's **current requirement**, the old Ultra was treated **only as historical benchmark denominator** in this experiment, not a candidate selected or recommended for deployment. Positive C_s delta means more optimized-student boundary positions align with original teacher native token ends; compression ratio compares bytes/student-token to historical Ultra. These are structural research metrics, not teacher posterior distributions, student quality or actual N64 throughput.

| New student target | Web C_s delta vs historical Ultra | Wikipedia C_s delta | Web compression ratio | Wikipedia compression ratio |
| --- | ---: | ---: | ---: | ---: |
| **Nemotron35** | **−5.546 pp** | **−7.572 pp** | 0.9431 | 0.9206 |
| **Groot19** | **−0.004 pp** | **−1.015 pp** | 0.9778 | 0.9672 |
| **Qwen36** | **+0.866 pp** | **−0.045 pp** | 0.9874 | 0.9780 |
| **LingTiny** | **+0.391 pp** | **−0.715 pp** | 0.9709 | 0.9567 |

**Interpretation:** This is a real **teacher-specific optimization experiment** with distinct selected vocabularies. It is **not yet evidence that any new student outperforms** an equally trained Ultra. Nemotron's initial full teacher-merge reallocation loses badly and must be redesigned using a warmer, corpus/target-boundary-aware initializer; do NOT mark it as optimized to completion. Qwen3.6 improves web-domain boundary alignment on this evaluation but loses a little on Wikipedia and compresses worse. Groot nearly preserves web alignment but loses Wikipedia. Ling gains on web, loses on Wikipedia. No source-role or acceptance gate was relaxed to disguise these outcomes.

The source-rank bug is important: the original Nemotron/BPE merge list contains merge dependencies which aren't available at earlier ranks even when the *set* includes them. The first attempt failed the strict construction check **before candidate output or looking at diagnostics**. A preregistered source-order topology fix was committed and the run re-executed. Source merge *subsequence* is not a strict original teacher prefix, so never claim the ICLR 2026 ordered-prefix exact likelihood shortcut.

## Reproduce and next model-specific improvement

Code: `execute.py`, `merge_optimizer.py`, `verify_results.py`, `PLAN.md`. Original output is create-only under

`/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/model_specific_merge_optimization_v1_run01/`

Never copy full candidate JSON or raw private source text into Git/Paperclip; report only aggregate and these SHA pins. All four candidates are strictly **untrained**. New students require new embedding/output-head initialization and legal source-family-clean CE/KD training before deployment. Retain all originals until at least Nov30.

**Next optimizer experiment, not a post-hoc promotion:** use teacher **emitted-token boundary-constrained corpus BPE training** (rather than teacher-merge pruning), or fine-grained **leaf/reachable vocab reallocation** from a strong ASCII-compatible seed. Preregister the method and design-only tuning BEFORE reusing source diagnostics, and label reused diagnostics **exploratory** because v1 already exposed them. Compare both methods on genuinely new source families later. For Qwen/Groot keep **distinct model-domain objectives**, but do not pretend the original teacher distributions differ before collecting actual model logits. Build matching native full-output maps for four new vocabularies, then measure exact/general-case continuation with valid teacher posterior distributions under no-offload single-GPU admission.

**Current Owner directive remains:** one *deeply optimized student tokenizer per active teacher*, no frozen-only answer. A negative optimization comparison is a **follow-up task**, not permission to change back to frozen Ultra as default.
