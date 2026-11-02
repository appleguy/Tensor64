# Four individually optimized ASCII16K students: canonical execution result

**November 2, 2026, Tensor64 / SCO-396. CURRENT OWNER OVERRIDE:** four separately optimized ASCII16K student tokenizers are mandatory, one per active teacher. Frozen Ultra is a historical comparator/optional *input embedding donor* only, never a selected student. These four **research tokenizers are NOT trained student language models**. Original teacher model weights/IDs unchanged. All source text is private-research-only (`private_research_only_release_unreviewed`), not authorized for student model training.

## Four selected new student tokenizers

All four have exactly **16,384 IDs: EOS0, PAD1, 256 ByteLevel base bytes, 16,126 learned raw-ASCII-only merged tokens**, exact byte/Unicode round trips, valid merge closure, no added source controls and a new tokenizer SHA distinct from frozen Ultra and from every other selected candidate.

| Active teacher | Chosen approach, on original group-blocked DESIGN tune | New tokenizer SHA256 | Internal design score |
| --- | --- | --- | ---: |
| **Nemotron3.5 Lightning** | **Native teacher-piece-trained BPE**, version 2 | `e9557e6aec7aa11b2d845a3a89d03ddc3663318e7cba1426d2120a13289a503f` | 0.913059 |
| **Groot-19B** | **Teacher-emission-weighted dependency-closed native merge selection**, version 1 | `8c24ad57ada7266a791820ce331179fc3d0a878c3099e053bd8f7de3bb454562` | 0.906605 |
| **Qwen3.6-35B** | **Separate broad-web-prior teacher-weighted native merge selection**, version 1 | `52f9e8fdf685489f45361764e0852de03b42f384f8e189e0b0274a62fa4abb86` | 0.910169 |
| **Ling-3.0-tiny** | **Separate compact-general-prior teacher-weighted native merge selection**, version 1 | `00ae7fd36781616d4b4bfb5da7aeb1f859e9538e8eaebbc49bba8d2293ab7a62` | 0.902113 |

Groot and Qwen share the ORIGINAL teacher tokenizer BPE, but their student domain priors, selected vocabularies and SHA files are different. Source `select.py` was frozen before the final method comparison (commit `32819b34`); source result digest **`0519ae42d44dee7bbd27ce1b9058bac01428ad93d1896a1c9887e8290fccdf59`**. The separately written `verify.py` returned **`FOUR_SELECTED_STUDENTS_INDEPENDENT_OK`**, checking all four file hashes, 16K ID invariants, byte round trips and design-score selection. Private original files are create-only under `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/selected_per_teacher_students_v1_run01/` as `<Model>_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json`. Never copy those full tokenizer JSONs into Git/Paperclip.

Two research methods, identical original **20,499 DESIGN TRAIN / 2,331 source-group-blocked DESIGN TUNE** and identical objective `teacher C_s + 0.25 × (bytes/student vs historic Ultra - 1)`, selected per model strictly by the DESIGN tune. V1: frequency/dependency-closed original teacher merge graph. V2: fresh BPE learns **inside** native teacher-emitted token-piece boundaries. Both are source-only CPU experiments and data roles were checked. The v2 method was conceived after seeing v1 diagnostic results, so **whole final portfolio is EXPLORATORY**, not independent preregistered confirmation, and previously used web-domain/Wikipedia panels are **NOT a fresh lockbox**.

## Actual exploratory boundary/compression results

Measured on 1,670 web-domain and 2,500 Wikipedia-family research excerpts, without using them for the final design-score selection. `C_s` is fraction of student token-end raw byte boundaries also present at native teacher ends. Compression ratio is bytes per selected-student token / bytes per historic Ultra token. These are **not student quality, teacher probability mass, exact likelihood or N64 speed**.

| Selected target | Web C_s change vs historical Ultra | Wikipedia C_s change | Web compression ratio | Wikipedia compression ratio |
| --- | ---: | ---: | ---: | ---: |
| **Nemotron (v2)** | −1.250 pp | −2.468 pp | 0.9954 | 0.9822 |
| **Groot (v1)** | −0.004 pp | −1.015 pp | 0.9778 | 0.9672 |
| **Qwen3.6 (v1)** | +0.866 pp | −0.045 pp | 0.9874 | 0.9780 |
| **Ling (v1)** | +0.391 pp | −0.715 pp | 0.9709 | 0.9567 |

**Next optimizer need:** Nemotron v2 dramatically rescued its initial v1 −5.55/−7.57 pp regression, but still loses on these historical diagnostics. Build a new source-qualified semantic/publisher-disjoint evaluation, not endless retuning on already-seen panels. Treat four files as *valid optimized prototype IDs*, not model deployment winners.

## Four different teacher-native full-head adapters (done)

Per-model code `build_adapters.py` and `NATIVE_ADAPTER_PLAN.md` precommitted as `b4c9cbf9`. Each original teacher ordinary native output is routed to the **longest ByteLevel ordinary byte prefix in that model's own new optimized student tokenizer**. Original native source added/special/unknown output IDs remain at explicit residual target ID 16384. Source native end-of-answer semantics NOT auto-assigned to student EOS0; student PAD1 receives zero. **Static mapping is one-hop, not the exact posterior for an arbitrary canonical student BPE token.** All source models/weights remain untouched.

| Teacher → selected new student | Full native output IDs | Native special/orphan IDs at residual | New student ordinary IDs without any first-hop incoming source token |
| --- | ---: | ---: | ---: |
| Nemotron | 131,072 | 1,000 | **313** |
| Groot | 248,320 | 276 | **0** |
| Qwen3.6 | 248,320 | 276 | **0** |
| Ling | 157,184 | 293 | **0** |

Aggregate SHA **`b182e7a077b495cbf8286672ca4dcebb79a6457ac6ab5775a2beac8be24b7f09`**, private original maps under `.../distillation_tokenizer_20261022/selected_teacher_native_adapters_v1_run01/`. `verify_adapters.py` independently rechecked **ALL 784,896 source-head output IDs** with a different byte-string oracle plus synthetic normalized whole-head/PAD/EOS tests; returned `FOUR_OPTIMIZED_STUDENTS_NATIVE_ADAPTERS_INDEPENDENT_OK`. These are source *ID counts*, not observed model probability masses. Need a true fully resident teacher-model scorer and general-case multi-token path likelihood before KD.

## Optional new-input-embedding initialization (done, NOT a frozen student)

Versioned `init_blueprint.py` can use an original Ultra **input embedding row solely as a donor** where the *new selected student's token bytes* match exactly; otherwise composes the byte sequence from original Ultra source tokens. This is a potential weight **initialization** recipe, not evidence of trained new embeddings or a substitute for new output-head training. 256 base symbols per model are exact donors, and old output logits **cannot** be averaged to obtain correct new-token logits.

| New student | Ordinary input rows with exact old-byte donor | Verified decomposable input rows | All 256 ByteLevel bases |
| --- | ---: | ---: | --- |
| Nemotron | 11,888 | 4,494 | Exact |
| Groot | 11,790 | 4,592 | Exact |
| Qwen3.6 | 12,517 | 3,865 | Exact |
| Ling | 12,213 | 4,169 | Exact |

Private original `.../distillation_tokenizer_20261022/selected_teacher_student_embed_init_v1_run01/`. Aggregate SHA **`9e54dba49e47485988886c5a2f7c6a6dbb27d3158890db40577826644a40c703`**. A separately written all-ID byte-reconstruction `verify_init_blueprint.py` returned **`FOUR_OPTIONAL_STUDENT_INIT_BLUEPRINTS_INDEPENDENT_OK`** for each of 4×16,384 rows. **No existing/new embedding tensors were read or modified; new output heads untrained.**

## Instructions for the NEXT agent: never lose the owner's requirement

1. **Read the current canonical policy FIRST**: `teacher_registry_v1/{TEACHER_MODEL_REGISTRY.md,TEACHER_MODELS.json,ACTIVE_TOKENIZER_ADAPTER_RUNBOOK.md}` and validate with `validate_registry.py`. The native Paperclip SCO-396 description and Goal `f40a7b19-c5de-42db-b44f-091e60b48e08` were updated with an owner-override at TOP; old Nov1 `TOKENIZER_DISTILLATION_HANDOFF_20261101.md` now also has a superseding banner, original ASCII details remain historical reference. **No frozen-Ultra-only deliverable; four distinct selected model-specific vocabularies.**
2. **Do not confuse research artifacts with trained student heads.** Selected BPE student vocab SHA must be paired only with its own teacher's private native-head first-hop map and optional input embedding recipe, not the historical Ultra output head or another teacher's 131K/248K/157K map. EOS/PAD and model-original normalizers must remain source-accurate.
3. **Acquire legitimate student-model TRAIN data and clean source-family/semantic/lockbox roles** before training any new embedding/head. Research-only 27K and C1 scoring-only inputs are NOT student training. The existing J4 CE-vs-KD prereg two-seed test failed; don't claim transfer quality from geometry.
4. **For actual teacher inference** require one physically and fully VRAM-resident GPU (all layers/experts/head/KV), **no CPU or dual-GPU offload**, exact native source checkpoint, admitted Paperclip CAS/driver/WHEA/PAUSE/SC64/thermal and positive measured reserve. Original standing inference authorization GLM5.3 and DeepSeek V4.1 only; task-specific other teachers need separate supported admission, no paid inference. Qwen3.8 retired; LFM2.5 sizes parked.
5. **For advanced transfer** collect full native teacher softmax including all specials/orphan classes, explicitly qualify answer stop semantics and no-thinking. Test first-hop BPM, 257-event byte/EOT, exact-general-case continuation recursion, then GOLD/SeDi/E-SCOT controls; evaluate equal-budget student CE/BPB, coherence/EOS/repetition and physical N64 committed tokens/sec. A fresh independent source-qualified holdout is mandatory; prior web/Wikipedia research results were reused/exploratory.
6. **Keep source/rollbacks**: all private original models, source excerpts, tokenizer candidates, per-ID first-hop maps and initializer recipes preserved at least to November 30, 2026. Git/Paperclip may contain **only source scripts, design plans, verified aggregate metrics and hashes**, never private text/row IDs, per-ID mapping arrays, full selected tokenizer files or credentials. Stay in existing SCO-396 / SCO-413 / SCO-414 ownership; no new Mission/lead or quota retry loop.

Original scripts and checks `PLAN.md`, `select.py`, `verify.py`, `NATIVE_ADAPTER_PLAN.md`, `build_adapters.py`, `verify_adapters.py`, `INIT_BLUEPRINT_PLAN.md`, `init_blueprint.py`, `verify_init_blueprint.py`. Scientific source methods in `model_specific_merge_optimization_v1/` and `model_specific_piece_bpe_v2/`. All original output hashes and independent checks listed above were **executed, CPU-only**.
