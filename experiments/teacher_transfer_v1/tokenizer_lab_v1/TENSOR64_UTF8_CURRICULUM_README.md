# Tensor64-focused UTF-8 tokenizer curriculum v1: 96 audited diagnostic texts

**2026-11-02, existing SCO-396 and Mission, Lane M.** This is an **assistant-authored source-only tokenizer diagnostic**, NOT a fresh confirmatory lockbox or a source-approved LM-training dataset. Use it to test exact UTF-8 roundtrip and relative sequence-length efficiency across candidate student tokenizers. References are *illustrative answer text*, not independently verified factual labels. No teacher model inference, student model weight training or physical N64 runtime used.

## Existing broader curriculum, and what was missing

The project already has a much broader [convention curriculum authoring workflow](../../convention_curriculum_v1/QUICKSTART.md) with N64, Moon, factual, conversation and instruction sources; that remains the proper route for staged model-answer teaching, independent critique and actual rights/heldout evaluation. Frozen 128 factual and IF constraints examples are separate test roles and must NOT be promoted to TRAIN or casually used as tokenizer tuning data. This new small panel is deliberately narrower and **originally authored** for a common six-teacher tokenizer compatibility baseline.

**Panel:** [96 original prompt/illustrative-response pairs](TENSOR64_UTF8_CURRICULUM_V1.jsonl), authored by the script [build_tensor64_curriculum_v1.py](build_tensor64_curriculum_v1.py), source SHA256 `a50eb914130170bc910bc90f6db9eae6def50449d37c1086bfd7557b08b595d3`. Source manifest: [TENSOR64_UTF8_CURRICULUM_MANIFEST_V1.json](TENSOR64_UTF8_CURRICULUM_MANIFEST_V1.json). **12 x 8 families:** N64 hardware, DMA/memory, RSP kernels, distillation/tokenizers, quant/training, Engram/retrieval, programming/systems, numeric/symbols, Unicode/technical, instruction following, general conversation, longer dialogues. **21 examples contain non-ASCII UTF-8 characters**, across 16,132 total UTF-8 bytes. Samples include `π≈3.14159`, `x² + y²`, `≥1 tok/s`, `50 µs`, `naïve café`, `中文`, `🎮`, source code, 0x800, symbolic conditions, N64 questions and concise answers.

The corpus is not a random split of a rights-cleared training population. **Do not use it to optimize then claim independent confirmation on the same 96 rows.** Its references require manual factual verification before any student model-answer scoring, and it is not suitable by itself for broad CE/KD training or general teacher intelligence ranking.

## Executed six selected / four Mellum alternative tokenization tests

Native WRX80 Windows CPU, Hugging Face Tokenizers 0.22.2, complete create-only private SHA-pinned student JSONs, no teacher GPU/model and no N64 console. Source label/shape and all 96 per-row rendered text SHA-256 pins checked. Input sentences and illustrative responses are compared as raw UTF-8 bytes, not normalized or truncated text.

| Student candidate | Source raw UTF-8 bytes | Encoded student tokens | Bytes per student token | Exact UTF-8 roundtrip |
| --- | ---: | ---: | ---: | --- |
| Nemotron selected | 16,132 | **4,091** | **3.9433** | 96 / 96 |
| Ling selected | 16,132 | 4,168 | 3.8704 | 96 / 96 |
| Qwen3.6 selected | 16,132 | 4,179 | 3.8603 | 96 / 96 |
| Xing4 selected | 16,132 | 4,215 | 3.8273 | 96 / 96 |
| Gemma4 selected | 16,132 | 4,239 | 3.8056 | 96 / 96 |
| Mellum V2 selected | 16,132 | 4,257 | 3.7895 | 96 / 96 |
| Mellum piece max16 | 16,132 | 4,257 | 3.7895 | 96 / 96 |
| Mellum native merge (uncapped) | 16,132 | 4,444 | 3.6301 | 96 / 96 |
| Mellum native merge max16 | 16,132 | 4,444 | 3.6301 | 96 / 96 |
| Mellum native max16 + fast no_regex | 16,132 | 4,444 | 3.6301 | 96 / 96 |

**Independent verification:** `TEN_UTF8_STUDENTS_INDEPENDENT_OK` on WRX, with separate [verify_utf8_curriculum_v1.py](verify_utf8_curriculum_v1.py) reading all source/shas and independently re-encoding/decoding all 96 for each of ten students. Seven additional regression tests cover curriculum integrity and a real BPE-merge-subset counterexample. Ten synthetic runtime manifest tests verify future **zero teacher-to-student translation weights** and reject hidden teacher tokenizer/vocab modules. These tests do not claim that a production N64 bundle exists or has passed physical inspection.

Private original experiment receipt SHA256 `250b5d509b02f1a3121354e68c44bc948c86328793eb0223743be8382e1d6e2b`; line-ending/JSON canonical Git-safe aggregate [TENSOR64_UTF8_CURRICULUM_COMPARISON_V1.json](TENSOR64_UTF8_CURRICULUM_COMPARISON_V1.json) SHA256 `b840376fcacafd64574c794ff1af6417b630fb8945a42e19373ee7b0555033d7`. The entire panel is self-authored ordinary text and intentionally published in the repo; private original teacher tokenizers, model weights and full student JSONs remain PRIVATE.

## Decision implications

- UTF-8 **input support already works** via 256 ByteLevel bases, despite existing learned BPE merges being raw-ASCII only. To add *learned UTF-8 merged tokens*, create **new** teacher-specific candidates with a source-clean English + technical UTF-8 curriculum, explicit Unicode utility/coverage constraints and 16,384 total IDs. Do not mutate the six pinned ASCII-merged originals, and do not tune on these 96 then call them lockbox.
- The native-merge Mellum variants improve teacher boundary alignment/first-hop geometry on prior design and web/wiki panels yet use **4.4% more student tokens** than original V2 on this N64-centered authored panel. That is a useful Pareto conflict, not student-model quality evidence.
- The 16-byte maximum makes **no observed token-count difference** among these short Mellum native-merge curriculum texts, so the 16-byte cap must remain an *optional hypothesis*, not a hard requirement.
- A strict native-merge subset is not a mathematical guarantee of `N_student(x) ≥ N_teacher(x)`; the actual tokenizers library counterexample teacher `abc` → `ab|c` versus closed merge-subset student `abc` → one token is checked in the regression suite. A teacher-refining encoder that requires running the full teacher tokenizer at N64 inference is explicitly forbidden by the owner.
- At N64 inference **NO teacher vocab/head, mapping, translator weights or teacher tokenizer**, and no on-device cross-tokenizer projection or host proxy. A native student input encoder/ID decoder can consume memory and CPU but the bridge itself is OFFLINE during training only. See [ON_DEVICE_TOKENIZER_ABI.md](ON_DEVICE_TOKENIZER_ABI.md), the owner requirements and synthetic fail-closed runtime manifest verifier.

**Next scientific gate:** build fresh, source-rights-qualified source-family/semantic-disjoint English + technical UTF-8 TRAIN/selection/confirmation/lockbox data, explicitly reserve UTF-8 phrase utility rather than importing a CJK-heavy source lexicon, test uncapped and capped source-native/UTF-8 learned BPE vocabularies with real normalized teacher logits where hardware admission permits, train equal-budget student heads and compare held-out bits-per-original-UTF8-byte, factual and instruction accuracy, actual lexicon+head memory and physical N64 committed generated text/sec. Preserve all historical outputs through at least Nov 30. Groot remains parked, original six teacher-specific student vocabularies remain UNTRAINED.
