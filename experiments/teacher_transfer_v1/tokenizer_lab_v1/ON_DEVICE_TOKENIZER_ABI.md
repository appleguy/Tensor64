# Tensor64 student tokenizer ABI: no translator weights on the N64

**Owner mandate, November 2, 2026.** This is a HARD RUNTIME REQUIREMENT that supersedes any older notion of running teacher/student token alignment on the physical console. It applies to all six active hypothetical teacher-derived students and future variants, irrespective of source-teacher tokenizer family, loss function, model topology or vocabulary optimization method.

## Generation/runtime boundaries

The physical N64's **only** permitted tokenizer path is:

```text
text / UTF-8 bytes  ->  STUDENT input encoder (student vocabulary)  ->  STUDENT IDs
                                                              ↓
             STUDENT embedding + neural core + native 16,384-way STUDENT head
                                                              ↓
    STUDENT IDs  ->  STUDENT ID-to-raw-byte decoder  ->  generated UTF-8 bytes
```

**No additional N64 runtime model weights may be used for tokenizer translation.** The N64 must **NOT** load, execute or carry original teacher tokenizers, teacher tokenizer vocabularies, teacher BOS/EOT tables, teacher-token IDs, cross-tokenizer maps, first-hop projectors, byte/EOT *adapters* or auxiliary learned translation weights. There is **no extra neural translation model, output-head remapping or per-token teacher logit transformation at inference time**. Zero teacher/student translation weights, zero teacher vocabulary lookup tables and zero teacher projection passes on the N64. Student embedding and output-head rows are trained in the FINAL STUDENT ID SPACE and must be checked against its exact pinned tokenizer SHA. Do not transplant a trained teacher or old Ultra output head and merely rename IDs.

Off-device training/scoring can freely use full-source-head BPM, exact general-case teacher continuation, finite-state composition, byte/EOT objectives, teacher-boundary-refined encodings, donor embeddings and mapping arrays. They are **offline researchers' tools only**, not dependencies of the N64 binary. If a tokenizer design requires running the original teacher BPE at inference to enforce a boundary-refinement inequality, it **fails this runtime requirement** unless its behavior has been compiled into a **direct student tokenizer** with no teacher component or translator.

Normal student-specific Unicode/ByteLevel/SentencePiece input encoding algorithm, direct raw-byte decoder and their own model parameters are part of the baseline on-device student, not extra translation modules. Still **count their entire measured ROM, RDRAM, CPU cycles, cache use and DMA**, alongside the model itself. The existing big-endian u32-offset+byte vocabulary tables (164–170 KB) are **decoder-only research prototypes**, not complete encoder binaries, end-to-end N64 measurements or proof of no extra runtime translation.

## UTF-8 and vocabulary objectives

- **Current owner output target (late November 2): plain standard English only.** Train/evaluate ordinary English dialogue and explanations as printable 7-bit ASCII (bytes 0x20..0x7E, plus paragraph newline); no accented characters, special mathematical glyphs, typographic punctuation, emoji, markup/Markdown/HTML, source-code formatting, URLs as a target style or multilingual/non-language generation. Technical content should be explained in plain English words and ordinary punctuation. The language-model output objective is distinct from the input decoder's repertoire; don't claim a trained model is already output-constrained.
- **Arbitrary UTF-8 inputs still round-trip losslessly.** Preserve all 256 ByteLevel base bytes, including CJK/multibyte fallback, so the student can read unusual input without a missing-character replacement. Do NOT waste any learned merge slots on non-English scripts, accented text, mathematical notation, code/markup or other out-of-output-domain patterns in the new plain-English research arms. The six original source-pinned 16K students and their historical Unicode diagnostics remain unchanged. Every new variant must independently verify exact input bytes, its standalone student encoder, the teacher's original normalization boundaries off-console, and output-domain compliance after student training.
- **No mandatory 16-byte maximum.** Test 16, 24, 32, 48 and uncapped profiles with actual student sequence length, head/embedding memory and N64 encoder+decoder cost; use a cap only where a measured benefit survives quality checks.
- Teacher-native merge subset is a recommended **candidate-construction strategy**: preserve needed ancestor merges, original source rank, and if useful original pretokenization. It is **not** proof that source and student encodings have identical boundaries, never student-shorter token counts or exact conditional KD. There is a real HF BPE counterexample: original rank merges `a+b`, `b+c`, `a+bc` tokenize `abc` as `ab | c`; the closed subset `b+c`, `a+bc` tokenizes `abc` as one `abc`. This has been executed with the actual Tokenizers engine.

## Falsifiable N64 release checks

A future production N64 bundle is **inadmissible** if it declares a teacher vocabulary, translator weights or projection kernels, teacher tokenizer preprocessing, teacher ID mappings, teacher logit conversion or auxiliary teacher decode path. Verify a native student input encoding roundtrip, an ordinary Unicode text path, exact student EOS0/PAD1 and output ID-to-byte decoding; bind the student embedding/head checksum to the student's own final vocabulary; measure total tokenizer/embedding/head ROM and resident memory, and physically measure generated text throughput. A manifest with zero added translation *weights* is necessary but not by itself sufficient: inspect the actually linked binary and execution trace.

Research fixture role: self-authored Tensor64 curriculum examples test tokenizer geometry and Unicode fidelity but are not automatically student-LM TRAIN rights cleared or clean semantic-disjoint quality lockbox. Keep original student research artifacts private and immutable through at least November 30, 2026.

**Owner:** existing Tensor64 Mission f40a7b19-c5de-42db-b44f-091e60b48e08, existing SCO-396. No additional mission/Lead or inference reservations.
