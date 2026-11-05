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

- **Current owner preference:** optimize ordinary *visible* responses mainly for standard English prose and conversation, without devoting scarce learned slots to multilingual/CJK-heavy corpora, specialized math typography or non-language bulk data without measured utility. This is a training/evaluation preference, **not a prohibition on Markdown, code syntax, thinking tokens or LLM control symbols**. These must remain representable. Whether the model *chooses* to display Markdown or a reasoning trace is separate from whether the token vocabulary can encode it. Do not mistake a style audit for a tokenizer admissibility test.
- **Input remains arbitrary lossless UTF-8.** All 256 ByteLevel bases preserve arbitrary Unicode input, including accents, math, Japanese/Korean/Chinese and formatting syntax. Include **explicit student-owned** BOS, EOS, EOT/turn and role delimiters and optionally thinking-boundary tokens as required by the selected chat/training ABI. They consume IDs **within** the fixed 16,384 total, not extra translation model weights or imported teacher IDs. New candidates' learned-merge allowance is 16,384 minus 256 byte bases minus the number of *reserved student special IDs*, not automatically the historical 16,126 merges. Ordinary ASCII markup may also be represented through byte fallback or candidate learned merges based on measured value. Preserve six original EOS0/PAD1+256-base+16,126-merge tokenizers as immutable research baselines; do not change their special-ID layouts without building and separately validating a NEW student artifact. Validate explicit stop/role/thinking segmentation, UTF-8 roundtrip and direct N64 student encoder/decoder.
- **No mandatory 16-byte maximum.** Test 16, 24, 32, 48 and uncapped profiles with actual student sequence length, head/embedding memory and N64 encoder+decoder cost; use a cap only where a measured benefit survives quality checks.
- Teacher-native merge subset is a recommended **candidate-construction strategy**: preserve needed ancestor merges, original source rank, and if useful original pretokenization. It is **not** proof that source and student encodings have identical boundaries, never student-shorter token counts or exact conditional KD. There is a real HF BPE counterexample: original rank merges `a+b`, `b+c`, `a+bc` tokenize `abc` as `ab | c`; the closed subset `b+c`, `a+bc` tokenizes `abc` as one `abc`. This has been executed with the actual Tokenizers engine.

## Falsifiable N64 release checks

A future production N64 bundle is **inadmissible** if it declares a teacher vocabulary, translator weights or projection kernels, teacher tokenizer preprocessing, teacher ID mappings, teacher logit conversion or auxiliary teacher decode path. Verify a native student input encoding roundtrip, an ordinary Unicode text path, exact student EOS0/PAD1 and output ID-to-byte decoding; bind the student embedding/head checksum to the student's own final vocabulary; measure total tokenizer/embedding/head ROM and resident memory, and physically measure generated text throughput. A manifest with zero added translation *weights* is necessary but not by itself sufficient: inspect the actually linked binary and execution trace.

Research fixture role: self-authored Tensor64 curriculum examples test tokenizer geometry and Unicode fidelity but are not automatically student-LM TRAIN rights cleared or clean semantic-disjoint quality lockbox. Keep original student research artifacts private and immutable through at least November 30, 2026.

**Owner:** existing Tensor64 Mission f40a7b19-c5de-42db-b44f-091e60b48e08, existing SCO-396. No additional mission/Lead or inference reservations.
