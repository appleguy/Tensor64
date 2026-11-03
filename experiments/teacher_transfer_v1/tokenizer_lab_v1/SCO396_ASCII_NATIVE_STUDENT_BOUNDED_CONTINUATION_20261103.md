# SCO-396: English/ASCII native student and bounded teacher continuation

Executed November 3, 2026 Pacific. Existing Mission f40a7b19-c5de-42db-b44f-091e60b48e08 and existing SCO-396. Tensor64 lane M, Models and Quality. Authorized native Windows training/tooling only, no new Mission, Lead, inference service, worktree, cloud spending or published/private raw data.

## Latest OWNER correction, superseding the November 2 Unicode requirement

**New student tokenizer is English/ASCII-specific. Arbitrary UTF-8 preservation is NOT required.** The former mandate to reserve all 256 ByteLevel byte fallback IDs, and earlier text in docs/USER_REQUIREMENTS.md or ON_DEVICE_TOKENIZER_ABI.md requiring that, is superseded FOR NEW STUDENT CANDIDATES ONLY. The new student uses only printable ASCII bytes 0x20..0x7E, TAB 9, LF 10 and CR 13: **98 ordinary byte bases**. No high-byte fallback IDs, non-ASCII learned tokens, unknown-token substitution or auxiliary Unicode translation. Unsupported characters are explicitly rejected, rather than silently dropped or replaced. Markdown, code punctuation, English text, literal common LLM control-looking strings and thinking-marker text remain representable as ASCII. Typed actual role/control IDs are distinct from ordinary source text.

All six historical selected source-specific 16K vocabularies, original teacher vocabularies, prior data fixtures, neural weights and research receipts stay immutable. The output head remains EXACTLY 16,384 STUDENT IDs. Original teacher IDs and mappings may be used only off-console in distillation and never at N64 inference.

## Actual new independent 16K student BPE, built and tested

Native Windows HF Tokenizers 0.22.2 built a NEW BPE using 8,870 eligible original private ASCII assistant TRAIN answers and 11,952,226 source answer bytes (same 3,370 dialogue design pool as prior). This is development data, NOT a source-/semantic-disjoint selection or model-quality lockbox. Original source SHA-256: 33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94.

Fixed native IDs:
- 0 BOS: begins the student conversation
- 1 EOS: ends the whole conversation
- 2 EOT: ends a typed role turn, distinct from EOS
- 3 PAD: masked batching only, not ordinary generation
- 4 SYSTEM, 5 USER, 6 ASSISTANT: student-native typed role boundaries
- 7 THINK_START and 8 THINK_END: assistant reasoning channel boundaries

The remaining 16,375 IDs consist of **98 ASCII byte bases and 16,277 learned English BPE pieces**. The model includes no reserved non-ASCII byte bases or Unicode-dependent source normalization. Protected native special spellings are rejected when they occur as untrusted ordinary text, preventing accidental role-injection. Common ordinary <think>, Markdown, code and <|im_start|> strings are still representable by ordinary ASCII pieces. Maximum chosen raw token length **48 bytes is an experiment profile, not a mandatory cap**. The native encoder rejects outside-domain input explicitly.

Private create-only original Windows artifacts:
F:\Tensor64\teacher_candidates\t64-sco396-ascii-native-student-20261103-run01
- T64_STUDENT_ASCII_NATIVE16K_UNTRAINED.tokenizer.json, 1,204,184 bytes, SHA-256 66dd4a5464a7aaa646b25c0e0b6c4dbd7e78b12e7ee443df360ec390e43eccfa
- N64_STUDENT_ONLY_DIRECT_DECODER_BE.bin, 189,063 bytes, SHA-256 9a8f300254aba47f3514a87d2d752a0dab62c454ce883da817d48d57657ad813
- ASCII_STUDENT_CANDIDATE_AGGREGATE.json, SHA-256 11c11192021cdec17a71ff017eac559bdebe6d3cec8041414aa67e71db613672

The BE offset+raw ASCII decoder table is a STUDENT-ONLY decoder research artifact. A native N64 input BPE encoder has NOT been compiled or physically measured. No teacher mapping, lookup, projection, auxiliary model or translation weight is part of the proposed N64 inference bundle. All 98 base bytes, full ID partition, protected control identities, exact output bytes and source answer roundtrips were tested.

### Fit-only English token economy

Using the same 8,870 answers used to fit the NEW BPE, NOT a heldout comparison:

| Student | Tokens on 11,952,226 original answer bytes |
| --- | ---: |
| Original historical selected Mellum V2 16K, universal ByteLevel fallback | 2,674,463 |
| NEW ASCII-first 16K with nine true native controls | **2,012,757** |

Change: **-24.7416397%**, 661,706 fewer STUDENT tokens on its own fitting corpus. This is an English compression research result, NOT a model-quality result. Both tokenizers roundtripped every source answer exactly within the ASCII domain; neither model weights nor input data were modified. Private result F:\Tensor64\teacher_candidates\t64-sco396-ascii-fit-token-economy-20261103-run01\RESULT.json SHA-256 8e4f5af953e956ca693e1d0aa0ac5caccbccc5541bcaf4c4eec8d1cf02c706f1.

### Real student 16K neural output-head integration, CPU-only

Actual original source-pinned Tensor64 T64CSHybrid integration geometry of 1,612,096 parameters with 16,384 new student-native output IDs executed one REAL CPU forward, assistant-only masked cross-entropy, backward, and AdamW update. Typed SYSTEM/USER/ASSISTANT, thinking delimiters and separate BOS/EOS/EOT were provided through a new student message encoder. 23 assistant labels supervised. Native EOT2 and EOS1 each produced nonzero output-logit gradients (~0.0434756); THINK_START7/THINK_END8 also nonzero. Finite loss 9.7053709 nats/target and actual student weight update passed. No checkpoint was saved/promoted, no language-quality result was claimed, and this is not the 151M candidate training.

Original F:\Tensor64\teacher_candidates\t64-sco396-ascii-head-controls-20261103-run01\REAL_CPU_MODEL_TEST.json SHA-256 64cd6dc772641d835273eec884a867f26b5dca45677dcdc2af620311098f3251.

## Exact-or-bounded multi-native teacher continuation, OFF CONSOLE ONLY

Implemented pure Python continuation composition in sco396_bounded_native_continuation_v1.py. It takes COMPLETE source native heads conditioned on EXACT SOURCE NATIVE TOKEN ID SEQUENCES. A source piece completing/overshooting the desired next decoded byte prefix contributes to success; a strict prefix demands another source conditional head; an original EOT ends the path; an unclassified source control and branches outside the native-token depth/head budget contribute explicitly to the UNKNOWN UPPER bound. It NEVER top-K normalizes a truncated head. Serial logprob mass correction is allowed only after full original width and mass pass. It is a training/evaluation method; N64 requires none of its source IDs or probability machinery.

Ten synthetic positive/negative CPU oracle tests demonstrated exact two-native-token paths with sufficient queries, sound bounds with insufficient queries, overshooting source bytepieces, EOT vs other-control treatment, refusal of Unicode target and incomplete source heads.

### Real Mellum2 Q8 GPU1 bounded native-token continuation

A bounded one-shot native Windows GPU1 Mellum2 Q8 run at original private TRAIN T0 first-answer-prefix context asked the provider for original numeric native token-ID-array prompts, rather than text retokenization. It accepted two independently complete source 98,304-way heads: ROOT unnormalized mass 1.000016514, and a genuine strict-prefix branch with original source token ID36, mass 1.000009659. This is a TRUE second source-token conditional model query.

A later branch failed the full-native-head mass check. We did NOT loosen that acceptance check, normalize partial probabilities, or invent a score. Original failed run saved the two complete heads, failure and backend logs in F:\Tensor64\teacher_candidates\t64-sco396-native-multitoken-real-20261103-run01 and released GPU1 cleanly.

An independent native Windows CPU replay of precisely the TWO preserved complete heads, with head-budget=2 and the remaining branches retained as upper-bound uncertainty, verified the first 3 raw ASCII answer bytes from that same private TRAIN row:

| Bound (native original source decoded 3-byte prefix) | Probability |
| --- | ---: |
| Lower bound | **0.01730788542384547** |
| Upper bound | **0.01730800878629566** |
| Unresolved interval | **1.233624501890962e-7** |
| Actual fully validated complete source HEAD calls | **2** |

Original replay F:\Tensor64\teacher_candidates\t64-sco396-real-native-continuation-replay-20261103-run01\BOUNDED_REPLAY_AGGREGATE.json SHA-256 bbaf9f093566f7448fc3fa00d84805ee17d2000a8dbe66ce737d0ed92694c413.

This is honest **BOUNDED** real original source native-token continuation, not exact general STUDENT-token likelihood. Upstream llama.cpp supports integer token-ID arrays in /completion, but this server response did not echo the numeric ID sequence back in a form permitting independent echo comparison. That limitation is retained in the receipt. The bounding calculation assumes original source ByteLevel pieces concatenate to the decoded raw bytes and that the model respects supplied original native token IDs. Weights are not changed. No teacher tokenizer, cross-token probability projector or extra translation weights run on N64.

## Tests, hardware, and remaining work

**130/130** native Windows tokenizer-lab tests passed, including 11 new ASCII native student/control tests, 10 exact/bounded source continuation tests, plus all prior source and GPU correctness tests. Source and original outputs retained privately through at least November 30. At final GPU check: GPU1 and GPU2 canonical exclusive CAS leases both FREE, no Tensor64 queue work, PAUSE_ALL absent, GPU0 DeepSeek ~22,560 MiB physically active and untouched. GPU1 idle ~52 MiB, GPU2 ~2 MiB, no persistent llama server or driver reset. All other agent dirty files/sessions protected. No paid inference.

**Next executable cursor:** (1) Train the new ASCII-native 16K student embeddings/output head and true BOS/EOS/EOT/role/think semantics from newly selected weights and source-clean dialogue, with real independently heldout English BPB/coherence/factual/EOS measures. (2) Resolve the failed third native-source teacher head and extend exact/bounded native continuation across additional source-qualified TRAIN output prefixes, always preserving complete-head integrity and explicitly accounting for unresolved mass. (3) Build and physically benchmark the N64 student-only ASCII BPE input encoder plus direct BE decoder and the actual native student generation rate at >=1.0 tokens/sec. The prior 151M raw INT4 floor ~72.16 MiB still exceeds a flat 64 MiB ROM, so shrink or measure banked ROM. Keep the existing SCO-396 issue, original Lead, Mission goal and current cursor as the only organizational roots.
