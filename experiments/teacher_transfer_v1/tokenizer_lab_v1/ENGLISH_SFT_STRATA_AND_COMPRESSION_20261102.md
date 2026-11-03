# SCO-396: English-first SFT strata and four-way Mellum tokenizer compression

**Executed:** November 2, 2026 Pacific, WRX80 native Windows CPU. **Existing Mission:** f40a7b19-c5de-42db-b44f-091e60b48e08. **Existing Lead:** [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396). This is source-only tokenizer research, not new teacher inference, student training or a physical N64 test.

## Owner design refinement

Optimize student models overwhelmingly for **ordinary English prose and dialogue**, without making other content impossible to represent. Preserve all 256 ByteLevel base bytes; Markdown, code syntax, Unicode, reasoning/thinking markers and real LLM special/control symbols remain representable. The historic six student vocabularies have EOS0/PAD1 and are SHA-pinned/unchanged. Any **new** native student must reserve student-owned BOS/EOS/EOT, role, optional think-boundary and other needed control IDs **inside 16,384**, reducing ordinary merge slots accordingly. Byte encoding of a textual marker is not proof it has its own special ID or correct stop semantics. No source teacher ID or translator runs on N64.

Favor plain English assistant responses when constructing a language-model TRAIN curriculum; user prompts and source control fields remain unchanged. Style tags are **advisory**, not a tokenizer ban or an excuse to destroy original examples.

## Executed bounded training-source filter

Input is the existing private, previously filtered HuggingFaceTB/smol-smoltalk TRAIN-only SFT dialogue.jsonl under WRX80 T:\z-scratch\t64q1\external_assistant_filtered_20261013_v1. The older filter report has 366,155 accepted TRAIN dialogues, separately withheld its original TEST split, source revision f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc and declared TRAIN source SHA af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e. The present study validated source path/manifest and pinned its SHA but **did not recompute the whole 1.5-GB source hash**.

english_sft_strata_v1.py sampled **12 spaced source-file byte windows times 800 complete JSONL rows = 9,600 dialogues**. This sample is deterministic and **not random, source-family disjoint or a quality lockbox**. It checks the text of ALL assistant responses in each dialogue, not user turns. It copies original JSONL bytes unchanged for a **candidate-only** plain-output subset; structured, Unicode and control-sensitive examples stay in the original source.

| Assistant-output stratum | Dialogues | Share |
| --- | ---: | ---: |
| Plain ASCII core candidates | 3,370 | 35.104% |
| Structured/Markdown/URL/JSON/code/LaTex optional | 4,846 | 50.479% |
| Unicode optional, without the above structured flag | 1,384 | 14.417% |
| Control-marker or analysis-channel review | 0 observed | 0% |

The style tags are intentionally conservative, not a semantic English-language classifier. In particular, 4,727 of these sample dialogues triggered a Markdown-style flag and **must not automatically be forbidden from future training**. The accepted 3,370 are source-skewed: 2,680 smol-magpie-ultra-short, 386 smol-contraints, 220 openhermes-50k, 47 everyday-conversations, 37 explore-instruct-rewrite. Hard rejection of ~65% of examples might reduce dialogue/instruction diversity and worsen source imbalance. Prefer a **tunable English-heavy, source-balanced mix** with some optional structured examples, tested by matched model-quality arms, rather than declaring all structured examples useless. No source data or candidate is automatically admitted to TRAIN by this filter.

Original write-once private output root:
F:\Tensor64\teacher_candidates\t64-english-sft-strata-20261102-run01

- STRATA_REPORT.json SHA-256 8f54e913309f4cd23e078b2a3c6e3ab8007ae1e2dd2d59059d1dcecdfd8d4956
- plain_ascii_core_CANDIDATE_ONLY.jsonl contains 3,370 byte-identical original dialogues; length 14,808,685 bytes; SHA-256 33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94
- Sampled raw source lines SHA-256 8a21c41ea92c866bea57b8fde3214c5bccca285bd3c0adc970906658d1fc113f; no source text was committed.

## Executed teacher-specific English compression comparison

The sampled 3,370 dialogues contain **11,952,226 assistant-answer UTF-8 bytes**. Four existing, separately SHA-pinned, **UNTRAINED** Mellum 16,384-ID students were loaded through Hugging Face Tokenizers 0.22.2 (native Windows Rust engine). Every assistant answer was encoded and decoded to exact original bytes, with no teacher model/logits. Original selected V2 was copied to the WRX private output with SHA verification. Original teacher native IDs/weights and all candidate tokenizer JSONs remain unchanged.

| Student tokenizer | Full SHA-256 prefix | Tokens | Original answer bytes per student token | Change vs selected |
| --- | --- | ---: | ---: | ---: |
| **Selected Mellum V2** | cd8250ba0963 | **2,674,463** | **4.469019** | baseline |
| Native original-merge dependency closure | 6e89bdf726ef | 2,731,167 | 4.376234 | **+2.1202%** |
| Native merges max 16 bytes | 898ef18e1244 | 2,731,513 | 4.375680 | +2.1331% |
| Identical capped merges, no-regex fast pretokenizer | b86adec9f44c | 2,731,518 | 4.375672 | +2.1333% |

The paired 400-replicate, document-resampled bootstrap for uncapped native merges gave **+2.0525% to +2.1811%** extra tokens (95% interval CONDITIONAL on this deterministic, non-random study sample). It is NOT an independent confirmatory confidence interval over new source families. Host encoder speed is not N64 encoder speed.

**New engineering interpretation:** the **existing selected Mellum V2 is more token-efficient on these English assistant answers** than three alternatives optimized for source teacher-merge ancestry and previously viewed teacher-boundary alignment. The earlier native-merge winner on a different design/tune panel is not automatically a student-quality or user-text winner. Keep all four candidates untrained and unpromoted pending genuinely disjoint CE/KD/model/physical evaluation.

## Representation is wider than the preferred output domain

Six independently encoded/decoded, synthetic exact-byte fixtures passed **for every one of the four real student tokenizer JSONs**: ordinary English; Markdown/bold/lists/URLs; textual thinking markers; textual role/turn markers; code/JSON; accented/mathematical/CJK/emoji UTF-8. Every ordinary encoding ID was in the native 2..16383 interval. This proves ordinary byte-level **representability** of the strings, not that thinking/role/EOT strings are their own special token IDs or correct chat runtime controls. Future new students must explicitly reserve, pin and train native special IDs and verify their end-of-turn behavior. On-console teacher tokenizer/translator remains forbidden.

Private comparison manifest SHA-256 6619076b7890b88715dd630c865e5848ffeb157cc831d30e8836b1695e01e5a7. Original comparison aggregate:
F:\Tensor64\teacher_candidates\t64-english-sft-strata-20261102-run01\COMPARE_4_MELLUM_AGGREGATE.json
SHA-256 **973f89b5476a16637a01ae3d22853e0efbb880b0fb4d8eb1aca06e85736aac38**.

## Boundaries, recovery and next experiment

- **Actually measured:** WRX80 native **CPU** source sampling, byte-preserving stratum selection, tokenizer compression and exact synthetic UTF-8/control-like-text roundtrip. No live GPU lease/process changed, no new inference reservation, no teacher/student model weights loaded, no CE/KD training, no physical N64 output or encoder runtime.
- **Still unproven:** real teacher EOS/EOT, conditional Byte-Prefix Marginalization, student training quality, semantics/fluency, source/test/lockbox disjointness, rights for release, trained control-token behavior, true N64 English bytes/s and ROM/CPU costs.
- **Verify/replay:** source scripts english_sft_strata_v1.py, compare_english_sft_tokenizers_v1.py, tests; Windows isolated tokenizers environment. Source SHA and all four student SHA pins are in the private manifests. Keep original source, all student tokens and diagnostic receipts intact through **November 30, 2026**. Any eventual rollback removes only the new private candidate/output directory after retention/review; never delete original TRAIN, TEST or source-pinned student tokenizer artifacts.
- **Next owner:** existing SCO-396 Tensor64 execution/Training lead. Build a rights/semantic-source-scoped English-heavy **TRAIN** versus held-out source-disjoint suite with optional structured and control-aware strata; run matched separately initialized 16K student CE vs CE+valid teacher-conditional KD, compare equal-byte and compute budgets. Use actual generated-language quality, EOS/repetition/control compliance and physical N64 committed English characters per second to promote. Retain GPU1/GPU2 native CAS/queue admission and preserve live GPU0 DeepSeek; automatic original Lead dispatch remains Board-recovery-dependent.
