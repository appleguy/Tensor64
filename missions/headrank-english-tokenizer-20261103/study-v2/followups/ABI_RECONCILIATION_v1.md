# ABI_RECONCILIATION_v1 — tokenizer ABI reconciliation table

**Issue:** SCO-641. **Written:** 2026-11-04. **Documentation only:** no ABI, tokenizer artifact or code file was changed by this issue. The `tokenizer_lab_v1/` directory is dirty and owned by another agent: it was read only, never written.

## Documents reconciled

| Label | Document | Role |
|---|---|---|
| **A** | `experiments/teacher_transfer_v1/tokenizer_lab_v1/ON_DEVICE_TOKENIZER_ABI.md` | Active on-device tokenizer ABI (owner mandate November 2, 2026; A:3). |
| **B** | `experiments/teacher_transfer_v1/tokenizer_lab_v1/OWNER_ASCII_ONLY_STUDENT_POLICY_20261103.md` | Owner decision effective November 3, 2026 Pacific; by its own terms it "**supersedes** earlier generic claims in ON_DEVICE_TOKENIZER_ABI.md" for NEW students (B:3). |
| **C** | `missions/headrank-english-tokenizer-20261103/study-v2/tokenizer/candidate_abi_v1.json` | Versioned candidate ABI, schema `t64-english-ascii-bpe-candidate-abi-v1`, status "PROPOSED RESEARCH ONLY; active tokenizer ABI unchanged" (C: `status`). |

Context: `missions/headrank-english-tokenizer-20261103/HANDOFF.md` lines 3 and 25; `study-v2/DECISION.md` §5.

## Reconciliation table

Status values: **SAME** (documents agree), **DIFFERENT** (divergence needing an owner/Lead decision), **UNSPECIFIED** (a document is silent). Citations are `file:line` for A/B, or JSON keys for C.

| # | Property | A — active ABI | B — owner policy | C — candidate_abi_v1 | Status |
|---|---|---|---|---|---|
| 1 | Input alphabet | "Input remains arbitrary lossless UTF-8. All 256 ByteLevel bases preserve arbitrary Unicode input" (A:26) | English ASCII contract: printable 0x20–0x7E plus TAB 0x09, LF 0x0A, CR 0x0D (B:7); supersedes A's UTF-8 requirement for NEW students (B:3) | `allowed_bytes` = 98 bytes (9, 10, 13, and 32–126); encoder "must validate allowed bytes and reserved spellings first" (C: `ordinary_text_encoder`) | DIFFERENT (A vs B/C; supersession recorded in B:3) |
| 2 | Output alphabet | Standard-English preference is "not a prohibition on Markdown, code syntax, thinking tokens or LLM control symbols. These must remain representable"; ASCII markup may use byte fallback or learned merges (A:25, A:26) | Ordinary English ASCII prose; Markdown/code punctuation, numbers, ChatML role markers and thinking delimiters use ASCII characters (B:7); no CJK, accented, math, typographic or emoji learned pieces (B:8) | "ordinary tokens emit allowed original bytes" — the 98 ASCII bases only (C: `output`) | DIFFERENT (A vs B/C; supersession recorded in B:3) |
| 3 | Rejected bytes and rejection behavior | UNSPECIFIED — requires lossless UTF-8 roundtrip and an "ordinary Unicode text path" instead (A:26, A:32) | "Unsupported input characters FAIL CLOSED at the student-native input boundary. Never silently discard, replace or masquerade" (B:10); "Unsupported Unicode must be rejected as out-of-domain, not counted as an incorrect English tokenization" (B:13) | `unsupported_input`: "fail closed before encoding; no normalization, transliteration, replacement, or silent deletion" (C: `unsupported_input`) | SAME (B = C: fail closed); A UNSPECIFIED |
| 4 | Normalization | UNSPECIFIED (only names the input-encoding algorithm class, A:21) | UNSPECIFIED (only pins original teacher normalization off-console, B:12) | "none; preserve original allowed bytes including spaces, CR, LF and HT" (C: `text_normalization`); pretokenization "none beyond reversible byte-to-glyph representation in host training" (C: `pretokenization`) | UNSPECIFIED in A and B; C specifies none |
| 5 | Control/special IDs (BOS/EOS/EOT/PAD/role/thinking) | "explicit student-owned BOS, EOS, EOT/turn and role delimiters and optionally thinking-boundary tokens ... consume IDs **within** the fixed 16,384 total" (A:26); historical EOS0/PAD1 layouts are immutable baselines (A:26, A:32) | Special IDs "explicit, distinct, source-pinned and learned within 16K. Do not relabel teacher source EOS/EOT IDs" (B:9); count stated as "8 student-owned control IDs" (B:8) | `native_control_ids`: bos 0, eos 1, eot 2, pad 3, system 4, user 5, assistant 6, think_start 7, think_end 8; `native_controls` = 9 | SAME in principle; DIFFERENT in count (B: 8 vs C: 9 — affects merge arithmetic, see row 7) |
| 6 | Byte-fallback IDs | "All 256 ByteLevel bases preserve arbitrary Unicode input"; ASCII markup may also use byte fallback (A:26) | "No reserved 256-byte ByteLevel fallback alphabet, no 128..255 standalone UTF-8 byte IDs" (B:8); candidates built "without byte_fallback or any native `<0xXX>` byte pieces" (B:17) | None — `allowed_bytes` contains only the 98 ASCII bytes; `base_map`: "BE uint16[128], unsupported sentinel 65535" (C: `base_map`) | DIFFERENT (A vs B/C; supersession recorded in B:3) |
| 7 | Vocabulary size | Fixed 16,384 total; merge allowance "16,384 minus 256 byte bases minus the number of *reserved student special IDs*, not automatically the historical 16,126 merges" (A:26) | Fixed 16,384; "98 permitted ASCII bases plus 8 student-owned control IDs allow **16,278** ordinary BPE merge slots, versus 16,126 merges in the historical 256-byte-base + 2-control layout" (B:8) | Parameterized: `token_id_width_bits` = 16; `learned_merge_count` = "V − 107" (= 16,277 at V = 16,384); no fixed V is stated in the JSON | SAME at 16,384 (A, B); C UNSPECIFIED on a fixed V; merge arithmetic DIFFERENT by one slot (B 16,278 vs C 16,277, caused by the 8-vs-9 control count in row 5) |
| 8 | Max piece length | "No mandatory 16-byte maximum. Test 16, 24, 32, 48 and uncapped profiles with actual student sequence length, head/embedding memory and N64 encoder+decoder cost" (A:27) | UNSPECIFIED (no piece-length statement) | UNSPECIFIED on piece length; only `runtime_input_limit`: "NOT FROZEN: propose bounded input and explicit error contract, then qualify measured firmware workspace" — a sequence-length contract, not a piece cap (C: `runtime_input_limit`). Context: HANDOFF.md:26 "No hard 16-byte piece limit unless measured beneficial"; DECISION.md §5 cap48 arm "insufficient evidence for a universal piece cap" (DECISION.md:153) | A explicit (test profiles, no mandatory cap); B and C UNSPECIFIED |
| 9 | Decoder behaviour | Direct "STUDENT ID-to-raw-byte decoder → generated UTF-8 bytes" (A:14); "direct raw-byte decoder" is part of the baseline student (A:21); existing BE u32-offset+byte tables (164–170 KB) are "decoder-only research prototypes" (A:21); release check verifies "output ID-to-byte decoding" (A:32) | The physical N64 "must not depend on host conversion or external compute" (B:10); "The future N64 encoder must implement exactly the accepted student-native contract" (B:19); no decoder data-structure detail | `decoder`: "BE uint32 offsets[V+1] into raw ASCII pool; controls have empty text pieces and require state-machine semantics" (C: `decoder`); `output`: "control tokens update framing and stop/think state; hidden think/control bytes excluded from visible-text throughput" (C: `output`) | SAME in kind (direct ID→byte, no translation weights); C adds explicit control state-machine semantics; B UNSPECIFIED on structures |
| 10 | Teacher translation weights | Zero teacher/student translation weights, zero teacher vocabulary lookup tables, zero projection passes on the N64 (A:17) | "Do not relabel teacher source EOS/EOT IDs or load a teacher-token translator on N64" (B:9); original teacher tokenizers stay unchanged off-console (B:12) | `teacher_translation_weights` = 0; `teacher_id_map`: "not an on-console requirement; any distillation-only mapping remains training metadata" (C: `teacher_id_map`) | SAME |

## Decisions needed

Each item is phrased as a question with options; none is decided by this document.

1. **Input/output scope.** Does owner policy B (November 3, 2026) conclusively supersede the active ABI A's arbitrary-lossless-UTF-8 *input* requirement for NEW students, with A retained as a historical record? Options: (a) Yes — B governs; A stays as the November 2 historical mandate; (b) No — A's UTF-8 input requirement still applies and B only narrows the *output* policy.
2. **Control ID count.** B states 8 student control IDs (16,278 merge slots, B:8); candidate C implements 9 (`native_controls`, including a separate `system` ID; 16,277 merge slots, C: `learned_merge_count`). Which count is intended for new students? Options: (a) 9 controls as in C; (b) 8 controls, folding `system` into role delimiters in a candidate v2.
3. **Normalization.** A and B are silent on normalization; C specifies "none" (C: `text_normalization`). Confirm "no normalization, preserve original allowed bytes" for new students? Options: (a) adopt C's rule as written; (b) specify a different rule in a candidate v2.
4. **Max piece length.** A says test 16/24/32/48/uncapped profiles with no mandatory cap (A:27); B and C are silent. Confirm no piece cap until a measured benefit? Options: (a) uncapped until measured benefit (consistent with A:27 and DECISION.md §5); (b) pre-select a cap in a candidate v2.
5. **Vocabulary-size scope.** A and B fix 16,384; C parameterizes V (`learned_merge_count` = "V − 107"). Does candidate_abi_v1 apply only at V = 16,384, or also to the 8K–32K arms evaluated in DECISION.md §5? Options: (a) 16,384 only; (b) parameterized across V with per-V merge counts.

## Active ABI statement

The active tokenizer ABI is **unchanged** by this issue. `candidate_abi_v1.json` self-describes as "PROPOSED RESEARCH ONLY; active tokenizer ABI unchanged" (C: `status`). This deliverable is documentation only: no ABI, tokenizer artifact or code file was modified, and the only new file in this change is the deliverable itself.

## Source integrity

- All three input documents were read from the canonical checkout; `tokenizer_lab_v1/` was read only.
- No file outside `study-v2/followups/` was created or modified by this issue.
- SHA-256 of this deliverable is recorded in the SCO-641 issue comment.
