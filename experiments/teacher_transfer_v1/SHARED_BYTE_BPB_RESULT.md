# RESULT: tokenizer-fair shared-byte scorer (2026-10-25)

**Status:** CPU-only proof and implementation complete in its leased worktree. No GPU/WRX/SC64/private-corpus activity. No frozen files touched. Primary Q16 256-student-token reset score is unchanged.

## Existing gaps and red/green demonstrations

| Finding | Reproducing tests | Corrected behavior |
| --- | --- | --- |
| Grapheme/UTF-8 splitting and replacement-decoding | `test_gap_existing_naive_token_reset_bisects_grapheme`, `test_legacy_replacement_decode_not_byte_exact`, `test_common_token_boundary_inside_utf8_scalar_not_resettable` | Common byte endpoints filtered by valid UTF-8 scalar and, optionally, Unicode grapheme |
| Mid-word resets | `test_gap_existing_token_reset_can_cut_midword`, `test_word_option_avoids_midword_reset` | Optional Unicode default word+grapheme boundary restriction |
| Retokenized-span ID/segmentation drift | `test_gap_retokenization_can_change_ids_without_byte_drift`, `test_strict_retokenization_rejects_token_id_drift` | Always re-encode each reset span; count drift or fail per selected policy |
| Unequal token-context budgets / silently omitted bytes | `test_real_model_context_budget_guard_fails_closed`, `test_window_byte_ends_exact_and_contiguous`, `test_random_segmentations_conserve_bytes_and_nll_property` | Enforced hard context cap and exactly-once source-byte coverage, otherwise error |

Existing scorer evidence: `experiments/teacher_transfer_v1/subset_exact_scorer.py::student_chunks,run_docs`; `experiments/t64_quality/q16_exact_once_scorer.py::windows,POLICY`; prereg policy evidence: `docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md`, “Errata 1”, item 3.

## Predeclared policy alternatives (public handcrafted fixtures ONLY)

**All values in this table are SYNTHETIC/TOY CPU-oracle results, NOT real quality or N64 timing.** Dataset: **SYNTHETIC/TOY 23** handcrafted public documents, **SYNTHETIC/TOY 789** original UTF-8 bytes. Three segmentation labels represent character-group widths 1/2/3, *not* measured real tokenizer vocabularies. Fixed oracle: SYNTHETIC/TOY one bit per original byte. For shared resets, SYNTHETIC/TOY 48-byte budget, `oversize=allow`, `retokenization=score_reset`. No Private corpus read.

| Explicit reset | Legal boundary | Windows [SYNTHETIC/TOY] | Coverage 8K / 12K / 16K [SYNTHETIC/TOY] | BPB 8K / 12K / 16K [SYNTHETIC/TOY] | Drift windows [SYNTHETIC/TOY] |
| --- | --- | ---: | --- | --- | ---: |
| `document` | n/a (whole document) | 23 | 789/789 each (100%) | 1.000 / 1.000 / 1.000 | 0 |
| `shared_bytes` | codepoint-safe token | 34 | 789/789 each (100%) | 1.000 / 1.000 / 1.000 | 0 |
| `shared_bytes` | extended grapheme | 34 | 789/789 each (100%) | 1.000 / 1.000 / 1.000 | 0 |
| `shared_bytes` | Unicode word + grapheme | 34 | 789/789 each (100%) | 1.000 / 1.000 / 1.000 | 0 |

A separate context-sensitive SYNTHETIC/TOY oracle regression confirms `document` and `shared_bytes` can yield **different BPB despite identical total raw bytes** because resets change conditioning. Segmentation-invariant one-bit oracle is a conservation check, not evidence that a real model has invariant BPB.

## Tests and checked evidence

- **51 passed [SYNTHETIC/TOY CPU-only]**: `PATH=/Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin:$PATH python3 -m pytest -q experiments/teacher_transfer_v1/tests/shared_byte`.
- Randomized property checks in `test_shared_byte_bpb.py`: **250 [SYNTHETIC/TOY]** randomized Unicode document segmentations evaluated under two reset policies; **400 [SYNTHETIC/TOY]** random token-byte/NLL allocation trials. Both conserve raw bytes and NLL to floating-point tolerance.
- Scorer: `experiments/teacher_transfer_v1/shared_byte_bpb.py::Policy,plan_windows,byte_attribution,score_document,score_documents`; tests: `experiments/teacher_transfer_v1/tests/shared_byte/test_shared_byte_bpb.py`; CLI: `shared_byte_bpb.py::main,PUBLIC_DOCS`; usage: `SHARED_BYTE_BPB_README.md`.

## UNKNOWN / adoption and decision

**UNKNOWN:** actual checkpoint BPB, real 8K/12K/16K tokenizer roundtrip and retokenization drift rates, fraction of real heldout documents that are coverable within a **HYPOTHESIS 1,024 original-byte** window and **HYPOTHESIS 256 target-token** context, model adapter scalar/batched parity for this *new* sensitivity policy, and t64-codesign acceptance/t64-training adoption. None is represented as measured.

**Recommendation:** keep the frozen Q16 primary 256-student-token reset unchanged. For a predeclared secondary sensitivity comparison, propose `shared_bytes` + grapheme boundaries + `oversize=error` + `retokenization=score_reset` + an explicit model token-context cap. Confirm feasibility on **public fixture or permissible validation material only**, then freeze byte budget and scorer manifest **before** any quality comparison. Report word-safe and document-reset rows as separately named diagnostic policies. If the 8K-vs-16K primary difference is tiny, do not proclaim a tokenizer winner unless the byte-matched sensitivity agrees, per the Q16 erratum. t64-codesign reviews this diff; t64-training owns integrating actual model/checkpoint adapters and later adoption.

STATUS: DONE
