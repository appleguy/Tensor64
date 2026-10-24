# Cross-tokenizer P1 projection, alignment and mass accounting

2026-10-24. Worktree-only, CPU/tokenizer study, no teacher weights or model logits. **P1 means token-string first-piece projection, NOT marginalisation of all teacher token sequences.** This is an adapter and diagnostic proof-of-contract, **not admission of Gemma to a v3 training cache**.

## Changes and rules

- `teacher_sp_p1_map.py` is a **new** Gemma adapter, leaving `teacher_p1_map.py` and `kd_cache_v1.build_projection` unchanged. Despite SentencePiece-style `▁` and byte fallback, the pinned Gemma-4 tokenizer's model is BPE, not Unigram. Convert `▁` to U+0020 and `<0xXX>` to its literal byte; all other non-added pieces use UTF-8 encoding.
- Treat **all teacher added token IDs** as controls (including special=false), exclude by default. Identical-content shared student/teacher added tokens may pass; a different EOS translation needs an **explicit** checked `--eos-pair TEACHER:STUDENT`. Default Gemma EOS remains **excluded**. A pair is checked for in-range added IDs and shared-content conflicts, not semantic equivalence.
- Empty pieces and standalone byte-fallback values that are **not individually valid UTF-8** map to `-1` with an explicit reason. This is intentionally conservative even when a run of fallback tokens would reconstruct a valid character. Padding rows map to `-1`; reject a logits width smaller than the teacher tokenizer vocabulary.
- A normal token's **raw bytes**, not its numeric teacher ID, define the projection. If the student has precisely those bytes as a regular BPE token, map to that student ID. Otherwise invoke the student's **BPE model** on the GPT-2 byte-to-unicode encoding of the raw bytes, validate that all pieces concatenate back to the original bytes, and map to **only its first piece**. This last rule is lossy, not an exact conditional. Never map an ordinary teacher token to a student added/control ID.
- Emit P1-compatible `int64 .npy`, `P1_meta.json` (all `teacher_p1_map.py` baseline meta keys and explicit reasons), SHA256SUMS, optional expected hash check; no edits to canonical/frozen maps.
- `span_fixtures.py` generates **98 distinct deterministic strings** for all 3 teacher tokenizers and both Tensor64 student vocabularies: whitespace, CRLF, tabs, digits, URL/email, code, punctuation, emoji/ZWJ, CJK, combining accents, UTF-8 split-prone cases and leading spaces. `fixtures/xtok_spans_v1.json` pins hashes, byte spans [teacher/student id,start,end], emitted-byte normalization drift and exact shared end offsets/fractions. 3 Qwen NFC-normalized cases (`e + combining acute`, etc.) and 3 Qwen-mix student cases explicitly invalidate raw-source alignment instead of inventing spans. Test recomputes every pinned span and alignment fraction.
- `soft_label_mass.py` refuses an unaligned position, duplicate/out-of-range teacher ID, bad map, non-finite log probability, or probabilities not calibrated to the **full** teacher softmax. Given teacher top-k IDs, natural-log absolute probabilities, and **absolute omitted tail mass**, returns (a) observed mass mapped to student IDs, (b) observed `-1` excluded mass, (c) **unknown residual tail mass**, plus conservative upper/lower ranges and a check that all total 1. It does **not** allocate tail mass speculatively, does **not** normalize away exclusions, and **does not compute an ID-based KL**. Any KL/CE downstream needs aligned student positions and a documented projected approximate target.
- `corpus_occurrence_report.py` tokenizes read-only `common_train.jsonl`, counts exact-string exclusions, adapter exclusions, recovered non-exact occurrences, exact-byte occurrences rejected because of partial-UTF-8 policy, and aligned student boundaries. These quantities measure **gold-text token occurrences, NOT teacher softmax probability mass**; the report keeps them distinct.
- `toy_mass_report.py` binds six actual teacher vocabulary IDs for strings `a,ab,abc,b,bc,c` to a **synthetic single-character student alphabet** and fixed teacher probabilities `[.10,.20,.30,.05,.15,.20]`. It reuses `marginalization_fixture.marginal_next`; it is a reproducible structural toy, **not empirical model inference**.
- Turn 3: `teacher_sp_replay.py` is an **isolated Gemma CPU canonical replay preflight**, not a replacement for or modification of the frozen `teacher_cache_packet.py` producer. Given student token IDs, it assembles UTF-8 byte blocks, re-encodes with Gemma, validates the complete raw byte stream even when Gemma's fallback pieces individually contain partial UTF-8, and indexes only shared student/teacher byte-end boundaries. Student EOS is a logical separator translated to teacher `<eos>` in the prompt; its **soft-label location is -1 by default**, and becomes valid **only** when an explicit P1 mapping of Gemma EOS to student EOS is supplied. Tests reject unsupported specials, partial UTF-8 source windows, mismatched BOS/EOS and accidental numeric-ID conversion. This validates the *window-level byte-span semantics*, not a full v3 cache packet or future EOS semantic admission.

## Projection hashes and exclusions (CPU)

| Teacher → student | P1 SHA256 | Mapped rows | Excluded rows | Exact regular mappings | First-piece expansions |
|---|---|---:|---:|---:|---:|
| Gemma 4 26B A4B → frozen 8K | `598b1871cbee3becf188a009bf6514ba4dca19233222d7c9a48701553d2e3ddd` | 261,992 | 152 | 7,826 | 254,166 |
| Gemma 4 26B A4B → Qwen-mix 16K | `002c69d70761d63d0a7d1291b930e08a6e15bcc9ee00ad22daf43baa8544d1a5` | 261,992 | 152 | 15,711 | 246,281 |

Both maps: 262,144 logits rows assumed, no padded rows; **24 added/control + 128 individually invalid UTF-8 fallback IDs** account for **all 152 unmapped**. No unsupported normal token tilings. Zero shared specials kept. Student IDs not receiving *any structural* map: 369 / 658 (8K / 16K). The adapter meta's `student_exact_in_teacher` (7,716 / 15,601) is **128 below** the v3 note's raw exact-byte count (7,844 / 15,729), because it explicitly excludes 128 partial-byte fallback pieces. Do not compare those definitions as if identical.

Frozen byte-level P1 regressions reproduce **byte for byte** without changing their producer or artifacts:
- Qwen → frozen 8K (`logits_dim=248320`): `3e895319596c64cf4f9103f4dc1dc12d657c6421152291bad7a0a7894ddac255`.
- Nemotron → frozen 8K (`logits_dim=131072`; **pre-existing, unreviewed** EOS pair `2:0`): `e088b324086f4f121d5557b4751840be5c3bdec66b459239e8697dfe191e504e`.

## Read-only 1,920-excerpt corpus measurement

Input `common_train.jsonl` SHA256 `6f9d451dc0878df256b11d0df28664bed18b50800f8f7cedb9c03db6a09ba409`, 1,925,493 UTF-8 bytes. **Zero** round-trip-failed documents for all six teacher/student pairs. These are occurrence frequencies, **not teacher probability masses**.

| Teacher | Student | Teacher occurrences | Exact-string excluded | Adapter excluded | Student ends aligned |
|---|---|---:|---:|---:|---:|
| Qwen | frozen 8K | 408,683 | 68,159 (16.678%) | 0 (0%) | 81.590% |
| Nemotron | frozen 8K | 407,425 | 71,947 (17.659%) | 0 (0%) | 81.243% |
| Gemma | frozen 8K | 402,445 | 67,559 (16.787%) | **12 (0.003%)** | 80.593% |
| Qwen | Qwen-mix 16K | 408,683 | 31,825 (7.787%) | 0 (0%) | 90.769% |
| Nemotron | Qwen-mix 16K | 407,425 | 36,696 (9.007%) | 0 (0%) | 89.532% |
| Gemma | Qwen-mix 16K | 402,445 | 38,289 (9.514%) | **12 (0.003%)** | 88.107% |

All 12 excluded Gemma occurrences are standalone partial-byte fallback pieces. Those 12 **also match a student raw byte token**, so they are counted separately as **exact-byte occurrences rejected by adapter**. Accordingly, the non-exact teacher occurrences recovered by first-piece mapping are 67,559 (8K) / 38,289 (16K), and **must not** be computed by naively subtracting the 12 rejected exact pieces from the exact-string exclusion count. All teacher controls occur zero times in these text-only excerpts.

## Turn 3: Gemma canonical replay preflight (CPU, read-only corpus)

The new `teacher_sp_replay.plan_window` independently reproduces Gemma canonical tokenization and student-to-teacher *byte-end* logit-row mapping on all 98 fixture texts for frozen 8K; Qwen-mix 16K has 95 comparable fixture texts and three explicitly marked NFC-normalization changes. For each of 1,920 corpus documents, replay validates the entire decoded student UTF-8 byte stream against Gemma's token bytes, including any individual partial UTF-8 fallback pieces.

| Student | Corpus docs accepted | Aligned / student token ends | Aligned fraction | Gemma byte-fallback occurrences |
|---|---:|---:|---:|---:|
| Frozen 8K | 1,920 / 1,920 | 390,440 / 484,460 | 80.592825% | 12 |
| Qwen-mix 16K | 1,920 / 1,920 | 396,377 / 449,879 | 88.107469% | 12 |

Pinned aggregate artifacts: `fixtures/gemma_replay_preflight_20261024.json` and `fixtures/gemma_replay_preflight_16k_20261024.json`. These are **static corpus occurrence and byte-boundary alignment** checks, not model soft-label probability measurements. EOS locations stay `-1` by default despite a teacher EOS prompt token; explicit map opt-in is test-covered and **not semantically approved**. This preflight does not generate cache packets or prove replay-label index parity against frozen KD training arrays.

## Mass/approximation toy, anchored to all three teacher vocabularies

For **each** teacher's real six-token vocabulary IDs, the fixed **synthetic IID teacher** emits strings `a,ab,abc,b,bc,c` with probabilities `[.10,.20,.30,.05,.15,.20]`. A finite memoized prefix-string DP computes the **exact marginal over all teacher-token sequences** under this IID assumption; it includes paths where the prefix reaches END and another teacher token must be sampled. The existing `marginalization_fixture.marginal_next` computes the narrower one-teacher-token marginal, so their difference is visible, not hidden.

- At a teacher boundary, full P1 versus exact first-student-symbol marginal: **TV 0.000**. Truncating to synthetic top 3 of 6: **TV 0.200**.
- For a student prefix `a`, exact teacher-string prefix masses are `P(a)=.60` and `P(ab)=.52`; the exact next-symbol distribution in `a,b,c` order is **(0.10, 0.866667, 0.033333)**. Reusing boundary P1 distribution **(0.60, 0.20, 0.20)** yields **TV 0.666667** versus this fully marginalised conditional.
- The continuation-only `marginal_next` conditional, which ignores END, is `P(b | continue)=1`: **TV 0.133333** versus the full exact conditional. END mass among matched teacher tokens is **1/6 = 0.166667**. Reusing P1 versus this continuation-only conditional yields **TV 0.800**, but that is **not** the exact string-level error.

These results are identical for Qwen, Nemotron and Gemma **because the toy probabilities and byte strings are identical**, while the real teacher token IDs and tokenizer SHA256 hashes differ. All values are pinned in `fixtures/toy_mass_comparison_20261024.json`. **Exact marginalisation here is possible only because the teacher is a synthetic stationary IID process; real autoregressive teacher conditionals and their multi-step marginals are UNKNOWN.**

## Residuals, UNKNOWN and admission limits

- **Known excluded rows:** 24 added controls + 128 partial-UTF-8 single-byte pieces for Gemma. **Known corpus excluded occurrences:** 12 per student. **Unknown excluded full-softmax probability:** teacher logits not loaded, so zero occurrence **does not mean zero probability**.
- **Known residual top-k tail mass:** `account_topk` takes a provided numeric tail and retains it as **unallocated unknown**. **UNKNOWN actual** teacher top-16/32/64/128 probabilities, projected mass, excluded mass and tail mass distributions on replay windows. Quantized fp16/BF16 log-prob and tail closure errors also UNKNOWN.
- **Known alignment:** ~80.6% frozen-8K and ~88.1% 16K student byte-end boundaries agree with Gemma in this corpus. Non-aligned positions have no teacher-row cache target and must remain CE-only or use a separately validated sequence marginalization algorithm. No invalid ID-based KL.
- **UNKNOWN real teacher output-head logits width** until checkpoint weights/shape inspected. Our 262,144 Gemma maps are candidate tokenizer-width maps, not evidence of weight-head compatibility; padded dims require map regeneration, padding exclusion and hash pinning.
- **UNKNOWN whether default Gemma `<eos>`(1) should map to Tensor64 `<|endoftext|>`(0).** No default translation in this adapter. Existing Nemotron `2:0` remains an unreviewed historical choice; special-token semantics require teacher/student lead signoff.
- **Known Gemma static replay byte parity, still UNKNOWN full cache packet parity.** `teacher_sp_replay.py` now checks canonical text-block byte roundtrip, BOS/EOS prompt insertion and byte-end row-index alignment on synthetic examples and 1,920 corpus documents for both students. Its EOS label is suppressed unless a caller supplies an explicit mapping; **caller map hash pinning, actual EOS semantics, labeled replay-window adjacency, `left`/`y` masks, chunk packet/spec/schema integration and admission are STILL UNKNOWN**. The established `teacher_cache_packet.py` remains byte-level only and untouched; the new code is a preflight, not a cache writer.
- **UNKNOWN transfer quality, student KL/cross-entropy, real autoregressive-teacher string marginalization and END continuation, knowledge retained by expanded first-piece labels, top-k choice, quantized-cache degradation, benchmark quality and GPU throughput.** Only CPU tokenizer evidence, synthetic mass algebra and static corpus occurrences were measured.
- **UNKNOWN on unseen normalization/UTF-8 corner cases.** Fixture contains 98 synthetic cases, Qwen NFC normalization drift correctly marked invalid, but not an exhaustive Unicode/tokenizer proof. All 1,920 corpus excerpts round-trip.
- **Repository workflow residual:** `scripts/check_upstream_main_only.sh` rejects this explicitly assigned detached-HEAD worktree for not having a named leased branch. Per owner request, we did **not** create a branch, adjust leases, touch canonical, or push. Lead must integrate the reviewed detached-HEAD commit through the appropriate review path.

## Verification and handoff

- Run from this worktree with the pre-existing Mac Python env containing `tokenizers`, `numpy`, `torch` and `pytest`:
  `/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python -m pytest experiments/teacher_transfer_v1/tests --basetemp=<scratch dir>`.
- Turn-3 final full suite VERIFIED: **98 passed, 1 pre-existing PyTorch nested-tensor warning, exit code 0 (133.63s)**, using Mac Python `/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python` and `--basetemp=/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-144136-33b2/pytest-turn3-final`. The previous turn-2 suite passed 92 tests, exit 0. Tests cover all 262,144 Gemma vocab IDs' projection-prefix/exclusion invariant, pinned spans/alignment fractions, first-piece exceptions, non-ID-based mass accounting, EOS opt-in, exact full-string IID toy marginalization, frozen Qwen/Nemotron P1 hashes, 98 Gemma replay examples, 16K normalization exceptions, 1,920-document aggregates for both student vocabularies, malformed-window rejection and explicit EOS soft-label suppression. No unrelated process was touched.
- Both Gemma candidate map `.npy` and metadata are under `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-144136-33b2/maps/`, **not committed**. Regenerate/pin against the eventual verified checkpoint head width before cache use.
- **t64-codesign:** review new producer, frozen-map hashes and nonzero Gemma fallback exclusions; integrate only after lead approval.
- **t64-training:** review and extend this isolated Gemma canonical replay preflight into labeled-window masks and an independently validated chunk/spec cache packet; explicitly approve and hash-pin EOS mapping if appropriate; then test full-softmax row accounting, log-prob quantization, tail closure, real-vs-toy approximation and quality transfer, with no KL over teacher/student shared numeric IDs.

STATUS: DONE
