# Tensor64 tokenizer v3, turn 2: red-team corrections and the CPU oracle specification
**2026-10-24 | Lane M | analysis/draft only | no repository changes or GPU/model inference**

## Scope and decision retained
The preceding `tokenizer_assumptions_v1.md` is valuable but **not a frozen preregistration**. Its core decision stands: 16K is an **allowed challenger**, not the locked winning student tokenizer; 12K and current 8K remain real alternatives, and teacher capability must not be ranked from Qwen-biased boundary coverage.

### Corrections to carry into the draft (highest importance first)

1. **The earlier report oversold what byte-normalized BPB means.** A conventional teacher-forced score computes `sum -log P(token_i | canonical prior tokens) / original UTF-8 bytes`. It normalizes the code length of the **canonical tokenizer's token sequence**, not necessarily `-log P(decoded byte string)`. If the decoder can generate the same bytes through multiple token sequences, *true byte-string probability* is the sum over all such paths; it may differ from the canonical-path probability. The ICLR 2026 BPE-recursion result tackles exactly this kind of cross-vocabulary scoring distinction. The prereg should label **canonical-token BPB** and **exact/marginal byte-string BPB** as distinct estimands; do not silently imply they are identical. Reference: [Phan, Khisti & Ullrich, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html).
2. **NFC breaks the literal “same original bytes” rule.** Qwen-mix normalizes NFC; a decomposed input such as `e + COMBINING ACUTE ACCENT` and precomposed `é` may collapse to the same normalized text but not original UTF-8 bytes. All arms must either (A) receive a **shared NFC-canonical evaluation byte stream**, whose hash/byte denominator is frozen, plus a separate fidelity test on raw source bytes; or (B) enforce exact source-byte preservation in all tokenizers. Do not compare a raw-byte denominator for one arm against NFC-canonical targets for another. An unsupported/invalid UTF-8 byte stream is not the same test as Unicode text and should not be used as a round-trip oracle for a text tokenizer.
3. **The “shared 8K CE baseline per teacher” phrasing is causally wrong.** A CE-only arm has **no teacher treatment**. Freeze *one* C0 baseline (replicate seeds as appropriate); compare teachers with **identical student tokenizer, head, loss family, student data selection protocol, and budget**, changing only which teacher supplies soft targets or text. Teacher-specific generated text is itself a treatment; prompt set and generation budgets should be fixed, not the generated content. Comparing teacher-A/Qwen16 with teacher-B/teacher-B16 conflates teacher and student tokenizer.
4. **“Equal original bytes and equal GPU compute” is not generally jointly achievable.** Different vocabularies change positions, FLOPs, KV traffic and optimization updates. State the **primary matching budget** (e.g., equal original-text bytes seen) and report actual tokens/optimizer steps/FLOPs/GPU-time. If cost efficiency is important, add a distinct **equal-GPU-hour sensitivity run** rather than claiming simultaneous equality.
5. **The earlier selection rule incorrectly invoked overlapping marginal confidence intervals.** Test the **paired difference** between 12K and 16K at document level and compare that interval to a preregistered smallest useful gain, conditional on runtime feasibility. Overlap of separate model CIs is not a test of the paired difference. Additional seeds are needed for training variation; the document bootstrap alone does not capture run-to-run variation.
6. **Existing Qwen-subset “exact entries” are not proof of exact soft-label likelihood transfer.** A student token byte string may be in the teacher vocabulary while the selected student's BPE merges/pre-tokenization or conditional teacher prefix state differs. Even genuine BPE subset eligibility requires checking the ICLR algorithm's assumptions and access to extra teacher evaluations; a top-k-only cached row need not suffice. In particular, the existing Qwen-mix report's “0 expanded ids” is a string-map fact, not a theorem that P1 yields unbiased KL targets.
7. **The 16K “default rank128” should be called a controlled head challenger.** `+11.8 ms/token` is the projected **16K vs 8K both rank128** increment; it cannot be compared directly against today's measured 8K full-rank decoder. The 16K full-rank `+37.6 ms` uses a physical 8K throughput anchor but is an analytic extension, not a physical 16K run. The distinct input embedding and hash-address/Engram effects must also be priced.
8. **Publication and attribution correction.** ALM's [March 2025 arXiv preprint](https://arxiv.org/html/2503.20083v2) has a later peer-reviewed [NeurIPS 2025 version](https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html) titled *Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching*. Cite the version used for particular tables; the 47.7 / 49.0 / 44.6 math comparison belongs to the original arXiv v2 Table 3, not an independently remeasured Tensor64 result. [Tao et al. NeurIPS 2024](https://arxiv.org/html/2407.13623v3) confirms the 302M-data-dependent 16K→10K and 16K→24K examples; its scaling exponent ~0.83 applies to **vocabulary parameter allocation** under its training regime and does not pin Tensor64's optimum. [Lotz et al. ACL 2025](https://aclanthology.org/2025.acl-long.1546/) reports relatively weak English-task effects, reinforcing actual training evaluation.
9. **The prior one-line chat result included unsupported citation identifiers.** Those should be disregarded; the verified public URLs in this note are the replacement. This correction affects citation hygiene, not the central decision.
10. **No source proved a quantitative loss from 9–19% boundary mismatch.** Keep `delta_transfer_BPB = UNKNOWN`. A boundary percentage, even paired with exact string occurrences, is not a retained teacher probability-mass metric.

## The next valuable step: fully specified synthetic cross-tokenizer oracle (E3)
This draft is a CPU-only fixture contract to be implemented later by the owner; **no code has been executed and no teacher cache read**. It disambiguates (a) teacher canonical token likelihood, (b) true decoded-string probability, (c) student next-token marginals, and (d) the approximations made by P1 / ALM / exact BPE recursion.

### Fixture F1: prefix-straddling token, exact answer known
Finite teacher vocabulary of token strings `{ "ab", "a", "b", "c", EOS }`; finite student vocabulary `{ "a", "b", "c", EOS }`. All sequences terminate after producing either `ab`, `ac` or `b`. Define the teacher's generative transitions exactly:

- From BOS: `P_T("ab") = 0.40`, `P_T("a") = 0.35`, `P_T("b") = 0.25`. Others = 0.
- After teacher token `"a"`: `P_T("b"|"a") = 0.20`, `P_T("c"|"a") = 0.80`.
- After `"ab"`, `"a","b"`, `"a","c"`, or `"b"`: EOS has probability 1.

**Ground-truth decoded strings**:
`P_T(bytes "ab") = 0.40 + 0.35*0.20 = 0.47`;
`P_T(bytes "ac") = 0.35*0.80 = 0.28`;
`P_T(bytes "b") = 0.25`.
These probabilities sum to exactly 1. Note that the teacher can emit `"ab"` either as the single `ab` token or as `a,b`. This intentional noncanonical path is **the point**.

**True next-student-token conditional probabilities**, under the induced decoded-string distribution and deterministic student segmentation:
- `P_S^*(a | BOS) = 0.75`; `P_S^*(b | BOS) = 0.25`; `P_S^*(c | BOS)=0`.
- `P_S^*(b | a) = 0.47/0.75 = 47/75 ≈ 0.6266666667`.
- `P_S^*(c | a) = 0.28/0.75 = 28/75 ≈ 0.3733333333`.
- EOS = 1 after `ab`, `ac`, or `b`.

**Three quantities a test must not conflate**:
- The teacher's one-token **canonical path** probability for string `ab` can be `0.40` if its deterministic tokenizer selects `[ab]`.
- The teacher's **decoded-string** probability is `0.47` because another noncanonical token path decodes to the same bytes.
- The teacher conditional after the reachable teacher-prefix token `[a]` is `0.20` for `b`, **not** the induced student continuation `47/75`. Calling the teacher on the re-tokenized text prefix `a` thus misses the latent `[ab]` branch.

An aligner that maps the teacher BOS tokens by first-byte (`ab→a`, `a→a`, `b→b`) gets the **first student step right** but a naive second-step teacher-at-prefix lookup scores `ab` as `0.75 * 0.20 = 0.15`, versus correct `0.47`. That is an undercount by **3.1333×** and an excess surprisal of **~1.647 bits per complete string** (or **~0.824 bits/UTF-8 byte** for the two-byte ASCII string) for this synthetic event. An even cruder exact-single-token-only map gets the first step wrong. These discrepancies exist independently of any `9–19%` corpus boundary statistic.

Forbid silently discarding the noncanonical `[a,b]` path. This fixture is for a **string-marginal oracle**, not automatically an eligibility proof for a particular BPE algorithm, since some algorithms impose additional canonical-prefix assumptions.

### Fixture F2: top-k truncation without changing boundaries
Take F1 and expose only the teacher's top two BOS choices, `ab:0.40`, `a:0.35`, with a **tail mass of 0.25** hidden. Preserve the same tokenizer and gold boundary flags. A renormalizing projection now reports `P(a|BOS)=1.0` if it ignores the missing `b`; truth is `0.75`. The boundary agreement has not changed. This is a direct proof that token-string/boundary frequencies alone cannot bound P1 target loss without **retained logit probability mass** and a tail policy. Report both pre- and post-renormalization distributions; never set the hidden mass to zero without an explicit approximation tag.

### Fixture F3: normalization and special-token guardrails
Specify, as Unicode scalar strings, `"é"` and `"e\u0301"`. Their raw UTF-8 byte sequences differ while NFC may map both to the former. Compute/store `source_sha256`, `canonical_sha256`, `source_bytes`, `canonical_bytes`, and any lossy-normalization flag. Add `0` byte, newline, leading space, 3-digit numeric strings, literal `<|endoftext|>` as text vs special EOS ID, and repeated punctuation. Acceptance: models must agree on which **canonical byte stream** is scored; no normalizer may silently change denominator/split; target EOS may not be confused with literal characters; round trip to *source bytes* is only required when no normalization occurs.

### Fixture F4: matched teacher effect and matched tokenizer effect (causal design)
Define arm keys `(teacher_id, student_tokenizer_hash, head_geometry_hash, loss_hash, data_split_hash, budget_policy_id, seed)`. Requirements:
1. Teacher effect contrasts `T_A` and `T_B` on the **same** student tokenizer, head, loss, corpus, and budget; teacher-specific target contents vary intentionally.
2. Tokenizer effect contrasts frozen8/12K/16K on the **same** winning teacher, loss class and comparable body/head *policy*; record total params and FLOPs so a larger vocab doesn't hide extra capacity. Separate controlled head-rank experiment.
3. C0 CE-only is teacher-independent. Count once per seed, link from teacher KD arms as a baseline.
4. Within a hard-label/generated-text study, use the **same teacher-prompt IDs and sampling policy**, but acknowledge different teacher outputs are treatment, not a confound to erase; save exact generated UTF-8 answer bytes and compute costs.
5. Use **paired document** differences on frozen heldout data plus separate seed-variation summary. Avoid claims from CI overlap and do not select tokenizers on a test set.

### Synthetic-oracle acceptance criteria
- **Correctness:** all F1 exact mass and conditional values match a finite-state enumerator within `1e-12`; EOS mass totals 1; canonical-path vs string-marginal score are shown as **different**.
- **Negative control:** a deliberately naïve prefix re-encode P1 implementation **must fail** F1 continuation by `|0.626666...−0.20| > 0.42`. A test suite that “passes” this method by changing the oracle is invalid.
- **Top-k control:** F2 retained mass = `0.75`; missing mass = `0.25`; a renormalized top-k projection is flagged **approximate**.
- **Normalization:** F3 hashes distinguish source vs NFC and report how BPB denominators change; avoid raw invalid UTF-8 passed to text-only APIs.
- **Scope of exact algorithm:** BPE subset path can be declared **exact** only when documented model-evaluation and merge/prefix assumptions hold; do not demand ICLR BPE theorem applies to every toy tokenizer/SentencePiece fixture.
- **Evidence:** each future result states `synthetic_CPU` rather than `physical`, `teacher_inference`, or `trained_quality`. No private data or model query is necessary.

## Freeze contract correction, ready for t64-training handoff
Use two scorer columns: (1) **canonical-token BPB** on one frozen canonical UTF-8 text per document with fixed BOS, EOS and reset; (2) optional **string-marginal BPB** only when exact or bounded approximation has been independently verified on E3 synthetic fixtures. Do **not** claim a 256-*token* chunk reset is identical conditioning across tokenizers, since reset byte locations shift. For cross-tokenizer ranking, preferentially evaluate **full-document or fixed original-byte-span** boundaries with a common prefix policy and explicit truncation; retain the old 256-token scorer strictly as a legacy within-tokenizer control, or clearly state that comparisons include context-window differences.

Freeze `score_target_version`, tokenizer normalizer/hash, canonical corpus hash, teacher checkpoint/native-tokenizer revision, head architecture, EOS semantics, split IDs, seed policy, and **one** primary budget: equal original bytes **or** equal GPU time; log the other as observed. The user has authorized analysis only in this turn: no execution, freeze, KD unpause, teacher fetch or repository update is implied.

## Handoff / unresolved work
**For t64-codesign:** add an explicit unresolved “same decoded bytes vs canonical token probability” box to tokenizer v3. **For t64-training:** implement and run synthetic E3 F1–F3 in task-local scratch, then re-check Qwen-mix and Nemotron P1 support semantics and Q16 scorer/reset assumptions before a new freeze. **What remains valuable:** actual CPU oracle implementation receipts, probability-mass audit with permitted cached logits, neutral tokenizer candidate corpus design, paired GPU quality, rank128 quality, and target hardware cost. No paper or CPU boundary measurement can substitute for these.

**Disposition:** keep 16K conditional; 12K and frozen 8K not eliminated. The earlier report's `STATUS: DONE` described completion of *its report*, not closure of this research program.
