# Qwen3.6-35B-A3B tokenizer identity and matched ASCII-only comparison

**2026-11-01. CPU-only source-pinned analysis. No model weights, inference, GPU lease, student checkpoint change, paid service, or new student training.**

## Result: Qwen3.6 is not a new tokenizer

Official `Qwen/Qwen3.6-35B-A3B` Hugging Face revision `995ad96eacd98c81ed38be0c5b274b04031597b0` publishes `tokenizer.json` of **12,807,982 bytes**, SHA256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`. This is **byte-for-byte identical** to the official original tokenizer of previously qualified `Groot-19B-A3B-261023`, including ordinary vocabulary, BPE merge ordering, pre-tokenizer, normalizer and decoder.

The staged Qwen3.8-27B tokenizer has a different full SHA256 (`0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`) because it has 33 added specials rather than 26; its original ordinary `model`, pre-tokenizer, normalizer and decoder are identical to Qwen3.6. It produced identical ordinary tokenization on all 713 excerpts. **Identical ordinary BPE does not imply identical chat-template, EOS/EOT or model weights/quality.**

## Source-qualified common-text methodology

Historical train-role corpus `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/common_train.jsonl`, SHA256 `6f9d451dc0878df256b11d0df28664bed18b50800f8f7cedb9c03db6a09ba409`, contains 1,920 excerpts. The earlier owner-specified ASCII-only derivation retained exactly **713 ASCII-only excerpts, 701,433 bytes**, source SHA256 `d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00` and **zero CJK/non-ASCII examples**. There are 567 `design` excerpts and 146 hash-partitioned `holdout` diagnostic excerpts. **Both remain train-role, HOST/UNCLEAN**; this is not family-disjoint held-out quality validation and the partition is not independent model evaluation.

All Qwen3.6, Groot, Qwen3.8, Nemotron3.5, LFM2.5-8B, Ling3.0-tiny, and existing Ultra-16K original tokenizer files passed exact SHA checks. All **713/713** inputs were bit-exact ByteLevel tokenized and decoded by each source with zero exclusions. The input corpus was not modified or emitted with results; no row-level text or token IDs were committed.

To avoid misleading denominators, reuse the meaning of the existing `experiments/teacher_transfer_v1/tokenizer_compat_v3.py`:
- **Student boundary alignment:** student token ends also present as teacher token ends, divided by student ends.
- **Teacher boundary retention:** the same intersection divided by teacher ends.
- **Teacher exact token occurrence:** emitted teacher native token byte strings also available as one ordinary Ultra vocabulary piece, divided by teacher token occurrences. **This is not the teacher's softmax probability mass.**
- **Vocabulary overlap:** distinct ordinary Ultra byte pieces also present in the teacher's native ordinary vocabulary. Excludes special token IDs.
- **Teacher tokens per Ultra token:** native teacher token count / unchanged Ultra token count. Lower is more token-efficient for teacher forward/scoring.

| Teacher original tokenizer | Ultra-boundary alignment | Teacher-end retention | Exact teacher-token occurrences | Teacher tokens per Ultra token |
| --- | ---: | ---: | ---: | ---: |
| **Nemotron 3.5 Lightning** | **91.7845%** | **99.8747%** | **93.9066%** | 0.91900 |
| LFM2.5-8B-A1B | 90.3705% | 99.3426% | 92.7469% | **0.90969** |
| Qwen3.6 / Groot (also Qwen3.8 ordinary) | 90.1695% | 97.6446% | 92.7687% | 0.92345 |
| Ling-3.0-tiny | 89.7096% | 97.8409% | 92.5134% | 0.91689 |

The **paired advantage of Nemotron over Qwen3.6 for the existing Ultra student boundary metric** is **+1.615 percentage points** across all 713 ASCII excerpts (5,000 paired document-bootstrap resamples: **+1.468 to +1.761 points**, conditional on this text sample). Nemotron has more aligned student boundaries than Qwen on 569 documents, Qwen leads on 87, with 57 ties. On the 146 diagnostic excerpts Nemotron is **92.066%** versus Qwen **90.506%**, a **+1.560-point** advantage (paired bootstrap interval **+1.273 to +1.839 points**). LFM is slightly more token-efficient by teacher token count, but has lower boundary coverage.

## Why prior numbers differed

The 2026-10-24 original 1,920-excerpt report `experiments/teacher_transfer_v1/RESULT.md` recorded **Nemotron → Qwen-mix-16K boundary alignment 89.532%** and another **older Qwen → Qwen-mix-16K 90.769%**. Those sources and the student tokenization/corpus composition are not identical to this deliberately strict ASCII-only, real Ultra frozen 16K test. The recent 12-prompt synthetic Nemotron ~81.4%, Qwen/Groot ~79.5% also used a distinct tiny distribution. **Do not average or directly rank such different studies.** On the same source, denominator and Ultra tokenizer, Nemotron leads the observed boundary metric.

## Interpretation and restrictions

**Nemotron is the better *current-Ultra tokenizer alignment fit* on this ASCII-only source, not proven to be the better teacher overall.** No trained student gains, post-trained model knowledge, coding quality, factuality, reasoning, real soft-target probability mass, GPU throughput, quantization quality or N64 speed were measured here. The relative ranking can change with source distribution or with a teacher-specific student tokenizer.

Groot/Qwen3.6 have the same ordinary BPE. Therefore the earlier **Groot-specific strict first-16,126-merges 16K prototype** also applies structurally to Qwen3.6, but its earlier results were on a small synthetic panel. Any new student candidate must be rebuilt under the owner's **ASCII-only learned-piece** rule, retain the 256 ByteLevel base bytes to permit arbitrary UTF-8, reserve EOS0/PAD1, and train its own new embedding/output head. Never reassign token IDs in the existing Ultra checkpoint or use CJK/non-ASCII content for this ASCII-only alignment study.

Qwen3.6's model card identifies **35B total and 3B active parameters**. This tokenizer test does not establish that the full model at the preferred precision fits one GPU. The standing **one physical GPU per model**, no paid inference, live DeepSeek/Training protection and canonical leases remain untouched.

## Reproduction

`PIN_QWEN36.py`: pinned public Hugging Face tokenizer-only download and original source SHA checks. `IDENTITIES.py`: source identity across Qwen3.6, Groot, historical Qwen3.8, Nemotron, Ultra. `COMMON_ASCII_ALIGN.py`: strict source SHA/ASCII/role validation, exact reconstruction, common 713-row count, ByteLevel byte-end metrics, diagnostic partition and paired bootstrap. Raw historical source text stays private to Mac/WRX and is not included in committed receipts.

- `COMMON_ASCII_713_ALIGNED_COMPARISON_V1.json` SHA256 `6df6fac3bc21a2bcaa8739345319b463598c15241cd47d6348bae8b109b5ccf7`.
- `QWEN36_PUBLISHED_TOKENIZER_SOURCES.json` SHA256 `a1e35d8dedecb5e42cfbdb9a38b66eac4c8452fef1be9674050861abb17e7f06`.
- No student-training or source-role promotion. Preserve source and aggregate receipts through at least **2026-11-30**.

Existing owner issue: [SCO-301](https://Scotts-Mac-Pro.local/SCO/issues/SCO-301), Lead coordination [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396).
