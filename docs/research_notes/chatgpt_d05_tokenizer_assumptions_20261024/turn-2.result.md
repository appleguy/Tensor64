# Tensor64 tokenizer v3: review and next increment

**Decision:** Retain 16K only as a conditional challenger. Keep the Qwen-biased 16K, teacher-neutral 12K/16K, and frozen 8K as separately controlled choices; no tokenizer, teacher, loss or head is frozen here.

**Corrections to the previous report:**
- Canonical-token negative log likelihood normalized by bytes is **not necessarily** the true marginal probability of a decoded byte string; multiple token paths can decode identically. Do not label the two as one BPB estimand.
- Qwen-mix NFC normalization can alter UTF-8 bytes. All arms need one hashed canonical evaluation stream and shared byte denominator, with source-byte fidelity tracked separately.
- A CE-only baseline has **no teacher factor**. Cross-teacher KD comparisons must fix the student tokenizer and head; tokenizer comparisons must fix the teacher. Equal original training bytes and equal GPU time are different budget policies, not simultaneous controls.
- “Overlapping confidence intervals” is an invalid selection test; use paired document-level **difference** intervals and variation across seeds.
- Qwen-token-string membership, “zero expanded IDs,” and 90.8% aligned boundaries are **not** proofs of unbiased soft-label transfer. The extra 16K rank-128 `+11.8 ms` is against an **8K rank-128** head, not today's 8K full-rank runtime.
- Earlier chat citations were not properly grounded. Public sources rechecked include [Tao et al., NeurIPS 2024](https://arxiv.org/html/2407.13623v3), [ALM, arXiv v2](https://arxiv.org/html/2503.20083v2), its [NeurIPS 2025 successor](https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html), and [Phan et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html).

**Next valuable step, fully specified:** wrote `tokenizer_alignment_oracle_v2.md` under this task directory, a synthetic CPU-only E3 specification. A finite teacher can emit `ab` as one token (probability 0.40) or `a,b` (probability 0.07), so the **true decoded string probability is 0.47**, whereas a naive projected/re-encoded student calculation can give 0.15. The draft supplies exact conditional probabilities, top-k-tail and NFC negative controls, pass/fail assertions, experiment-factor separation, and a corrected cross-tokenizer scorer/freeze contract. No implementation or model inference was performed.

**Artifacts (all outside repositories):**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/tokenizer_alignment_oracle_v2.md`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-2.result.md`

**Remaining:** implement and verify the synthetic CPU oracle with receipts, inspect retained teacher probability mass when separately authorized, then run frozen paired tokenizer/head quality trials. No repository files touched or commits made.

STATUS: CONTINUE
